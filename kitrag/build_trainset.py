"""파인튜닝 학습 데이터 생성 (RAFT 형식, 토큰 절약형).

무료 API 일일 토큰 한도(Groq 모델별 20만 토큰) 안에서 만들기 위해 두 출처를 섞는다.
1) llm   : 평가셋과 겹치지 않는 조문에서 교사 모델이 질문+답을 1회 호출로 생성.
           인용 번호 [n] 은 검색 근거 중 정답 chunk 위치를 보고 코드로 붙인다.
2) table : 복원한 교육과정 이수기준표 행에서 템플릿으로 질문/답 생성(LLM 호출 없음, 정답 정확).
           평가셋 근거로 쓰인 행은 제외.
공통: 질문마다 실제 검색기(평가와 같은 설정)로 top-k 근거를 가져오고, 정답 chunk 가 없으면 넣는다.
      약 10%는 정답 chunk 를 빼고 '확인되지 않습니다'로 답하는 부정 예시.
형식은 rag_generate.SYSTEM / user_prompt 와 동일.
"""
from __future__ import annotations

import argparse
import random
import re

from .chunking import load_chunks
from .common import EVAL, dump_jsonl, load_documents, load_jsonl
from .evalset import GEN_SYSTEM, SIMPLE_PROMPT, good_chunk, leaks
from .llm import LLMError, chat, parse_json
from .rag_generate import SYSTEM, user_prompt
from .retrieval import Retriever

REFUSAL = "제공된 규정에서 확인되지 않습니다. 검색된 근거에는 이 질문에 대한 내용이 없으므로 관련 부서(학사관리팀 등)에 확인하시기 바랍니다."
TABLE_DOC = "notice-556557"


def overlaps(a, b):
    return a["doc_id"] == b["doc_id"] and min(a["end"], b["end"]) > max(a["start"], b["start"])


def attach_citation(answer: str, n: int) -> str:
    """문장 끝마다 [n] 을 붙인다(이미 인용이 있으면 그대로)."""
    if re.search(r"\[\d+\]", answer):
        return answer
    sents = re.split(r"(?<=[.다요])\s+", answer.strip())
    return " ".join(s.rstrip() + f" [{n}]" if s and not s.endswith(f"[{n}]") else s for s in sents)


def make_context(retr, q, gold_span, k, rng, negative):
    ctx = retr.search(q, k=k + 5)
    gold = [c for c in retr.chunks if overlaps(c, gold_span)][:1]
    if negative:
        return [c for c in ctx if not overlaps(c, gold_span)][:k], None
    ctx = ctx[:k]
    for i, c in enumerate(ctx):
        if overlaps(c, gold_span):
            return ctx, i + 1
    if not gold:
        return None, None
    ctx = ctx[: k - 1]
    pos = rng.randrange(len(ctx) + 1)
    ctx.insert(pos, gold[0])
    return ctx, pos + 1


def table_items(eval_spans, n, rng):
    """이수기준표 행 -> (질문, 답, 근거 구간)."""
    doc = load_documents()[TABLE_DOC]
    text, pos, items = doc["text"], 0, []
    for line in text.split("\n"):
        s, e = pos, pos + len(line)
        pos = e + 1
        m = re.match(r"\[(.+?) 교육과정 이수 기준표\] (.+?): (.+)", line)
        if not m or any(overlaps({"doc_id": TABLE_DOC, "start": s, "end": e}, ev) for ev in eval_spans):
            continue
        year, major, rest = m.groups()
        fields = dict((k.strip(), v.strip()) for k, v in (re.match(r"(.+) (\S+)$", f).groups() for f in rest.split(", ") if re.match(r".+ \S+$", f)))
        grad = fields.get("졸업학점")
        major_total = next((v for k, v in fields.items() if k.endswith("전공/계") or k == "전공(필수포함)"), None)
        req = next((v for k, v in fields.items() if k.endswith("이수요건")), None)
        if not grad or not major_total:
            continue
        who = f"{year} {major.split()[-1]}"
        cond = f" {req} 과정으로" if req else ""
        q = rng.choice([
            f"{who} 학생이{cond} 졸업하려면 전공 학점과 졸업학점은 각각 몇 학점인가요?",
            f"{year}인데 {major.split()[-1]}{cond} 졸업하려면 전공은 몇 학점 이상, 총 몇 학점을 들어야 하나요?",
            f"{major.split()[-1]} {year.replace(' 입학자', '')} 입학생 기준으로{cond} 전공 이수학점과 졸업 학점 알려주세요.",
        ])
        a = f"{year} 기준 {major}{'의 ' + req + ' 과정' if req else ''}은 전공 {major_total}학점(필수 포함)을 이수해야 하며, 졸업학점은 {grad}학점입니다."
        items.append((q, a, {"doc_id": TABLE_DOC, "start": s, "end": e}))
    rng.shuffle(items)
    return items[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-llm", type=int, default=60)
    ap.add_argument("--n-table", type=int, default=80)
    ap.add_argument("--teacher", nargs="+", default=["groq:qwen/qwen3.8-27b"])
    ap.add_argument("--method", default="hybrid:KURE-v1")
    ap.add_argument("--strategy", default="fixed-512")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--neg-rate", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out_path = EVAL / "trainset.jsonl"
    rows = load_jsonl(out_path)
    done_src = {r["meta"].get("source") for r in rows}
    evals = load_jsonl(EVAL / "evalset.jsonl")
    ev_spans = [e for it in evals for e in it["evidence"]]
    retr = Retriever(a.method, a.strategy)

    def add(q, ans, span, source, kind):
        negative = rng.random() < a.neg_rate
        ctx, n = make_context(retr, q, span, a.k, rng, negative)
        if ctx is None:
            return False
        target = REFUSAL if negative else attach_citation(ans, n)
        rows.append({"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(q, ctx)},
                                  {"role": "assistant", "content": target}],
                     "meta": {"source": source, "kind": kind, "negative": negative}})
        dump_jsonl(out_path, rows)
        return True

    # 1) 표 기반 (LLM 호출 없음)
    n_tab = sum(r["meta"]["kind"] == "table" for r in rows)
    for q, ans, span in table_items(ev_spans, a.n_table * 2, rng):
        if n_tab >= a.n_table:
            break
        src = f"table:{span['start']}"
        if src not in done_src and add(q, ans, span, src, "table"):
            n_tab += 1

    # 2) LLM 기반 (1회 호출)
    n_llm = sum(r["meta"]["kind"] == "llm" for r in rows)
    pool = [c for c in load_chunks("article") if good_chunk(c) and c["doc_id"] != TABLE_DOC
            and not any(overlaps(c, e) for e in ev_spans)]
    rng.shuffle(pool)
    for i, c in enumerate(pool):
        if n_llm >= a.n_llm:
            break
        if f"llm:{c['chunk_id']}" in done_src:
            continue
        teacher = a.teacher[i % len(a.teacher)]
        try:
            o = parse_json(chat([{"role": "system", "content": GEN_SYSTEM},
                                 {"role": "user", "content": SIMPLE_PROMPT.format(title=c["title"], article=c["article"], text=c["text"])}],
                                teacher, temperature=0.7, json_mode=True, max_tokens=600)["text"])
        except LLMError as e:
            if "TPD" in str(e) or "per day" in str(e).lower():
                print("교사 모델 일일 토큰 한도 소진 -> 중단:", str(e)[:120]); break
            continue
        except ValueError:
            continue
        if o.get("skip") or not o.get("question") or leaks(o["question"], [c["title"]]):
            continue
        if add(o["question"].strip(), o["answer"].strip(), c, f"llm:{c['chunk_id']}", "llm"):
            n_llm += 1
            print(f"llm {n_llm}/{a.n_llm}", flush=True)
    from collections import Counter
    print("학습 데이터:", len(rows), Counter(r["meta"]["kind"] for r in rows), "negative", sum(r["meta"]["negative"] for r in rows))


if __name__ == "__main__":
    main()
