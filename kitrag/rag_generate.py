"""RAG 답변 생성과 채점.

1) contexts : 평가 문항별 검색 결과(top-k chunk)를 고정해 저장. 모든 LLM·파인튜닝 모델이 같은 근거를 받는다.
2) generate : OpenRouter 모델별 답변 생성
3) judge    : 비교 대상이 아닌 별도 채점 모델이 0~4점으로 채점
              - correctness  : 기준 정답과 비교한 정확성
              - completeness : 기준 정답의 조건·수치를 빠짐없이 담았는지
              (무료 토큰 한도 때문에 근거 원문은 채점 입력에서 뺀다. 근거 충실성은 인용 비율로 대신 본다)
              (무료 토큰 한도 때문에 근거 원문은 채점 입력에서 뺀다. 근거 충실성은 인용 비율로 대신 본다)
              + 자동 지표: 인용 번호 유효성, 답변 길이, 지연시간, 토큰
외부에서 만든 답변(파인튜닝 모델 등)은 --answers 로 넣어 같은 기준으로 채점한다.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import re
from collections import defaultdict

import numpy as np

from .chunking import embed_text
from .common import EVAL, RESULTS, dump_jsonl, load_jsonl
from .llm import LLMError, chat, parse_json
from .retrieval import Retriever

SYSTEM = ("당신은 국립금오공과대학교 규정 안내 도우미다. 반드시 제공된 [근거]만 사용해 한국어로 답한다.\n"
          "- 답의 각 내용 뒤에 근거 번호를 [1], [2] 형식으로 붙인다.\n"
          "- 숫자, 기간, 조건은 근거에 적힌 그대로 정확히 쓴다.\n"
          "- 근거에 없는 내용은 추측하지 말고 '제공된 규정에서 확인되지 않습니다'라고 말한다.\n"
          "- 3~6문장으로 간결하게 답한다.")


def format_context(chunks):
    return "\n\n".join(f"[{i}] {c['title']} {c.get('article', '')}\n{c['text']}" for i, c in enumerate(chunks, 1))


def user_prompt(question, chunks):
    return f"[근거]\n{format_context(chunks)}\n\n[질문]\n{question}"


JUDGE = """RAG 답변을 기준 정답과 비교해 채점한다. JSON 만 출력한다.

[질문]
{question}

[기준 정답]
{reference}

[모델 답변]
{answer}

각 0~4 정수.
- correctness: 기준 정답과 사실(숫자·기간·조건·주체)이 일치하는가. 4=완전 일치, 2=일부 맞음/일부 틀림·누락, 0=틀림·무관·답변 거부.
- completeness: 기준 정답의 핵심 조건·수치·예외를 빠짐없이 담았는가.
기준 정답에 없는 내용을 덧붙인 것은 사실과 모순될 때만 감점한다.
JSON: {{"correctness": n, "completeness": n, "rationale": "한 문장"}}"""


def build_contexts(method, strategy, k, out):
    r = Retriever(method, strategy)
    items = load_jsonl(EVAL / "evalset.jsonl")
    rows = []
    for it in items:
        ch = r.search(it["question"], k=k)
        rows.append({"id": it["id"], "type": it["type"], "question": it["question"], "reference": it["answer"],
                     "retrieval": {"method": method, "strategy": strategy, "k": k},
                     "chunks": [{k_: c[k_] for k_ in ("chunk_id", "doc_id", "start", "end", "title", "article", "text")} for c in ch]})
    dump_jsonl(out, rows)
    print(f"contexts: {len(rows)} -> {out}")
    return rows


def gen_one(model, ctx, max_tokens=None):
    # 무료 추론형 모델(nemotron 등)은 사고 토큰을 많이 써서 넉넉히 준다
    max_tokens = max_tokens or (3000 if model.endswith(":free") else 700)
    try:
        r = chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(ctx["question"], ctx["chunks"])}],
                 model, temperature=0.0, max_tokens=max_tokens)
        return {"id": ctx["id"], "model": model, "actual_model": r["model"], "answer": r["text"].strip(),
                "latency": r["latency"], "usage": r["usage"], "status": "ok"}
    except LLMError as e:
        return {"id": ctx["id"], "model": model, "answer": "", "status": "error", "error": str(e)[:300]}


def judge_one(judge_model, ctx, ans):
    if ans.get("status") != "ok" or not ans.get("answer"):
        return {"correctness": 0, "completeness": 0, "rationale": "생성 실패", "judge_status": "gen_error"}
    try:
        r = chat([{"role": "user", "content": JUDGE.format(question=ctx["question"], reference=ctx["reference"],
                                                            answer=strip_think(ans["answer"]))}],
                 judge_model, json_mode=True, max_tokens=500)
        o = parse_json(r["text"])
        return {k: int(o.get(k, 0)) for k in ("correctness", "completeness")} | \
               {"rationale": o.get("rationale", ""), "judge_status": "ok", "judge_model": r["model"]}
    except (LLMError, ValueError, TypeError) as e:
        return {"correctness": None, "completeness": None, "rationale": str(e)[:200], "judge_status": "error"}


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def number_recall(reference: str, answer: str):
    """기준 정답의 숫자(학점·기간·비율 등)가 답변에 들어 있는 비율. 숫자가 없으면 None."""
    nums = set(re.findall(r"\d+(?:\.\d+)?", reference))
    if not nums:
        return None
    got = set(re.findall(r"\d+(?:\.\d+)?", answer or ""))
    return len(nums & got) / len(nums)


def refused(answer: str) -> bool:
    return "확인되지 않습니다" in (answer or "")


def citation_check(answer, k):
    nums = [int(x) for x in re.findall(r"\[(\d+)\]", answer)]
    return {"has_citation": bool(nums), "invalid_citation": any(n < 1 or n > k for n in nums)}


def run(models, judge_model, ctx_path, tag, workers=4, answers_path=None, ids=None, judge=True):
    ctxs = {c["id"]: c for c in load_jsonl(ctx_path) if not ids or c["id"] in ids}
    out_path = RESULTS / "generation" / f"{tag}.jsonl"
    prev = load_jsonl(out_path)
    # 채점 완료 행은 그대로, 생성만 된 행은 답변 재사용(무료 한도 절약)
    done = {(r["model"], r["id"]): r for r in prev if r.get("judge_status") == "ok"}
    answered = {(r["model"], r["id"]): r for r in prev if r.get("status") == "ok" and (r["model"], r["id"]) not in done}
    jobs = []
    if answers_path:   # 외부 답변 채점
        for a in load_jsonl(answers_path):
            if a["id"] in ctxs and (a["model"], a["id"]) not in done:
                jobs.append(("ext", a))
    else:
        for cid in ctxs:          # 문항 단위로 모델을 번갈아: 한도가 중간에 끊겨도 모델별 표본이 고르게 남는다
            for m in models:
                if (m, cid) in done:
                    continue
                if (m, cid) in answered:
                    jobs.append(("ext", answered[(m, cid)]))
                else:
                    jobs.append(("gen", {"model": m, "id": cid}))
    rows = list(done.values())

    def work(job):
        kind, j = job
        ctx = ctxs[j["id"]]
        ans = gen_one(j["model"], ctx) if kind == "gen" else {k: v for k, v in j.items() if k in ("id", "model", "actual_model", "answer", "latency", "usage", "status", "error")}
        ans.setdefault("status", "ok")
        sc = judge_one(judge_model, ctx, ans) if judge else {"judge_status": "pending"}
        k = len(ctx["chunks"])
        return {**ans, "type": ctx["type"], **sc, **citation_check(ans.get("answer", ""), k),
                "num_recall": number_recall(ctx["reference"], strip_think(ans.get("answer", ""))),
                "refused": refused(ans.get("answer", ""))}

    with cf.ThreadPoolExecutor(workers) as ex:
        for i, row in enumerate(ex.map(work, jobs), 1):
            rows.append(row)
            if i % 10 == 0 or i == len(jobs):
                dump_jsonl(out_path, rows)
                print(f"{tag}: {i}/{len(jobs)}", flush=True)
    dump_jsonl(out_path, rows)
    return summarize(rows)


def summarize(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["model"]].append(r)
    table = []
    for m, rs in by.items():
        ok = [r for r in rs if r.get("judge_status") == "ok"]
        def mean(key, sub=None):
            xs = [r[key] for r in (sub if sub is not None else ok) if r.get(key) is not None]
            return float(np.mean(xs)) if xs else float("nan")
        multi = [r for r in ok if r["type"] == "multi_doc"]
        simple = [r for r in ok if r["type"] == "simple"]
        toks = [r.get("usage", {}).get("completion_tokens", 0) or 0 for r in rs if r.get("status") == "ok"]
        table.append({
            "model": m, "n": len(rs), "judged": len(ok),
            "gen_error_rate": sum(r.get("status") != "ok" for r in rs) / len(rs),
            "correctness": mean("correctness"), "completeness": mean("completeness"),
            "num_recall": float(np.mean([r["num_recall"] for r in rs if r.get("num_recall") is not None])) if any(r.get("num_recall") is not None for r in rs) else float("nan"),
            "refusal_rate": float(np.mean([bool(r.get("refused")) for r in rs])),
            "correct_simple": mean("correctness", simple), "correct_multi": mean("correctness", multi),
            "accuracy@3": float(np.mean([r["correctness"] >= 3 for r in ok])) if ok else float("nan"),
            "citation_rate": float(np.mean([r.get("has_citation", False) for r in rs])),
            "latency_s": mean("latency", [r for r in rs if r.get("latency")]),
            "out_tokens": float(np.mean(toks)) if toks else float("nan"),
        })
    return sorted(table, key=lambda r: -r["correctness"] if r["correctness"] == r["correctness"] else 0)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    x = sp.add_parser("contexts")
    x.add_argument("--method", default="hybrid:KURE-v1"); x.add_argument("--strategy", default="fixed-512")
    x.add_argument("-k", type=int, default=5); x.add_argument("--out", default=str(EVAL / "contexts.jsonl"))
    x = sp.add_parser("run")
    x.add_argument("--models", nargs="+", default=[])
    x.add_argument("--judge", default="groq:openai/gpt-oss-20b")
    x.add_argument("--contexts", default=str(EVAL / "contexts.jsonl"))
    x.add_argument("--tag", default="llm_compare")
    x.add_argument("--answers", help="외부에서 생성한 답변 JSONL(id, model, answer)")
    x.add_argument("--workers", type=int, default=4)
    x.add_argument("--subset", help="subsets.json 의 키 (예: llm_compare_30)")
    x.add_argument("--no-judge", action="store_true", help="답변만 생성하고 채점은 나중에")
    a = ap.parse_args()
    if a.cmd == "contexts":
        build_contexts(a.method, a.strategy, a.k, a.out)
    else:
        import json as _json
        ids = set(_json.load(open(EVAL / "subsets.json"))[a.subset]) if a.subset else None
        table = run(a.models, a.judge, a.contexts, a.tag, a.workers, a.answers, ids=ids, judge=not a.no_judge)
        dump_jsonl(RESULTS / "generation" / f"{a.tag}_summary.jsonl", table)
        for r in table:
            print(f"{r['model']:40s} correct={r['correctness']:.2f} numrec={r['num_recall']:.2f} "
                  f"compl={r['completeness']:.2f} acc@3={r['accuracy@3']:.2f} multi={r['correct_multi']:.2f} "
                  f"err={r['gen_error_rate']:.2f} lat={r['latency_s']:.1f}s")


if __name__ == "__main__":
    main()
