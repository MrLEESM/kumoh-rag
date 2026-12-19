"""자동 평가셋 구축.

유형
- simple    : 한 문서의 한 근거로 답할 수 있는 질의
- multi_doc : 서로 다른 두 문서의 근거를 모두 알아야 답할 수 있는 질의
              (주로 학칙/학사운영규정 + 교육과정·학사안내, 일부는 학칙 + 다른 규정)

검증 단계(자동)
1. 근거 인용문이 원문에 그대로 있는지 확인 -> 원문 위치(doc_id, start, end)로 저장
2. 질문에 규정명·조 번호가 들어가면 제외 (검색이 거저 맞히는 문제 방지)
3. multi_doc 은 문서 하나만 주고 답하게 해서, 한쪽만으로 완전히 답할 수 있으면 제외
4. 질문 중복 제거
"""
from __future__ import annotations

import argparse
import random
import re
import unicodedata

from .chunking import load_chunks
from .common import EVAL, dump_jsonl, load_documents, load_jsonl
from .llm import LLMError, chat, parse_json

STUDENT_CATS = {"학칙 및 학위수여규정", "교무행정", "학생행정", "교육과정", "학사안내"}
CURRICULUM_CATS = {"교육과정", "학사안내"}
TOPICS = ["졸업", "학점", "복수전공", "부전공", "융합전공", "연계전공", "휴학", "복학", "수강신청", "재수강",
          "성적", "평점", "교양", "전공필수", "편입", "조기졸업", "계절수업", "학사경고", "등록", "전과",
          "졸업논문", "학년", "수료", "학위", "외국어", "현장실습", "사회봉사", "장학", "제적", "자퇴"]

GEN_SYSTEM = ("당신은 국립금오공과대학교 규정 기반 질의응답 평가셋을 만드는 출제자다. "
              "주어진 근거 원문만 사용하고, 반드시 JSON 하나만 출력한다.")

SIMPLE_PROMPT = """아래 근거 원문으로 평가 문항 1개를 만든다.

규칙
- 학생이나 교직원이 실제로 물어볼 법한 자연스러운 질문으로 쓴다.
- 질문에 규정 이름, 조 번호(제n조), 항 번호를 쓰지 않는다. 내용만 보고 검색해야 찾을 수 있게 한다.
- 답은 근거 원문만으로 정확히 도출되어야 하며 1~3문장으로 쓴다. 숫자·기간·조건은 빠짐없이 쓴다.
- evidence 는 답의 핵심 근거를 원문에서 한 글자도 바꾸지 않고 연속으로 복사한 문장(20~300자)이다.
- 근거가 목차, 연혁, 부칙(시행일), 서식 등이라 좋은 문항을 만들 수 없으면 {{"skip": true}} 만 출력한다.

근거 원문 [{title} {article}]
{text}

출력 JSON 형식
{{"question": "...", "answer": "...", "evidence": "..."}}"""

MULTI_PROMPT = """아래 두 근거 원문 A, B 를 모두 알아야만 답할 수 있는 평가 문항 1개를 만든다.

규칙
- A 만 보거나 B 만 봐서는 완전한 답을 할 수 없어야 한다. 예: A 의 조건과 B 의 기준을 결합, A 의 원칙을 B 의 학과별 수치에 적용, 두 요건을 모두 나열.
- 학생이 실제로 물어볼 법한 자연스러운 질문으로 쓴다. 규정 이름, 조 번호를 쓰지 않는다.
- 답은 1~4문장, A 와 B 의 내용을 모두 반영한다.
- evidence_a, evidence_b 는 각각 A, B 원문에서 한 글자도 바꾸지 않고 연속으로 복사한 문장(20~300자)이다.
- 두 원문을 자연스럽게 연결할 수 없으면 {{"skip": true}} 만 출력한다.

근거 원문 A [{title_a} {article_a}]
{text_a}

근거 원문 B [{title_b} {article_b}]
{text_b}

출력 JSON 형식
{{"question": "...", "answer": "...", "evidence_a": "...", "evidence_b": "...", "why_both": "..."}}"""

SOLO_PROMPT = """질문: {question}

근거:
{text}

위 근거만으로 질문에 완전히(모든 조건과 수치까지) 답할 수 있으면 "YES", 일부만 답할 수 있거나 답할 수 없으면 "NO" 를 answerable 에 쓴다.
JSON: {{"answerable": "YES" 또는 "NO", "reason": "한 문장"}}"""


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    return re.sub(r"\s+", " ", s).strip()


def locate(doc_text: str, quote: str):
    """인용문의 원문 위치를 찾는다(공백 차이는 허용). 못 찾으면 None."""
    q = quote.strip().strip("\"'“”‘’")
    i = doc_text.find(q)
    if i >= 0:
        return i, i + len(q)
    # 공백 정규화 매칭: 원문 각 문자의 위치 매핑을 유지
    idx, buf = [], []
    for k, ch in enumerate(doc_text):
        if ch.isspace():
            if buf and buf[-1] == " ":
                continue
            buf.append(" "); idx.append(k)
        else:
            buf.append(ch); idx.append(k)
    flat, nq = "".join(buf), _norm(q)
    j = flat.find(nq)
    if j < 0 or not nq:
        return None
    return idx[j], idx[j + len(nq) - 1] + 1


def leaks(question: str, titles: list[str]) -> bool:
    if re.search(r"제\s*\d+\s*조|제\s*\d+\s*항", question):
        return True
    for t in titles:
        core = re.sub(r"^(?:국립)?금오공과대학교\s*|\(.*?\)|\[.*?\]", "", t).strip()
        if len(core) >= 6 and core.replace(" ", "") in question.replace(" ", ""):
            return True
    return False


_BUCHIK = {}


def buchik_start(doc_id: str) -> int:
    """문서에서 첫 '부칙' 줄의 위치(없으면 문서 길이). 부칙 이후는 시행일·경과조치라 출제에서 뺀다."""
    if doc_id not in _BUCHIK:
        t = load_documents()[doc_id]["text"]
        m = re.search(r"(?m)^\s*부\s*칙", t)
        _BUCHIK[doc_id] = m.start() if m else len(t)
    return _BUCHIK[doc_id]


def good_chunk(c) -> bool:
    t = c["text"]
    if len(t) < 120 or c["start"] >= buchik_start(c["doc_id"]):
        return False
    if re.search(r"부\s*칙|시행일|경과조치|별지\s*제?\d*\s*호?\s*서식|개정\s*\d{4}\.", t[:40]):
        return False
    return True


def sample_simple(n, rng):
    chunks = [c for c in load_chunks("article") if good_chunk(c)]
    student = [c for c in chunks if c["category"] in STUDENT_CATS]
    other = [c for c in chunks if c["category"] not in STUDENT_CATS]
    picks = rng.sample(student, min(len(student), int(n * 0.6))) + rng.sample(other, min(len(other), n - int(n * 0.6)))
    rng.shuffle(picks)
    return picks


def sample_pairs(n, rng):
    docs = load_documents()
    art = [c for c in load_chunks("article") if good_chunk(c)]
    core = [c for c in art if c["category"] == "학칙 및 학위수여규정"]
    curr = [c for c in load_chunks("fixed-512") if c["category"] in CURRICULUM_CATS and len(c["text"]) > 150]
    other = [c for c in art if c["category"] not in ("학칙 및 학위수여규정",) and c["category"] not in CURRICULUM_CATS]
    pairs, tries = [], 0
    while len(pairs) < n and tries < n * 50:
        tries += 1
        topic = rng.choice(TOPICS)
        a_pool = [c for c in core if topic in c["text"]]
        b_pool = [c for c in (curr if rng.random() < 0.7 else other) if topic in c["text"]]
        if not a_pool or not b_pool:
            continue
        a, b = rng.choice(a_pool), rng.choice(b_pool)
        if a["doc_id"] == b["doc_id"]:
            continue
        key = (a["chunk_id"], b["chunk_id"])
        if key in {(x[0]["chunk_id"], x[1]["chunk_id"]) for x in pairs}:
            continue
        pairs.append((a, b, topic))
    return pairs


def make_simple(c, model):
    r = chat([{"role": "system", "content": GEN_SYSTEM},
              {"role": "user", "content": SIMPLE_PROMPT.format(title=c["title"], article=c["article"], text=c["text"])}],
             model, temperature=0.4, json_mode=True)
    o = parse_json(r["text"])
    if o.get("skip"):
        return None, "skip"
    docs = load_documents()
    loc = locate(docs[c["doc_id"]]["text"], o.get("evidence", ""))
    if not loc:
        return None, "evidence_not_found"
    if leaks(o["question"], [c["title"]]):
        return None, "leak"
    return {"type": "simple", "question": o["question"].strip(), "answer": o["answer"].strip(),
            "evidence": [{"doc_id": c["doc_id"], "start": loc[0], "end": loc[1], "title": c["title"],
                          "text": docs[c["doc_id"]]["text"][loc[0]:loc[1]]}],
            "source_chunks": [c["chunk_id"]], "generator": r["model"]}, "ok"


def make_multi(a, b, topic, model, check_model):
    r = chat([{"role": "system", "content": GEN_SYSTEM},
              {"role": "user", "content": MULTI_PROMPT.format(title_a=a["title"], article_a=a["article"], text_a=a["text"],
                                                              title_b=b["title"], article_b=b["article"], text_b=b["text"])}],
             model, temperature=0.4, json_mode=True, max_tokens=1500)
    o = parse_json(r["text"])
    if o.get("skip"):
        return None, "skip"
    docs = load_documents()
    la = locate(docs[a["doc_id"]]["text"], o.get("evidence_a", ""))
    lb = locate(docs[b["doc_id"]]["text"], o.get("evidence_b", ""))
    if not la or not lb:
        return None, "evidence_not_found"
    if leaks(o["question"], [a["title"], b["title"]]):
        return None, "leak"
    # 한쪽 문서만으로 풀리는지 검사
    for c in (a, b):
        s = chat([{"role": "user", "content": SOLO_PROMPT.format(question=o["question"], text=c["text"])}],
                 check_model, json_mode=True, max_tokens=300)
        if str(parse_json(s["text"]).get("answerable", "")).upper().startswith("Y"):
            return None, "single_doc_solvable"
    ev = [{"doc_id": a["doc_id"], "start": la[0], "end": la[1], "title": a["title"], "text": docs[a["doc_id"]]["text"][la[0]:la[1]]},
          {"doc_id": b["doc_id"], "start": lb[0], "end": lb[1], "title": b["title"], "text": docs[b["doc_id"]]["text"][lb[0]:lb[1]]}]
    kind = "학칙+교육과정" if b["category"] in CURRICULUM_CATS else "학칙+규정"
    return {"type": "multi_doc", "subtype": kind, "topic": topic, "question": o["question"].strip(),
            "answer": o["answer"].strip(), "why_both": o.get("why_both", ""), "evidence": ev,
            "source_chunks": [a["chunk_id"], b["chunk_id"]], "generator": r["model"]}, "ok"


VERIFY_PROMPT = """평가 문항의 품질을 검수한다.

[질문]
{question}

[정답]
{answer}

[근거]
{evidence}

판정 기준
- supported: 정답의 모든 사실(숫자, 기간, 조건, 주체)이 근거에 명시되어 있으면 YES. 근거에 없는 추론·추측·과장이 하나라도 있으면 NO.
- answerable: 질문이 모호하지 않고 근거로 답이 하나로 정해지면 YES.
- natural: 학생·교직원이 실제로 물을 법한 자연스러운 질문이면 YES.
JSON: {{"supported": "YES|NO", "answerable": "YES|NO", "natural": "YES|NO", "reason": "한 문장"}}"""


def verify(rows, model):
    """정답이 근거로 뒷받침되는지 독립 모델로 검수. 통과 못 한 문항은 제외."""
    kept, dropped = [], []
    docs = load_documents()
    for r in rows:
        if r.get("verified"):
            kept.append(r); continue
        ev = "\n\n".join(f"({i}) {e['title']}\n" + docs[e['doc_id']]['text'][max(0, e['start'] - 120): e['end'] + 120]
                          for i, e in enumerate(r["evidence"], 1))
        try:
            o = parse_json(chat([{"role": "user", "content": VERIFY_PROMPT.format(
                question=r["question"], answer=r["answer"], evidence=ev)}], model, json_mode=True, max_tokens=600)["text"])
        except (LLMError, ValueError) as e:
            r["verify_error"] = str(e)[:100]; dropped.append(r); continue
        ok = all(str(o.get(k, "")).upper().startswith("Y") for k in ("supported", "answerable", "natural"))
        r["verify"] = {k: o.get(k) for k in ("supported", "answerable", "natural", "reason")}
        (kept if ok else dropped).append(r)
        if ok:
            r["verified"] = True
        print(f"verify {len(kept)} kept / {len(dropped)} dropped", flush=True)
    return kept, dropped


def dedupe(rows):
    seen, out = [], []
    for r in rows:
        q = set(re.findall(r"[가-힣A-Za-z0-9]{2,}", r["question"]))
        if any(len(q & s) / max(1, len(q | s)) > 0.7 for s in seen):
            continue
        seen.append(q); out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simple", type=int, default=60)
    ap.add_argument("--multi", type=int, default=40)
    ap.add_argument("--model", default="z-ai/glm-5.3-flash")
    ap.add_argument("--check-model", default="z-ai/glm-5.3-flash")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--verify-model", default="", help="정답-근거 일치 검수 모델(비우면 생략)")
    ap.add_argument("--out", default=str(EVAL / "evalset.jsonl"))
    a = ap.parse_args()
    rng = random.Random(a.seed)
    log, rows = [], load_jsonl(a.out)
    have_s = sum(r["type"] == "simple" for r in rows)
    have_m = sum(r["type"] == "multi_doc" for r in rows)
    used = {cid for r in rows for cid in r["source_chunks"]}

    for c in sample_simple(int((a.simple - have_s) * 1.5) + 5, rng):
        if have_s >= a.simple:
            break
        if c["chunk_id"] in used:
            continue
        try:
            item, why = make_simple(c, a.model)
        except (LLMError, ValueError, KeyError) as e:
            item, why = None, f"error:{str(e)[:80]}"
        log.append({"type": "simple", "chunk": c["chunk_id"], "result": why})
        if item:
            have_s += 1; used.add(c["chunk_id"]); rows.append(item)
            dump_jsonl(a.out, rows)
        print(f"simple {have_s}/{a.simple} {why}", flush=True)

    for x, y, topic in sample_pairs(int((a.multi - have_m) * 3) + 10, rng):
        if have_m >= a.multi:
            break
        try:
            item, why = make_multi(x, y, topic, a.model, a.check_model)
        except (LLMError, ValueError, KeyError) as e:
            item, why = None, f"error:{str(e)[:80]}"
        log.append({"type": "multi_doc", "chunks": [x["chunk_id"], y["chunk_id"]], "result": why})
        if item:
            have_m += 1; rows.append(item)
            dump_jsonl(a.out, rows)
        print(f"multi {have_m}/{a.multi} {why}", flush=True)

    rows = dedupe(rows)
    if a.verify_model:
        rows, dropped = verify(rows, a.verify_model)
        dump_jsonl(EVAL / "evalset_rejected.jsonl", load_jsonl(EVAL / "evalset_rejected.jsonl") + dropped)
    for i, r in enumerate(rows, 1):
        r["id"] = f"q{i:03d}"
        r.setdefault("status", "auto_verified")
    dump_jsonl(a.out, rows)
    dump_jsonl(EVAL / "evalset_build_log.jsonl", load_jsonl(EVAL / "evalset_build_log.jsonl") + log)
    from collections import Counter
    print("완료:", Counter(r["type"] for r in rows), Counter(l["result"].split(":")[0] for l in log))


def finalize(verify_model):
    """생성 중단 후 마무리: 중복 제거 -> 독립 검수 -> id 부여."""
    rows = dedupe(load_jsonl(EVAL / "evalset.jsonl"))
    rows, dropped = verify(rows, verify_model) if verify_model else (rows, [])
    for i, r in enumerate(rows, 1):
        r["id"] = f"q{i:03d}"
        r["status"] = "auto_verified" if verify_model else "auto"
    dump_jsonl(EVAL / "evalset.jsonl", rows)
    dump_jsonl(EVAL / "evalset_rejected.jsonl", dropped)
    from collections import Counter
    print("최종:", Counter(r["type"] for r in rows), "제외:", len(dropped))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "finalize":
        finalize(sys.argv[2] if len(sys.argv) > 2 else "")
    else:
        main()


# ----------------------------------------------------------------- 규칙 기반 멀티홉 (학칙 + 교육과정)
# LLM 이 만든 멀티홉 문항은 검수 통과율이 낮아(31문항 중 10), 근거 결합이 확실한 규칙 기반 문항을 보탠다.
# 정답은 원문 값에서 바로 계산하므로 검수가 필요 없다. 학습 데이터 템플릿(전공/졸업학점 질의)과 다른 문형을 쓴다.
SURYO = {110: [25, 55, 85, 110], 120: [30, 60, 90, 120], 130: [33, 65, 98, 130], 160: [33, 65, 98, 130, 160]}


def _span_of(doc_id, start_marker, end_marker):
    t = load_documents()[doc_id]["text"]
    s = t.find(start_marker)
    e = t.find(end_marker, s + 1)
    return {"doc_id": doc_id, "start": s, "end": e, "title": load_documents()[doc_id]["title"], "text": t[s:e]}


def _table_rows(year_prefix):
    doc = load_documents()["notice-556557"]
    pos, out = 0, []
    for line in doc["text"].split("\n"):
        s, e = pos, pos + len(line); pos = e + 1
        m = re.match(r"\[(" + year_prefix + r"[^\]]*?) 교육과정 이수 기준표\] (.+?): (.+)", line)
        if not m:
            continue
        f = {}
        for part in m.group(3).split(", "):
            mm = re.match(r"(.+) (\S+)$", part)
            if mm:
                f[mm.group(1).strip()] = mm.group(2)
        grad = f.get("졸업학점")
        mt = next((v for k, v in f.items() if k.endswith("전공/계")), None)
        req = next((v for k, v in f.items() if k.endswith("이수요건")), None)
        gen = [(k.split("/")[-1], v) for k, v in f.items() if k.startswith("교양/계")]
        if grad and grad.isdigit() and mt:
            out.append({"year": m.group(1), "major": m.group(2), "short": m.group(2).split()[-1], "grad": int(grad),
                        "major_total": mt, "req": req, "gen": gen,
                        "ev": {"doc_id": "notice-556557", "start": s, "end": e, "title": doc["title"], "text": line}})
    return out


def template_multi(n1=7, n2=7, n3=6, seed=11):
    rng = random.Random(seed)
    a64 = _span_of("512974", "제64조(졸업학점)", "\n제65조")
    a63 = _span_of("512974", "제63조(학년 수료)", "\n2.\n3.")
    grad_page = _span_of("web-sub02_03_03_06", "① 8학기", "⑦ 추가이수과정")
    rows25 = _table_rows("2025학년도 이후")
    rows_all = _table_rows("20")
    items = []

    def gen_txt(r):
        if not r["gen"]:
            return ""
        if len(r["gen"]) == 1:
            return f", 교양은 {r['gen'][0][1]}학점"
        return ", 교양은 " + "·".join(f"{'공학인증' if k == '인증' else '비인증' if k == '비인증' else k} {v}학점" for k, v in r["gen"])

    for r in rng.sample(rows25, min(n1, len(rows25))):
        req = f" {r['req']} 과정으로" if r["req"] else ""
        q = rng.choice([f"{r['year']}인 {r['short']} 학생이{req} 졸업하려면 학점과 성적은 어떤 기준을 넘어야 하나요?",
                        f"{r['short']}{req} 졸업하려는 {r['year'].replace(' 입학자', '')} 학번인데, 졸업에 필요한 학점과 평점 조건을 알려주세요."])
        a = (f"{r['year']} {r['major']}{' ' + r['req'] + ' 과정' if r['req'] else ''}은 졸업학점 {r['grad']}학점을 취득해야 하며, "
             f"그중 전공은 {r['major_total']}학점(필수 포함){gen_txt(r)}을 이수해야 합니다. 또한 학칙에 따라 전 학년 성적 평점평균이 2.00 이상이어야 합니다.")
        items.append({"type": "multi_doc", "subtype": "학칙+교육과정", "generator": "rule:graduation", "question": q, "answer": a,
                      "evidence": [r["ev"], a64], "source_chunks": []})

    # 학년 수료: 졸업학점이 다른 전공을 고루 섞는다
    by_grad = {}
    for r in rows_all:
        if r["grad"] in SURYO:
            by_grad.setdefault(r["grad"], []).append(r)
    picks = []
    for g in (160, 120, 130, 110):
        if by_grad.get(g):
            picks += rng.sample(by_grad[g], min(2 if g != 130 else 3, len(by_grad[g])))
    for r in picks[:n2]:
        k = rng.choice([2, 3]) if r["grad"] != 160 else rng.choice([3, 4])
        v = SURYO[r["grad"]][k - 1]
        q = rng.choice([f"{r['year']}인 {r['short']} 학생이 {k}학년 수료로 인정받으려면 최소 몇 학점을 따야 하나요?",
                        f"{r['short']} {r['year'].replace(' 입학자', '')} 입학생은 제{k}학년 수료 기준 학점이 몇 학점인가요?"])
        a = (f"{r['year']} {r['major']}의 졸업학점은 {r['grad']}학점입니다. 학칙의 학년별 수료학점 기준에서 졸업학점 {r['grad']}학점인 경우 "
             f"제{k}학년 수료에는 {v}학점 이상을 취득해야 합니다(해당 학년까지 등록 필요).")
        items.append({"type": "multi_doc", "subtype": "학칙+교육과정", "generator": "rule:suryo", "question": q, "answer": a,
                      "evidence": [r["ev"], a63], "source_chunks": []})

    cands = [r for r in rows25 if "IT융합" not in r["major"]]
    for r in rng.sample(cands, min(n3, len(cands))):
        q = f"2025학년도 이후 입학한 {r['short']} 학생{'(' + r['req'] + ')' if r['req'] else ''}이 졸업하려면 학점 외에 어떤 요건을 더 갖춰야 하고, 졸업학점은 몇 학점인가요?"
        a = (f"졸업학점은 {r['grad']}학점(전공 {r['major_total']}학점 포함)이며, 성적 평점평균 2.0 이상이어야 합니다. "
             f"그 밖에 졸업논문(또는 졸업전공시험) 합격, 비교과 마일리지와 자기주도 마일리지 합 1,000점 이상(편입생 500점), "
             f"'사회봉사1' 교과목 이수(2025학년도 이후 입학자부터 해당)를 충족해야 합니다.")
        items.append({"type": "multi_doc", "subtype": "학칙+교육과정", "generator": "rule:grad_requirements", "question": q, "answer": a,
                      "evidence": [r["ev"], grad_page], "source_chunks": []})
    return items
