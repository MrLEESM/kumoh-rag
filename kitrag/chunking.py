"""chunk 분할.

모든 chunk 는 원문 위치(doc_id, start, end)를 가진다. 평가셋의 정답 근거도 원문 위치로 저장되므로
chunk 크기·방식을 바꿔도 같은 평가셋으로 공정하게 비교할 수 있다.

전략
- fixed-N   : 줄 경계를 지키며 N자 이하로 묶고, 약 15% 겹침. N이 줄보다 짧으면 줄을 자른다.
- article   : 조문(제n조) 단위. 조문이 1,200자를 넘으면 항(①②…) 경계에서 다시 나눈다.
              조문 패턴이 없는 문서(교육과정 PDF 등)는 fixed-800 으로 대체한다.
임베딩·BM25 입력에는 문서 제목과 조문 제목을 머리말로 붙인다(embed_text). 원문 위치 계산에는 영향 없다.
"""
from __future__ import annotations

import re

from .common import WORK, dump_jsonl, load_documents, load_jsonl

ARTICLE_RE = re.compile(r"^제\s*\d+\s*조(?:의\s*\d+)?\s*(?:\([^)\n]*\))?")
CHAPTER_RE = re.compile(r"^제\s*\d+\s*장")
PARA_RE = re.compile(r"^[①-⑳]")
STRATEGIES = ["fixed-256", "fixed-512", "fixed-1024", "article"]


def _lines_with_offsets(text: str):
    pos = 0
    for line in text.split("\n"):
        yield pos, pos + len(line), line
        pos += len(line) + 1


def _pack(spans, size: int, overlap: int):
    """(start, end) 줄 구간 목록을 size 이하 덩어리로 묶는다. 반환: [(start, end)]"""
    out, cur = [], []
    # 너무 긴 줄은 size 단위로 미리 자른다
    pieces = []
    for s, e in spans:
        while e - s > size:
            pieces.append((s, s + size)); s += size - overlap
        if e > s:
            pieces.append((s, e))
    i = 0
    while i < len(pieces):
        start = pieces[i][0]; j = i
        while j + 1 < len(pieces) and pieces[j + 1][1] - start <= size:
            j += 1
        out.append((start, pieces[j][1]))
        if j + 1 >= len(pieces):
            break
        # 겹침: 끝에서 overlap 자 이내로 시작하는 줄부터 다음 덩어리 시작
        k = j
        while k > i and pieces[j][1] - pieces[k][0] < overlap:
            k -= 1
        i = max(i + 1, k + 1 if pieces[j][1] - pieces[k][0] >= overlap else k)
    return out


def fixed_chunks(doc_id: str, text: str, size: int):
    spans = [(s, e) for s, e, ln in _lines_with_offsets(text) if ln.strip()]
    return [(s, e) for s, e in _pack(spans, size, overlap=int(size * 0.15))]


def article_chunks(doc_id: str, text: str, max_len: int = 1200):
    lines = list(_lines_with_offsets(text))
    if not any(ARTICLE_RE.match(ln) for _, _, ln in lines):
        return fixed_chunks(doc_id, text, 800)
    blocks, cur = [], []
    for s, e, ln in lines:
        if (ARTICLE_RE.match(ln) or CHAPTER_RE.match(ln)) and cur:
            blocks.append(cur); cur = []
        if ln.strip():
            cur.append((s, e, ln))
    if cur:
        blocks.append(cur)
    out = []
    for b in blocks:
        if b[-1][1] - b[0][0] <= max_len:
            out.append((b[0][0], b[-1][1])); continue
        # 긴 조문: 항 경계로 나눈다
        sub, cur = [], []
        for s, e, ln in b:
            if PARA_RE.match(ln) and cur and cur[-1][1] - cur[0][0] > 200:
                sub.append(cur); cur = []
            cur.append((s, e, ln))
        if cur:
            sub.append(cur)
        for sb in sub:
            if sb[-1][1] - sb[0][0] <= max_len:
                out.append((sb[0][0], sb[-1][1]))
            else:
                out.extend(_pack([(s, e) for s, e, _ in sb], max_len, 150))
    return out


def article_heading(text: str, start: int) -> str:
    """chunk 시작 위치 이전에서 가장 가까운 조문 제목."""
    head = ""
    line_end = text.find("\n", start)
    for s, e, ln in _lines_with_offsets(text[:line_end if line_end >= 0 else len(text)]):
        m = ARTICLE_RE.match(ln)
        if m:
            head = m.group(0)
    return head


def build(strategy: str):
    docs = load_documents()
    rows = []
    for doc_id, d in docs.items():
        text = d["text"]
        spans = article_chunks(doc_id, text) if strategy == "article" else fixed_chunks(doc_id, text, int(strategy.split("-")[1]))
        for i, (s, e) in enumerate(spans):
            body = text[s:e]
            if len(body.strip()) < 20:
                continue
            head = article_heading(text, s)
            rows.append({
                "chunk_id": f"{doc_id}#{i}", "doc_id": doc_id, "start": s, "end": e,
                "title": d["title"], "category": d["category"], "article": head,
                "text": body,
            })
    dump_jsonl(WORK / f"chunks_{strategy}.jsonl", rows)
    return rows


def load_chunks(strategy: str):
    rows = load_jsonl(WORK / f"chunks_{strategy}.jsonl")
    return rows or build(strategy)


def embed_text(c: dict) -> str:
    head = c["title"] + (f" {c['article']}" if c.get("article") and not c["text"].startswith(c["article"]) else "")
    return f"[{head}]\n{c['text']}"


if __name__ == "__main__":
    import statistics
    for st in STRATEGIES:
        rows = build(st)
        lens = [r["end"] - r["start"] for r in rows]
        print(f"{st:11s} chunks={len(rows):5d}  len mean={statistics.mean(lens):6.0f}  median={statistics.median(lens):5.0f}  max={max(lens)}")
