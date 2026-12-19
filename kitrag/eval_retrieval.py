"""검색 성능 평가.

정답 판정: chunk 와 근거 구간(doc_id, start, end)의 겹침이 min(근거 길이, chunk 길이)의 50% 이상이면
그 chunk 는 그 근거를 '찾았다'고 본다.

지표 (k = 5 기본)
- Recall@k : 근거 중 top-k 안에서 찾은 비율 (멀티홉은 근거 2개)
- Both@k   : 모든 근거를 찾았으면 1 (단순 문항은 Recall@k 와 같음)
- MRR@k    : 처음으로 어떤 근거든 찾은 순위의 역수
- nDCG@k   : 순위 i 의 chunk 가 아직 찾지 못한 근거를 새로 찾으면 rel=1, 이미 찾은 근거의 중복이면 0.
             IDCG = min(근거 수, k) 개가 맨 위에 있을 때. 큰 chunk 가 같은 근거를 여러 번 맞혀 점수가
             부풀려지는 것을 막는다.
- Ctx@k    : top-k chunk 총 글자 수 (LLM 입력 비용). chunk 가 클수록 Recall 은 오르지만 비용도 오른다.
"""
from __future__ import annotations

import argparse
import math
import time
from collections import defaultdict

import numpy as np

from .chunking import STRATEGIES, load_chunks
from .common import EVAL, RESULTS, dump_json, dump_jsonl, load_jsonl
from .retrieval import EMBEDDERS, emb_path, search_batch


def covers(chunk, ev, thr=0.5):
    if chunk["doc_id"] != ev["doc_id"]:
        return False
    ov = min(chunk["end"], ev["end"]) - max(chunk["start"], ev["start"])
    return ov > 0 and ov >= thr * min(ev["end"] - ev["start"], chunk["end"] - chunk["start"])


def score_item(ranked_chunks, evidence, k=5):
    found, first, gains = set(), None, []
    for i, c in enumerate(ranked_chunks[:k]):
        hit = {j for j, ev in enumerate(evidence) if covers(c, ev)}
        new = hit - found
        gains.append(1 if new else 0)
        if hit and first is None:
            first = i + 1
        found |= hit
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(evidence), k)))
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    return {"recall": len(found) / len(evidence), "both": float(len(found) == len(evidence)),
            "mrr": 1 / first if first else 0.0, "ndcg": dcg / ideal if ideal else 0.0,
            "ctx_chars": sum(c["end"] - c["start"] for c in ranked_chunks[:k])}


def evaluate(method, strategy, items, k=5):
    chunks = load_chunks(strategy)
    t0 = time.time()
    ranked = search_batch(method, strategy, [it["question"] for it in items], top_n=max(20, k))
    per = []
    for it, idx in zip(items, ranked):
        s = score_item([chunks[i] for i in idx], it["evidence"], k)
        per.append({"id": it["id"], "type": it["type"], **s, "top": [chunks[i]["chunk_id"] for i in idx[:k]]})
    return per, time.time() - t0


def summarize(per):
    out = {}
    groups = {"all": per, "simple": [p for p in per if p["type"] == "simple"],
              "multi_doc": [p for p in per if p["type"] == "multi_doc"]}
    for g, rows in groups.items():
        if rows:
            out[g] = {m: float(np.mean([r[m] for r in rows])) for m in ("recall", "both", "mrr", "ndcg", "ctx_chars")}
            out[g]["n"] = len(rows)
    return out


def bootstrap_diff(a, b, metric="ndcg", n=2000, seed=0):
    """두 설정의 문항별 점수 차이에 대한 부트스트랩 95% 신뢰구간."""
    rng = np.random.default_rng(seed)
    x = np.array([r[metric] for r in a]) - np.array([r[metric] for r in b])
    means = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["bm25", *EMBEDDERS, "hybrid:KURE-v1"])
    ap.add_argument("--strategies", nargs="+", default=STRATEGIES)
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--evalset", default=str(EVAL / "evalset.jsonl"))
    ap.add_argument("--only-ready", action="store_true", help="임베딩 캐시가 있는 조합만 평가")
    a = ap.parse_args()
    items = load_jsonl(a.evalset)
    old = {(r["method"], r["strategy"]): r for r in load_jsonl(RESULTS / "retrieval_summary.jsonl")}
    per_all = {}
    for st in a.strategies:
        for m in a.methods:
            dense = m.split(":")[-1]
            if a.only_ready and dense in EMBEDDERS and not emb_path(dense, st).exists():
                continue
            per, sec = evaluate(m, st, items, a.k)
            per_all[(m, st)] = per
            s = summarize(per)
            old[(m, st)] = {"method": m, "strategy": st, "k": a.k, "seconds": round(sec, 1), **s}
            dump_jsonl(RESULTS / "retrieval_per_item" / f"{m.replace(':', '_')}__{st}.jsonl", per)
            print(f"{m:18s} {st:11s} nDCG@{a.k}={s['all']['ndcg']:.3f} Recall={s['all']['recall']:.3f} "
                  f"MRR={s['all']['mrr']:.3f} Both(multi)={s.get('multi_doc', {}).get('both', float('nan')):.3f} "
                  f"ctx={s['all']['ctx_chars']:.0f}", flush=True)
    dump_jsonl(RESULTS / "retrieval_summary.jsonl", sorted(old.values(), key=lambda r: (r["strategy"], r["method"])))


if __name__ == "__main__":
    main()
