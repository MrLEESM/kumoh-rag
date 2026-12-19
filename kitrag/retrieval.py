"""검색기: 밀집(임베딩) / BM25(Kiwi 형태소) / 하이브리드(RRF).

실험에서는 chunk 임베딩을 .npy 로 캐시하고 정확한 코사인 내적으로 순위를 매긴다(ChromaDB 의 HNSW 는
근사 검색이라 모델 간 비교에 잡음이 생김). 서비스용 색인은 index_chroma() 로 ChromaDB 에 만든다.
"""
from __future__ import annotations

import re
import time
from functools import lru_cache

import numpy as np

from .chunking import embed_text, load_chunks
from .common import WORK, load_jsonl

# 허깅페이스 공개 임베딩 모델
EMBEDDERS = {
    "KURE-v1":     {"hf": "nlpai-lab/KURE-v1", "q": "", "p": "", "max_len": 1024},
    "bge-m3":      {"hf": "BAAI/bge-m3", "q": "", "p": "", "max_len": 1024},
    "me5-base":    {"hf": "intfloat/multilingual-e5-base", "q": "query: ", "p": "passage: ", "max_len": 512},
    "ko-sroberta": {"hf": "jhgan/ko-sroberta-multitask", "q": "", "p": "", "max_len": 128},
}


import threading

_MODELS: dict = {}


def _device():
    """cuda(Colab) > mps(Apple Silicon Mac) > cpu"""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
_MODEL_LOCK = threading.Lock()


def get_model(name: str):
    """스레드 여러 개가 동시에 불러도 모델은 한 번만 메모리에 올린다."""
    with _MODEL_LOCK:
        if name not in _MODELS:
            from sentence_transformers import SentenceTransformer
            cfg = EMBEDDERS[name]
            m = SentenceTransformer(cfg["hf"], device=_device())
            m.max_seq_length = cfg["max_len"]
            _MODELS[name] = m
        return _MODELS[name]


def emb_path(name, strategy):
    return WORK / "emb" / f"{name}__{strategy}.npy"


def _key(text: str) -> str:
    import hashlib
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _cached_vectors(name, strategy):
    """캐시된 임베딩을 {텍스트 해시: 벡터} 로. 해시 파일이 없으면 이전 chunk 목록(.prev)으로 대응시킨다."""
    import json
    path = emb_path(name, strategy)
    if not path.exists():
        return {}
    E = np.load(path)
    kp = path.with_suffix(".keys.json")
    if kp.exists():
        keys = json.loads(kp.read_text())
    else:
        cfg = EMBEDDERS[name]
        prev = load_jsonl(WORK / f"chunks_{strategy}.prev.jsonl")
        cur = load_chunks(strategy)
        src = prev if len(prev) == len(E) else cur if len(cur) == len(E) else None
        if src is None:
            return {}
        keys = [_key(cfg["p"] + embed_text(c)) for c in src]
    return dict(zip(keys, E))


def encode_corpus(name: str, strategy: str, batch: int = 16):
    import json
    path = emb_path(name, strategy)
    kp = path.with_suffix(".keys.json")
    chunks = load_chunks(strategy)
    cfg = EMBEDDERS[name]
    texts = [cfg["p"] + embed_text(c) for c in chunks]
    keys = [_key(t) for t in texts]
    if path.exists() and kp.exists() and json.loads(kp.read_text()) == keys:
        return np.load(path)
    cache = _cached_vectors(name, strategy)
    todo = [i for i, k in enumerate(keys) if k not in cache]
    t0 = time.time()
    if todo:
        model = get_model(name)
        # 길이순 정렬로 패딩 낭비를 줄인다
        todo.sort(key=lambda i: len(texts[i]))
        vecs = model.encode([texts[i] for i in todo], batch_size=batch, normalize_embeddings=True,
                            show_progress_bar=False, convert_to_numpy=True)
        for i, v in zip(todo, vecs):
            cache[keys[i]] = v
    out = np.stack([cache[k] for k in keys]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    kp.write_text(json.dumps(keys))
    print(f"[embed] {name} {strategy}: {len(chunks)} chunks ({len(todo)} new), {time.time()-t0:.0f}s", flush=True)
    return out


def encode_queries(name: str, queries: list[str]):
    cfg = EMBEDDERS[name]
    return get_model(name).encode([cfg["q"] + q for q in queries], batch_size=16,
                                  normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)


# ----------------------------------------------------------------- BM25
_KIWI = None
KEEP = re.compile(r"^(NN|VV|VA|XR|SL|SN|NR|MM|SH)")


def tokenize(text: str):
    global _KIWI
    if _KIWI is None:
        from kiwipiepy import Kiwi
        _KIWI = Kiwi()
    toks = []
    for t in _KIWI.tokenize(text):
        if KEEP.match(t.tag):
            toks.append(t.form)
    return toks


@lru_cache(maxsize=8)
def bm25_index(strategy: str):
    from rank_bm25 import BM25Okapi
    chunks = load_chunks(strategy)
    return BM25Okapi([tokenize(embed_text(c)) for c in chunks])


def bm25_scores(strategy: str, query: str):
    return bm25_index(strategy).get_scores(tokenize(query))


# ----------------------------------------------------------------- 검색 API
def rrf(rankings, k: int = 60, n: int = 50):
    score = {}
    for r in rankings:
        for pos, idx in enumerate(r[:n * 2]):
            score[idx] = score.get(idx, 0.0) + 1.0 / (k + pos + 1)
    return [i for i, _ in sorted(score.items(), key=lambda x: -x[1])][:n]


def search_batch(method: str, strategy: str, queries: list[str], top_n: int = 20):
    """method: 'bm25' | 임베딩 이름 | 'hybrid:<임베딩 이름>'. 반환: 쿼리별 chunk 인덱스 순위 목록."""
    if method == "bm25":
        return [list(np.argsort(-bm25_scores(strategy, q))[:top_n]) for q in queries]
    if method.startswith("hybrid:"):
        dense = search_batch(method.split(":", 1)[1], strategy, queries, top_n=100)
        sparse = search_batch("bm25", strategy, queries, top_n=100)
        return [rrf([d, s], n=top_n) for d, s in zip(dense, sparse)]
    E = encode_corpus(method, strategy)
    Q = encode_queries(method, queries)
    S = Q @ E.T
    return [list(np.argsort(-s)[:top_n]) for s in S]


class Retriever:
    """서비스(UI, 답변 생성)용. 단일 질의 검색 결과를 chunk dict 목록으로 돌려준다.
    use_chroma=True 이면 밀집 검색을 ChromaDB 영구 색인에서 수행한다(index_chroma 로 미리 생성)."""

    def __init__(self, method: str = "hybrid:KURE-v1", strategy: str = "fixed-512", use_chroma: bool = False):
        self.method, self.strategy, self.use_chroma = method, strategy, use_chroma
        self.chunks = load_chunks(strategy)
        self.pos = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}
        self.col = None
        if use_chroma and method != "bm25":
            import chromadb
            name = method.split(":")[-1]
            client = chromadb.PersistentClient(path=str(WORK / "chroma"))
            self.col = client.get_collection(f"{name}__{strategy}".replace(".", "_"))

    def _chroma_rank(self, query: str, n: int):
        name = self.method.split(":")[-1]
        q = encode_queries(name, [query]).tolist()
        got = self.col.query(query_embeddings=q, n_results=n, include=[])
        return [self.pos[i] for i in got["ids"][0]]

    def search(self, query: str, k: int = 5, doc_filter=None):
        if self.col is not None:
            dense = self._chroma_rank(query, 100)
            idx = rrf([dense, search_batch("bm25", self.strategy, [query], 100)[0]], n=max(50, k)) \
                if self.method.startswith("hybrid:") else dense
        else:
            idx = search_batch(self.method, self.strategy, [query], top_n=max(50, k))[0]
        out = []
        for i in idx:
            c = self.chunks[i]
            if doc_filter and not doc_filter(c):
                continue
            out.append(c)
            if len(out) >= k:
                break
        return out


def index_chroma(name: str = "KURE-v1", strategy: str = "fixed-512"):
    """캐시된 임베딩을 ChromaDB 영구 색인으로 옮긴다(UI/배포용)."""
    import chromadb
    chunks = load_chunks(strategy)
    E = encode_corpus(name, strategy)
    client = chromadb.PersistentClient(path=str(WORK / "chroma"))
    col_name = f"{name}__{strategy}".replace(".", "_")
    try:
        client.delete_collection(col_name)
    except Exception:  # noqa: BLE001
        pass
    col = client.create_collection(col_name, metadata={"hnsw:space": "cosine"})
    for i in range(0, len(chunks), 500):
        part = chunks[i:i + 500]
        col.add(ids=[c["chunk_id"] for c in part], embeddings=E[i:i + 500].tolist(),
                documents=[c["text"] for c in part],
                metadatas=[{k: c[k] for k in ("doc_id", "title", "category", "article", "start", "end")} for c in part])
    print(f"[chroma] {col_name}: {col.count()} chunks")
    return col


if __name__ == "__main__":
    import sys
    # 인자: 모델:전략 목록. 예) ko-sroberta:fixed-512 KURE-v1:article
    jobs = sys.argv[1:]
    for j in jobs:
        m, st = j.split(":")
        encode_corpus(m, st)
