"""공통 경로, 입출력, 문서 로딩."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(os.environ.get("KITRAG_ROOT", Path(__file__).resolve().parent.parent))
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
WORK = DATA / "work"          # chunk, 임베딩 캐시, 색인
EVAL = DATA / "eval"
RESULTS = ROOT / "results"

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
except ImportError:  # pragma: no cover
    pass


def load_jsonl(path: Path):
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def dump_jsonl(path: Path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def dump_json(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


@lru_cache(maxsize=1)
def load_documents():
    """규정 172건 + 교육과정/학사안내 13건. 반환: {doc_id: {메타..., 'text': 본문}}"""
    docs = {}
    for meta in load_jsonl(PROCESSED / "documents.jsonl") + load_jsonl(PROCESSED / "web_documents.jsonl"):
        text = (PROCESSED / "docs" / f"{meta['doc_id']}.txt").read_text(encoding="utf-8")
        docs[meta["doc_id"]] = {**meta, "text": text}
    return docs
