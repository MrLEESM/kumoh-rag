"""금오공과대학교 규정집 크롤러.

사용법
    python crawl_regulations.py crawl     # 목록 + 상세 + 전문 첨부 다운로드
    python crawl_regulations.py extract   # HWP/HWPX/PDF -> 텍스트
    python crawl_regulations.py all       # 둘 다
    python crawl_regulations.py stats     # 수집 결과 요약

출력 (기본 --out ../data)
    raw/manifest.jsonl          규정 1건당 1줄 (메타데이터 + 첨부 목록)
    raw/files/                  원본 첨부 (전문만, 기본값)
    processed/documents.jsonl   추출 성공 문서 메타데이터 + 글자수
    processed/docs/<doc_id>.txt 정제된 전문 텍스트
    processed/failures.jsonl    추출 실패 목록

설계 메모
- 상세 페이지 첨부는 [전문]과 [신구조문 대비표] 두 구역으로 나뉜다. 대비표에는 개정 전 조문이 섞여
  있어 RAG 근거로 쓰면 틀린 답이 나오므로 기본값은 전문만 받는다(--all-sections 로 둘 다).
- 폐지규정 분류는 현행 규정이 아니므로 기본 제외(--include-abolished 로 포함).
- 학교 방화벽이 비브라우저 User-Agent 를 차단하므로 브라우저 UA 를 쓰고, 요청 간 지연을 둔다.
- 재실행 시 이미 받은 파일(sha256 기록 존재 + 파일 존재)은 건너뛴다.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import subprocess
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

BASE = "https://www.kumoh.ac.kr/ko/sub01_04.do"
UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/129.0 Safari/537.36")
ABOLISHED = "폐지규정"


# ----------------------------------------------------------------- 공통
def dump_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def load_jsonl(path: Path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def safe_name(s: str, limit: int = 120) -> str:
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", s)
    s = re.sub(r"\s+", " ", s).strip(" .")
    return s[:limit] or "unnamed"


class Client:
    def __init__(self, delay: float):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": UA, "Accept-Language": "ko-KR,ko;q=0.9", "Referer": BASE})
        self.delay = delay

    def get(self, url: str) -> requests.Response:
        last = None
        for attempt in range(5):
            try:
                r = self.s.get(url, timeout=60)
                r.raise_for_status()
                # 방화벽 차단 페이지는 200 으로 짧은 본문을 준다
                if len(r.content) < 400 and b"CODE-WF" in r.content:
                    raise requests.RequestException("blocked by WAF (CODE-WF)")
                time.sleep(self.delay)
                return r
            except requests.RequestException as e:
                last = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"GET 실패: {url} ({last})")


# ----------------------------------------------------------------- 목록/상세
def parse_list(page_html: str):
    soup = BeautifulSoup(page_html, "html.parser")
    rows = []
    for tr in soup.select("div.board-list01 tbody tr"):
        a = tr.select_one("td.title a[href*='articleNo=']")
        if not a:
            continue
        m = re.search(r"articleNo=(\d+)", a["href"])
        wrapper = a.select_one(".title-wrapper")
        for junk in wrapper.select(".mobile-info"):
            junk.decompose()
        raw_title = re.sub(r"\s+", " ", wrapper.get_text(" ", strip=True))
        cm = re.match(r"\[([^\]]+)\]\s*(.*)", raw_title)
        category, title = (cm.group(1), cm.group(2)) if cm else ("", raw_title)
        dates = [td.get_text(strip=True) for td in tr.select("td.date")]
        rows.append({
            "article_no": m.group(1),
            "category": category,
            "title": title,
            "posted": dates[0] if len(dates) > 0 else "",
            "department": dates[1] if len(dates) > 1 else "",
            "note": dates[2] if len(dates) > 2 else "",
        })
    total = soup.select_one("p.total strong")
    return rows, int(total.get_text(strip=True)) if total else None


def parse_detail(page_html: str, detail_url: str):
    soup = BeautifulSoup(page_html, "html.parser")
    info = {}
    for dl in soup.select(".board-view-information dl"):
        dt, dd = dl.find("dt"), dl.find("dd")
        if dt and dd:
            info[dt.get_text(strip=True)] = dd.get_text(" ", strip=True)
    history = soup.select_one(".board-contents pre")
    sections = []
    for dl in soup.select("dl.attached-file-wrapper"):
        label = dl.find("dt").get_text(strip=True) if dl.find("dt") else ""
        for a in dl.select("a[href*='mode=download']"):
            text = a.get_text(" ", strip=True)
            # 실제 파일명은 <!-- --> 주석에 들어 있는 경우가 많다
            fn_comment = re.search(r"<!--(.*?)-->", str(a), re.S)
            filename = html.unescape(fn_comment.group(1).strip()) if fn_comment else text
            sections.append({
                "section": label,
                "label": text,
                "filename": filename,
                "url": urljoin(detail_url, html.unescape(a["href"])),
            })
    return {
        "info": info,
        "history": history.get_text("\n", strip=True) if history else "",
        "attachments": sections,
    }


def version_date(label: str) -> str:
    """'[전문 : 2026-09-15]' / '[전문 : 20260526]' -> '2026-09-15'. 날짜가 없으면 ''."""
    m = re.search(r"\[[^\]]*?:\s*([0-9.\-\s]*)\]", label)
    digits = re.sub(r"\D", "", m.group(1)) if m else ""
    if len(digits) == 8:
        return f"{digits[:4]}-{digits[4:6]}-{digits[6:]}"
    return ""


def pick_latest(attachments):
    """전문 구역에서 현행본 1개를 고른다. 공포일 최신 > '내용'만 담긴 파일 제외 > 목록상 앞쪽 순."""
    full = [a for a in attachments if a["section"] == "전문"]
    if not full:
        return None

    def key(ia):
        i, a = ia
        partial = ("내용" in a["filename"] and "전문" not in a["filename"])
        return (version_date(a["label"]), not partial, -i)
    return max(enumerate(full), key=key)[1]


def base_title(title: str) -> str:
    """'국립금오공과대학교 학칙(109차 개정~ )' -> '학칙'. 버전 표기 괄호, 학교명, 공백, 가운뎃점 제거."""
    t = re.sub(r"\([^)]*(?:차|년|~|～|\d{4})[^)]*\)", "", title)
    t = re.sub(r"^(?:국립)?금오공과대학교\s*", "", t.strip())
    return re.sub(r"[\s·ㆍ]", "", t)


def find_superseded_articles(rows):
    """같은 규정이 버전별로 다른 게시글에 올라온 경우 작성일이 가장 늦은 게시글만 현행으로 본다.
    반환: {옛 게시글 번호: 현행 게시글 제목}"""
    groups = {}
    for r in rows:
        if r["category"] != ABOLISHED:
            groups.setdefault(base_title(r["title"]), []).append(r)
    out = {}
    for g in groups.values():
        if len(g) < 2:
            continue
        g = sorted(g, key=lambda r: re.sub(r"\D", "", r["posted"]), reverse=True)
        for old in g[1:]:
            out[old["article_no"]] = g[0]["title"]
    return out


def cmd_crawl(args):
    out = Path(args.out).resolve()
    files_dir = out / "raw" / "files"
    files_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "raw" / "manifest.jsonl"
    prev = {r["article_no"]: r for r in load_jsonl(manifest_path)}
    cli = Client(args.delay)

    # 1) 목록 전체
    listing, total, offset = [], None, 0
    while True:
        url = f"{BASE}?mode=list&articleLimit={args.page_size}&article.offset={offset}"
        rows, t = parse_list(cli.get(url).text)
        total = total or t
        if not rows:
            break
        listing.extend(rows)
        print(f"목록 offset={offset}: {len(rows)}건 (누적 {len(listing)}/{total})", flush=True)
        offset += args.page_size
        if total and len(listing) >= total:
            break
    seen, uniq = set(), []
    for r in listing:
        if r["article_no"] not in seen:
            seen.add(r["article_no"]); uniq.append(r)
    if total and len(uniq) != total:
        print(f"경고: 목록 총 {total}건 중 {len(uniq)}건만 수집됨", flush=True)
    superseded = find_superseded_articles(uniq)
    for r in uniq:
        if r["article_no"] in superseded:
            print(f"옛 버전 게시글 제외: {r['title']} -> {superseded[r['article_no']]}", flush=True)

    # 2) 상세 + 첨부
    def complete(p, row):
        """이전 실행에서 끝까지 받은 규정이고 목록상 작성일이 같으면 재요청하지 않는다."""
        if not p or p.get("pending") or p.get("skipped") or p.get("posted") != row["posted"]:
            return False
        return all(resolve_path(out / a["path"]).exists() for a in p["attachments"] if a.get("downloaded"))

    started, manifest, incomplete = time.time(), [], False
    for i, row in enumerate(uniq, 1):
        if row["category"] == ABOLISHED and not args.include_abolished:
            manifest.append({**row, "skipped": "abolished", "attachments": []})
            continue
        if row["article_no"] in superseded and not args.all_versions:
            manifest.append({**row, "skipped": "superseded_article",
                             "superseded_by": superseded[row["article_no"]], "attachments": []})
            continue
        p = prev.get(row["article_no"])
        if complete(p, row):
            manifest.append(p)
            continue
        if args.time_budget and time.time() - started > args.time_budget:
            manifest.append({**row, "pending": True, "attachments": []})
            incomplete = True
            continue
        detail_url = f"{BASE}?mode=view&articleNo={row['article_no']}"
        d = parse_detail(cli.get(detail_url).text, detail_url)
        rec = {**row, "detail_url": detail_url, "promulgated": d["info"].get("공포일", ""),
               "history": d["history"], "attachments": []}
        old = {a["url"]: a for a in prev.get(row["article_no"], {}).get("attachments", [])}
        latest = pick_latest(d["attachments"])
        for j, att in enumerate(d["attachments"]):
            att["version_date"] = version_date(att["label"])
            if att["section"] != "전문":
                want, reason = args.all_sections, "comparison_table"
            else:
                want, reason = (args.all_versions or att is latest), "superseded"
            if not want:
                rec["attachments"].append({**att, "downloaded": False, "reason": reason})
                continue
            ext = Path(att["filename"]).suffix.lower() or ".bin"
            # 긴 한글 파일명은 macOS(NFD)에서 255바이트를 넘어 잘리므로 번호만 쓴다. 제목은 manifest 에 있다.
            path = files_dir / f"{row['article_no']}_{j}{ext}"
            o = old.get(att["url"])
            if o and o.get("sha256") and resolve_path(path).exists() and resolve_path(path).stat().st_size == o.get("bytes"):
                rec["attachments"].append(o)
                continue
            content = cli.get(att["url"]).content
            path.write_bytes(content)
            rec["attachments"].append({**att, "downloaded": True, "path": str(path.relative_to(out)),
                                       "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()})
        manifest.append(rec)
        if i % 10 == 0 or i == len(uniq):
            dump_jsonl(manifest_path, manifest)
            print(f"상세 {i}/{len(uniq)} 진행", flush=True)
    dump_jsonl(manifest_path, manifest)
    if incomplete:
        n = sum(1 for m in manifest if m.get("pending"))
        print(f"\n시간 제한 도달: {n}건 남음. 같은 명령을 다시 실행하면 이어서 받습니다.")
        return False
    active = [m for m in manifest if not m.get("skipped")]
    n_files = sum(1 for m in active for a in m["attachments"] if a.get("downloaded"))
    no_file = [m["title"] for m in active if not any(a.get("downloaded") for a in m["attachments"])]
    print(f"\n수집 완료: 목록 {len(uniq)}건, 현행 {len(active)}건, 폐지 제외 {len(manifest)-len(active)}건, 전문 파일 {n_files}개")
    if no_file:
        print(f"전문 첨부 없음 {len(no_file)}건: " + ", ".join(no_file[:10]) + (" ..." if len(no_file) > 10 else ""))
    return True


# ----------------------------------------------------------------- 텍스트 추출
def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _render_rows(rows):
    """{(row, col): text} -> ['셀 | 셀 | 셀', ...] (병합 셀은 시작 위치에 한 번만)."""
    out = []
    for r in sorted({rc[0] for rc in rows}):
        cells = [rows[(r, c)].strip() for c in sorted(c for (rr, c) in rows if rr == r)]
        if any(cells):
            out.append(" | ".join(cells))
    return out


def extract_hwpx(path: Path) -> str:
    """HWPX: 문단 단위 텍스트 + 표는 행 단위('셀 | 셀')로 복원한다.
    표 안 문단이 바깥 문단에 중복 포함되지 않도록 재귀적으로 처리한다."""

    def p_text(p):
        # p 안의 t 중 다른 표(tbl) 안에 있지 않은 것만
        buf = []
        def walk(el):
            for ch in el:
                tag = _local(ch.tag)
                if tag == "tbl":
                    continue
                if tag == "t":
                    buf.append("".join(ch.itertext()))
                else:
                    walk(ch)
        walk(p)
        return "".join(buf).strip()

    def tables_of(p):
        found = []
        def walk(el):
            for ch in el:
                if _local(ch.tag) == "tbl":
                    found.append(ch)
                else:
                    walk(ch)
        walk(p)
        return found

    def render_tbl(tbl):
        rows = {}
        for tr_i, tr in enumerate(x for x in tbl if _local(x.tag) == "tr"):
            for tc_i, tc in enumerate(x for x in tr if _local(x.tag) == "tc"):
                addr = next((x for x in tc if _local(x.tag) == "cellAddr"), None)
                r = int(addr.get("rowAddr", tr_i)) if addr is not None else tr_i
                c = int(addr.get("colAddr", tc_i)) if addr is not None else tc_i
                parts = []
                for p in tc.iter():
                    if _local(p.tag) == "p":
                        # 셀 안 중첩표는 평탄화
                        parts.append(p_text(p))
                rows[(r, c)] = " ".join(x for x in parts if x)
        return _render_rows(rows)

    out = []
    with zipfile.ZipFile(path) as z:
        names = sorted((n for n in z.namelist() if re.match(r"Contents/section\d+\.xml$", n, re.I)),
                       key=lambda n: int(re.search(r"(\d+)", n.rsplit("/", 1)[-1]).group(1)))
        for name in names:
            root = ET.fromstring(z.read(name))
            for p in (x for x in root if _local(x.tag) == "p"):
                line = p_text(p)
                if line:
                    out.append(line)
                for tbl in tables_of(p):
                    out.extend(render_tbl(tbl))
    return "\n".join(out)


def extract_hwp_records(path: Path) -> str:
    """HWP 5.0 바이너리를 레코드 단위로 직접 읽는다. hwp5txt 는 표를 통째로 버리므로 이것을 기본으로 쓴다.
    - PARA_TEXT(67): 문단 텍스트
    - TABLE(77)    : 표 시작 (레벨 L)
    - LIST_HEADER(72, 레벨 L): 표 셀. 본문 앞 8바이트 뒤에 열·행 좌표(UINT16 2개)
    - 레벨이 L 미만인 레코드가 나오면 표 종료 -> '셀 | 셀' 행으로 출력"""
    import olefile, struct, zlib
    ole = olefile.OleFileIO(str(path))
    compressed = bool(ole.openstream("FileHeader").read()[36] & 1)
    secs = sorted((e for e in ole.listdir() if e[0] == "BodyText"), key=lambda e: int(e[1][7:]))

    def para_text(raw: bytes) -> str:
        out, j = [], 0
        while j + 2 <= len(raw):
            c = struct.unpack_from("<H", raw, j)[0]
            if c < 32:
                if c in (10, 13):
                    out.append("\n"); j += 2
                elif c in (0, 24, 25, 26, 27, 28, 29, 30, 31):
                    j += 2
                else:  # 확장/인라인 제어문자는 8 wchar(16 byte)
                    if c == 9:
                        out.append(" ")
                    j += 16
            else:
                out.append(chr(c)); j += 2
        # 서로게이트 쌍(이모지·확장한자)을 합치고 짝 없는 것은 대체문자로
        return "".join(out).encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace").strip()

    lines, stack = [], []   # stack: [{'level', 'cells':{(r,c):[...]}, 'cur'}]

    def emit(text):
        if not text:
            return
        if stack and stack[-1]["cur"] is not None:
            stack[-1]["cells"].setdefault(stack[-1]["cur"], []).append(text)
        else:
            lines.append(text)

    def close_table():
        t = stack.pop()
        rendered = _render_rows({k: " ".join(v) for k, v in t["cells"].items()})
        if stack and stack[-1]["cur"] is not None:   # 중첩표는 바깥 셀 텍스트로 평탄화
            stack[-1]["cells"].setdefault(stack[-1]["cur"], []).append(" / ".join(rendered))
        else:
            lines.extend(rendered)

    for e in secs:
        data = ole.openstream(e).read()
        if compressed:
            data = zlib.decompress(data, -15)
        i = 0
        while i + 4 <= len(data):
            h = struct.unpack_from("<I", data, i)[0]; i += 4
            tag, lvl, size = h & 0x3FF, (h >> 10) & 0x3FF, (h >> 20) & 0xFFF
            if size == 0xFFF:
                size = struct.unpack_from("<I", data, i)[0]; i += 4
            body = data[i:i + size]; i += size
            while stack and lvl < stack[-1]["level"]:
                close_table()
            if tag == 77:
                stack.append({"level": lvl, "cells": {}, "cur": None})
            elif tag == 72 and stack and lvl == stack[-1]["level"] and len(body) >= 12:
                col, row = struct.unpack_from("<HH", body, 8)
                stack[-1]["cur"] = (row, col)
            elif tag == 67:
                emit(para_text(body))
        while stack:
            close_table()
    return "\n".join(lines)


def extract_hwp(path: Path) -> str:
    try:
        text = extract_hwp_records(path)
        if len(text.strip()) >= 50:
            return text
    except Exception:  # noqa: BLE001
        pass
    import shutil, tempfile
    # 대체: hwp5txt (표는 빠짐). 파일명 특수문자 문제를 피하려 ASCII 임시 사본으로 실행
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "doc.hwp"
        shutil.copyfile(path, tmp)
        cp = subprocess.run([sys.executable, "-c", "from hwp5.hwp5txt import main; main()", str(tmp)],
                            capture_output=True, timeout=300)
    if cp.returncode != 0:
        raise RuntimeError(cp.stderr.decode("utf-8", "replace")[-300:])
    return cp.stdout.decode("utf-8", "replace")


def extract_pdf(path: Path) -> str:
    from pypdf import PdfReader
    return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)


def clean_text(t: str) -> str:
    t = t.replace("﻿", "").replace(" ", " ").replace("\r", "")
    t = re.sub(r"<[^>\n]{0,40}>", " ", t) if t.count("<") > 50 else t  # hwp5txt 표 태그 잔여물
    t = re.sub(r"[ \t]+", " ", t)
    lines = [x.strip() for x in t.split("\n")]
    return "\n".join(x for x in lines if x)


def resolve_path(p: Path) -> Path:
    """macOS 는 한글 파일명을 NFD 로 저장하기도 하므로 NFC 비교로 실제 파일을 찾는다."""
    if p.exists():
        return p
    import unicodedata
    want = unicodedata.normalize("NFC", p.name)
    for q in p.parent.iterdir():
        if unicodedata.normalize("NFC", q.name) == want:
            return q
    return p


ARTICLE_RE = re.compile(r"^제\s*\d+\s*조(?:의\s*\d+)?\s*\(")


def cmd_extract(args):
    out = Path(args.out).resolve()
    docs_dir = out / "processed" / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    docs, failures = [], []
    cache = {} if getattr(args, "force", False) else \
        {(d["file"], d.get("sha256")): d for d in load_jsonl(out / "processed" / "documents.jsonl")}
    started, incomplete = time.time(), False
    for rec in load_jsonl(out / "raw" / "manifest.jsonl"):
        if rec.get("skipped") or rec.get("pending"):
            continue
        for k, att in enumerate(a for a in rec["attachments"] if a.get("downloaded")):
            path = resolve_path(out / att["path"])
            ext = path.suffix.lower()
            hit = cache.get((att["path"], att.get("sha256")))
            if hit and (docs_dir / f"{hit['doc_id']}.txt").exists():
                docs.append(hit)
                continue
            if args.time_budget and time.time() - started > args.time_budget:
                incomplete = True
                continue
            try:
                if ext == ".hwpx":
                    text = extract_hwpx(path)
                elif ext == ".hwp":
                    text = extract_hwp(path)
                elif ext == ".pdf":
                    text = extract_pdf(path)
                else:
                    raise ValueError(f"지원하지 않는 형식 {ext}")
                text = clean_text(text)
                if len(text) < 50:
                    raise ValueError(f"추출 텍스트가 너무 짧음({len(text)}자)")
            except Exception as e:  # noqa: BLE001
                failures.append({"article_no": rec["article_no"], "title": rec["title"], "path": att["path"],
                                 "error": str(e)[:300]})
                print(f"실패: {rec['title']} ({ext}) {str(e)[:120]}", flush=True)
                continue
            doc_id = rec["article_no"] if k == 0 else f"{rec['article_no']}-{k}"
            (docs_dir / f"{doc_id}.txt").write_text(text, encoding="utf-8")
            docs.append({
                "doc_id": doc_id, "article_no": rec["article_no"], "category": rec["category"],
                "title": rec["title"], "department": rec.get("department", ""),
                "promulgated": rec.get("promulgated", ""), "note": rec.get("note", ""),
                "source_url": rec["detail_url"], "file": att["path"], "sha256": att.get("sha256"),
                "version_date": att.get("version_date", ""), "format": ext.lstrip("."),
                "chars": len(text), "articles": sum(1 for ln in text.split("\n") if ARTICLE_RE.match(ln)),
            })
    dump_jsonl(out / "processed" / "documents.jsonl", docs)
    dump_jsonl(out / "processed" / "failures.jsonl", failures)
    if incomplete:
        print(f"\n시간 제한 도달: 지금까지 {len(docs)}건 추출. 다시 실행하면 이어서 추출합니다.")
        return False
    print(f"\n추출 완료: 문서 {len(docs)}건, 실패 {len(failures)}건, 총 {sum(d['chars'] for d in docs):,}자")
    return True


# ----------------------------------------------------------------- 교육과정/학사안내 웹페이지
# 규정집에는 학과별 교육과정 편성·이수 기준이 없으므로, 학칙+교육과정 복합 질의용으로
# 학교 홈페이지의 교육과정안내/학사안내 페이지를 별도 문서로 수집한다.
WEB_PAGES = {
    "교육과정": {
        "sub02_03_04_01": "교육과정 구성", "sub02_03_04_02": "교육과정 이수기준",
        "sub02_03_04_03": "교육과정 편성원칙", "sub02_03_04_04": "교과목의 구분",
    },
    "학사안내": {
        "sub02_03_03_02": "학적", "sub02_03_03_03": "수강지도 상담", "sub02_03_03_04": "수강신청",
        "sub02_03_03_05": "수업 및 성적", "sub02_03_03_06": "졸업", "sub02_03_03_07": "증명서",
        "sub02_03_03_08": "등록",
    },
}


# 이수기준 페이지는 본문 없이 공지사항 PDF 로 연결된다. 학과별 학점표(이수기준표)가 여기에만 있다.
CURRICULUM_NOTICES = {
    "556552": "교육과정 편성원칙(공지 PDF)",
    "556553": "교육과정 이수원칙(공지 PDF)",
    "556557": "교육과정 이수기준표(공지 PDF)",
}
NOTICE_BASE = "https://www.kumoh.ac.kr/ko/sub06_01_01_01.do"


def collapse_spaced_hangul(text: str) -> str:
    """PDF 표에서 '건 축 공 학 전 공' 처럼 한 글자씩 띄어진 문자열을 '건축공학전공'으로 합친다."""
    return re.sub(r"(?<![가-힣])((?:[가-힣] ){2,}[가-힣])(?![가-힣])", lambda m: m.group(1).replace(" ", ""), text)


def html_to_text(node) -> str:
    """본문 영역을 텍스트로. 표는 '셀 | 셀' 행으로 펼치고, 제목·문단 경계는 줄바꿈으로 남긴다."""
    for x in node.select("script, style, .hide, caption"):
        x.decompose()
    for tbl in node.find_all("table"):
        rows = []
        for tr in tbl.find_all("tr"):
            cells = [re.sub(r"\s+", " ", c.get_text(" ", strip=True)) for c in tr.find_all(["th", "td"])]
            if any(cells):
                rows.append(" | ".join(cells))
        tbl.replace_with(BeautifulSoup("<p>" + "\n".join(html.escape(r) for r in rows).replace("\n", "<br/>") + "</p>",
                                       "html.parser"))
    for br in node.find_all("br"):
        br.replace_with("\n")
    for tag in node.find_all(["p", "div", "li", "h1", "h2", "h3", "h4", "h5", "dt", "dd"]):
        tag.insert_before("\n"); tag.insert_after("\n")
    return clean_text(node.get_text(""))


def cmd_curriculum(args):
    out = Path(args.out).resolve()
    docs_dir = out / "processed" / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    cli = Client(args.delay)
    rows = []
    for category, pages in WEB_PAGES.items():
        for code, name in pages.items():
            url = f"https://www.kumoh.ac.kr/ko/{code}.do"
            soup = BeautifulSoup(cli.get(url).text, "html.parser")
            body = soup.select_one("#jwxe_main_content") or soup.select_one("div.contents") or soup.find("article")
            for junk in body.select(".tab-menu, .tab-area, .location, .sub-tab, ul.tab, .snb, footer, .footer"):
                junk.decompose()
            text = html_to_text(body)
            # 페이지 상단의 탭 메뉴 반복 줄 제거
            tabs = set(pages.values()) | {category + "안내", "교육과정안내", "학사안내", "공지사항 바로가기", "전화번호"}
            text = "\n".join(ln for ln in text.split("\n") if ln not in tabs)
            if len(text) < 50:
                print(f"경고: {name} 본문이 짧음({len(text)}자) - 이미지/공지 링크만 있는 페이지일 수 있음")
                continue
            doc_id = f"web-{code}"
            (docs_dir / f"{doc_id}.txt").write_text(text, encoding="utf-8")
            rows.append({"doc_id": doc_id, "article_no": code, "category": category,
                         "title": f"[{category}] {name}", "department": "교무처 학사관리팀",
                         "promulgated": "", "note": "홈페이지", "source_url": url, "file": "",
                         "sha256": hashlib.sha256(text.encode()).hexdigest(), "version_date": time.strftime("%Y-%m-%d"),
                         "format": "html", "chars": len(text),
                         "articles": sum(1 for ln in text.split("\n") if ARTICLE_RE.match(ln))})
            print(f"{category}/{name}: {len(text):,}자")

    files_dir = out / "raw" / "files"
    files_dir.mkdir(parents=True, exist_ok=True)
    for no, name in CURRICULUM_NOTICES.items():
        detail_url = f"{NOTICE_BASE}?mode=view&articleNo={no}"
        soup = BeautifulSoup(cli.get(detail_url).text, "html.parser")
        links = soup.select(".board-view a[href*='mode=download']")
        if not links:
            print(f"경고: {name} 첨부 없음"); continue
        content = cli.get(urljoin(NOTICE_BASE, html.unescape(links[0]["href"]))).content
        path = files_dir / f"notice_{no}.pdf"
        path.write_bytes(content)
        text = clean_text(collapse_spaced_hangul(extract_pdf(path)))
        text = "\n".join(ln for ln in text.split("\n") if not re.fullmatch(r"-\s*\d+\s*-", ln))
        if no == "556557":
            # 이수기준표는 사선 칸·병합 셀 때문에 줄 단위 추출로는 열 의미가 사라진다 -> 표 위치 기반 복원
            try:
                sys.path.insert(0, str(Path(__file__).resolve().parent))
                import tempfile
                from table_fix import main as table_main
                with tempfile.TemporaryDirectory() as td:
                    table_main(str(path), f"{td}/t.txt")
                    rows_txt = open(f"{td}/t.txt", encoding="utf-8").read()
                text = ("국립금오공과대학교 학부 교육과정 이수 기준표 (교무처 학사관리팀 공지 PDF를 표 단위로 복원)\n"
                        "각 행: [적용 입학년도] 학부 전공: 열 이름 학점. 교양/계 는 교양 합계, 전공/계 는 전공 합계, 졸업학점 은 졸업에 필요한 총 학점.\n"
                        "공학인증/비인증 은 공학교육인증과정 이수 여부에 따른 값. 이수요건(기본+총전공, 기본+심화, 기본+MD, 기본+융합 등)별로 행이 나뉜다.\n"
                        + rows_txt)
            except ImportError:
                print("pdfplumber 가 없어 이수기준표를 줄 단위로 추출합니다(pip install pdfplumber 권장)")
        doc_id = f"notice-{no}"
        (docs_dir / f"{doc_id}.txt").write_text(text, encoding="utf-8")
        rows.append({"doc_id": doc_id, "article_no": no, "category": "교육과정", "title": f"[교육과정] {name}",
                     "department": "교무처 학사관리팀", "promulgated": "", "note": "공지사항 첨부",
                     "source_url": detail_url, "file": str(path.relative_to(out)),
                     "sha256": hashlib.sha256(content).hexdigest(), "version_date": time.strftime("%Y-%m-%d"),
                     "format": "pdf", "chars": len(text), "articles": 0})
        print(f"교육과정/{name}: {len(text):,}자")
    dump_jsonl(out / "processed" / "web_documents.jsonl", rows)
    print(f"웹 문서 {len(rows)}건 저장 -> processed/web_documents.jsonl")


def cmd_stats(args):
    out = Path(args.out).resolve()
    man = load_jsonl(out / "raw" / "manifest.jsonl")
    docs = load_jsonl(out / "processed" / "documents.jsonl")
    fails = load_jsonl(out / "processed" / "failures.jsonl")
    from collections import Counter
    print(f"목록 {len(man)}건 / 폐지 제외 {sum(1 for m in man if m.get('skipped'))}건")
    print("분류별 문서:", dict(Counter(d["category"] for d in docs)))
    print("형식별:", dict(Counter(d["format"] for d in docs)))
    print(f"문서 {len(docs)}건, 총 {sum(d['chars'] for d in docs):,}자, 조문 {sum(d['articles'] for d in docs):,}개")
    noart = [d["title"] for d in docs if d["articles"] == 0]
    print(f"조문 패턴 0개 문서 {len(noart)}건:", noart[:8])
    print(f"추출 실패 {len(fails)}건:", [f["title"] for f in fails][:8])
    big = sorted(docs, key=lambda d: -d["chars"])[:5]
    print("가장 긴 문서:", [(d["title"], d["chars"]) for d in big])


def main():
    p = argparse.ArgumentParser(description="금오공과대학교 규정집 크롤러")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data"))
    sp = p.add_subparsers(dest="cmd", required=True)
    for name in ("crawl", "all"):
        x = sp.add_parser(name)
        x.add_argument("--page-size", type=int, default=100)
        x.add_argument("--delay", type=float, default=0.5, help="요청 간 대기(초)")
        x.add_argument("--include-abolished", action="store_true")
        x.add_argument("--all-sections", action="store_true", help="신구조문 대비표까지 다운로드")
        x.add_argument("--all-versions", action="store_true", help="옛 개정 전문까지 모두 다운로드(RAG에는 비권장)")
        x.add_argument("--time-budget", type=float, default=0, help="이 시간(초)이 지나면 저장 후 중단, 재실행 시 이어받기")
    x = sp.add_parser("extract")
    x.add_argument("--time-budget", type=float, default=0, help="이 시간(초)이 지나면 저장 후 중단")
    x.add_argument("--force", action="store_true", help="이미 추출한 문서도 다시 추출")
    sp.add_parser("stats")
    x = sp.add_parser("curriculum", help="교육과정안내/학사안내 웹페이지 수집")
    x.add_argument("--delay", type=float, default=0.5)
    a = p.parse_args()
    if a.cmd == "curriculum":
        cmd_curriculum(a)
        return
    if a.cmd in ("crawl", "all"):
        if not cmd_crawl(a):
            sys.exit(3)
    if a.cmd in ("extract", "all"):
        if not cmd_extract(a):
            sys.exit(3)
    if a.cmd in ("all", "stats"):
        cmd_stats(a)


if __name__ == "__main__":
    main()
