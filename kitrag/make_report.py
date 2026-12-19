"""실행 결과 파일만 읽어 보고서를 만든다. 결과가 없는 절은 '미실행'으로 표시한다(수치를 지어내지 않음).

입력
  data/eval/evalset.jsonl, subsets.json, trainset.jsonl
  results/retrieval_summary.jsonl                 (eval_retrieval)
  results/generation/llm_compare_summary.jsonl    (rag_generate run --tag llm_compare)
  results/generation/finetune_summary.jsonl       (rag_generate run --tag finetune --answers ...)
  results/train_log.csv                           (Colab 노트북 출력, 선택)
  results/screenshots/*.png|jpg + captions.json   (Gradio 화면 캡처, 파일명 순서대로)
출력
  results/report.docx  (기본, Word 에서 직접 수정)
  results/report.html, results/report.pdf  (--format pdf 또는 all)
사용: python -m kitrag.make_report --author 이름 --student-id 학번 [--format docx|pdf|all]
"""
from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
from collections import Counter

from .common import EVAL, PROCESSED, RESULTS, load_jsonl

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
TITLE = "국립금오공과대학교 규정집 기반 RAG 구현 및 성능 평가"


def short_model(m: str) -> str:
    """'nvidia/nemotron-3-super-120b-a12b:free' -> 'nemotron-3-super-120b-a12b'"""
    m = m.split("/", 1)[-1] if m.startswith(("nvidia/", "google/", "liquid/", "dots-studio/", "openai/", "qwen/")) else m
    return m.replace(":free", "")


def fmt(x, d=3):
    try:
        return "-" if x is None or x != x else f"{x:.{d}f}"
    except TypeError:
        return str(x)


# ----------------------------------------------------------------- 블록 (형식 독립)
def H(text, level=2):
    return {"k": "h", "text": text, "level": level}


def P(text, todo=False):
    return {"k": "p", "text": text, "todo": todo}


def BULLETS(items):
    return {"k": "ul", "items": items}


def TABLE(headers, rows, num_cols=(), widths=None):
    return {"k": "table", "headers": headers, "rows": [[str(c) for c in r] for r in rows], "num": set(num_cols), "widths": widths}


def IMG(png: bytes, width=1.0, caption="", mime="png"):
    return {"k": "img", "data": png, "width": width, "caption": caption, "mime": mime}


# ----------------------------------------------------------------- 그래프
def fig_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, bbox_inches="tight")
    return buf.getvalue()


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names = [f.name for f in font_manager.fontManager.ttflist]
    for want in ("AppleSDGothicNeo", "Apple SD Gothic Neo", "Noto Sans CJK KR", "NanumGothic", "Malgun Gothic", "Noto Sans CJK"):
        hit = [n for n in names if want.replace(" ", "").lower() in n.replace(" ", "").lower()]
        if hit:
            plt.rcParams["font.family"] = hit[0]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.spines.top"] = plt.rcParams["axes.spines.right"] = False
    return plt


METHOD_ORDER = ["bm25", "ko-sroberta", "me5-base", "bge-m3", "KURE-v1", "hybrid:KURE-v1"]


def retrieval_chart(rows, plt):
    strategies = ["fixed-256", "fixed-512", "fixed-1024", "article"]
    methods = sorted({r["method"] for r in rows}, key=lambda m: METHOD_ORDER.index(m) if m in METHOD_ORDER else 99)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    w = 0.8 / max(1, len(methods))
    for j, m in enumerate(methods):
        xs, ys = [], []
        for i, st in enumerate(strategies):
            r = next((x for x in rows if x["method"] == m and x["strategy"] == st), None)
            if r:
                xs.append(i + (j - (len(methods) - 1) / 2) * w); ys.append(r["all"]["ndcg"])
        ax.bar(xs, ys, width=w * 0.9, color=COLORS[j % len(COLORS)], label=m)
    ax.set_xticks(range(len(strategies)), ["256자", "512자", "1024자", "조문 단위"])
    ax.set_ylabel("nDCG@5"); ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#e5e5e5"); ax.set_axisbelow(True)
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    return fig_bytes(fig)


# ----------------------------------------------------------------- 내용
def build(plt):
    B = []
    ev = load_jsonl(EVAL / "evalset.jsonl")
    docs = load_jsonl(PROCESSED / "documents.jsonl") + load_jsonl(PROCESSED / "web_documents.jsonl")
    sub = json.loads((EVAL / "subsets.json").read_text()) if (EVAL / "subsets.json").exists() else {}

    B.append(H("1. 데이터 수집과 전처리"))
    cats = Counter(d["category"] for d in docs)
    B.append(P(f"금오공대 규정집 게시판 224건 중 폐지규정과 옛 버전 게시글을 제외한 현행 규정 "
               f"{sum(1 for d in docs if d['format'] in ('hwp', 'hwpx'))}건과, 교육과정·학사안내 문서 "
               f"{sum(1 for d in docs if d['format'] in ('html', 'pdf'))}건을 사용했다. 총 {sum(d['chars'] for d in docs):,}자."))
    B.append(TABLE(["분류", "문서 수"], sorted(cats.items(), key=lambda x: -x[1]), num_cols=(1,), widths=[3, 1]))

    B.append(H("2. 자동 평가셋"))
    if ev:
        c = Counter((r["type"], r.get("subtype", ""), r.get("status", "")) for r in ev)
        B.append(TABLE(["유형", "세부", "생성·검증", "문항 수"], [[t, st or "-", s, n] for (t, st, s), n in sorted(c.items())],
                       num_cols=(3,), widths=[2, 2, 2, 1]))
        rej = load_jsonl(EVAL / "evalset_rejected.jsonl")
        B.append(P(f"총 {len(ev)}문항. LLM 생성 문항은 독립 검수 모델로 정답-근거 일치를 확인했고 {len(rej)}문항을 제외했다. "
                   "정답 근거는 원문 위치(문서, 시작, 끝)로 저장해 chunk 크기와 무관하게 채점한다."))
        ex = [r for r in ev if r["type"] == "simple"][:1] + [r for r in ev if r["type"] == "multi_doc"][:2]
        B.append(TABLE(["유형", "질문", "정답"], [[r["type"], r["question"], r["answer"]] for r in ex], widths=[1.2, 3, 4]))
    else:
        B.append(P("미실행", todo=True))

    B.append(H("3. 임베딩 모델 비교와 chunk 크기 실험"))
    rs = load_jsonl(RESULTS / "retrieval_summary.jsonl")
    if rs:
        B.append(IMG(retrieval_chart(rs, plt), 1.0, "그림 1. 검색 방식 × chunk 전략별 nDCG@5 (99문항)"))
        rows = [[r["method"], r["strategy"], fmt(r["all"]["ndcg"]), fmt(r["all"]["recall"]), fmt(r["all"]["mrr"]),
                 fmt(r.get("simple", {}).get("recall")), fmt(r.get("multi_doc", {}).get("both")), f"{r['all']['ctx_chars']:.0f}"]
                for r in sorted(rs, key=lambda r: -r["all"]["ndcg"])]
        B.append(TABLE(["검색 방식", "chunk", "nDCG@5", "Recall@5", "MRR@5", "단순 Recall@5", "멀티홉 Both@5", "top-5 글자 수"],
                       rows, num_cols=(2, 3, 4, 5, 6, 7), widths=[2.2, 1.4, 1, 1, 1, 1.1, 1.1, 1.1]))
    else:
        B.append(P("미실행", todo=True))

    B.append(H("4. OpenRouter 무료 오픈 LLM 비교"))
    lc = load_jsonl(RESULTS / "generation" / "llm_compare_summary.jsonl")
    if lc:
        n = len(sub.get("llm_compare_30", []))
        B.append(P(f"같은 검색 근거(하이브리드 KURE+BM25, 조문 단위, top-5)를 주고 {n}문항(단순 15, 멀티홉 15)에 답하게 했다. "
                   "채점: 비교 대상과 계열이 다른 Groq gpt-oss-20b 가 기준 정답과 비교(0~4점)."))
        gf = load_jsonl(RESULTS / "generation" / "llm_compare_gemma_failed.jsonl")
        if gf:
            B.append(P(f"처음 계획한 google/gemma-4-31b-it:free, gemma-4-26b-a4b-it:free 는 상위 제공자(Google AI Studio) 공용 풀의 "
                       f"HTTP 429 로 {sum(r.get('status') != 'ok' for r in gf)}/{len(gf)}건이 실패해, 응답 가능한 무료 오픈 모델로 교체했다."))
        rows = [[short_model(r["model"]), r["judged"], fmt(r["correctness"], 2), fmt(r["completeness"], 2), fmt(r["accuracy@3"], 2),
                 fmt(r["correct_simple"], 2), fmt(r["correct_multi"], 2), fmt(r["num_recall"], 2), fmt(r["citation_rate"], 2),
                 fmt(r["latency_s"], 1)] for r in lc]
        B.append(TABLE(["모델", "채점 수", "정확성", "완전성", "정답률(≥3)", "정확성(단순)", "정확성(멀티)", "숫자 재현율", "인용률", "지연(초)"],
                       rows, num_cols=tuple(range(1, 10)), widths=[3, 0.8, 0.9, 0.9, 1, 1, 1, 1, 0.9, 0.9]))
    else:
        B.append(P("미실행", todo=True))

    B.append(H("5. Small LLM 파인튜닝 (unsloth QLoRA)"))
    tr = load_jsonl(EVAL / "trainset.jsonl")
    if tr:
        B.append(P(f"학습 데이터 {len(tr)}건: " + ", ".join(f"{k} {v}건" for k, v in Counter(r['meta']['kind'] for r in tr).items())
                   + f" (그중 근거 없음 응답 {sum(r['meta']['negative'] for r in tr)}건). 평가셋 근거와 겹치는 원문은 제외."))
    ft = load_jsonl(RESULTS / "generation" / "finetune_summary.jsonl")
    if ft:
        rows = [[short_model(r["model"]), r["judged"], fmt(r["correctness"], 2), fmt(r["completeness"], 2), fmt(r["accuracy@3"], 2),
                 fmt(r["correct_simple"], 2), fmt(r["correct_multi"], 2), fmt(r["num_recall"], 2), fmt(r["citation_rate"], 2),
                 fmt(r["refusal_rate"], 2)] for r in ft]
        B.append(TABLE(["모델", "채점 수", "정확성", "완전성", "정답률(≥3)", "정확성(단순)", "정확성(멀티)", "숫자 재현율", "인용률", "모름 응답률"],
                       rows, num_cols=tuple(range(1, 10)), widths=[3, 0.8, 0.9, 0.9, 1, 1, 1, 1, 0.9, 1]))
    else:
        B.append(P("튜닝 전/후 결과 미실행", todo=True))
    if (RESULTS / "train_log.csv").exists():
        log = [r for r in csv.DictReader(open(RESULTS / "train_log.csv")) if r.get("loss")]
        if log:
            fig, ax = plt.subplots(figsize=(6, 2.4))
            ax.plot([float(r["step"]) for r in log], [float(r["loss"]) for r in log], color=COLORS[0], lw=2, marker="o")
            ax.set_xlabel("step"); ax.set_ylabel("train loss"); ax.grid(color="#e5e5e5")
            B.append(IMG(fig_bytes(fig), 0.7, "그림 2. QLoRA 학습 손실"))

    B.append(H("6. 실제 질의 응답 화면 (Gradio)"))
    sdir = RESULTS / "screenshots"
    shots = sorted([*sdir.glob("*.png"), *sdir.glob("*.jpg"), *sdir.glob("*.jpeg")]) if sdir.exists() else []
    caps = json.loads((sdir / "captions.json").read_text(encoding="utf-8")) if (sdir / "captions.json").exists() else {}
    if shots:
        B.append(P("웹 UI(Gradio): 검색 KURE-v1 + BM25 하이브리드(ChromaDB 색인, 조문 단위 chunk, top-5). "
                   "오른쪽 근거 패널의 [n]이 답변의 인용 번호이며, 인용된 근거는 '인용됨'으로 표시된다."))
        for i, p in enumerate(shots, 1):
            B.append(IMG(p.read_bytes(), 1.0, f"화면 {i}. {caps.get(p.name, p.stem)}",
                         mime="png" if p.suffix.lower() == ".png" else "jpeg"))
    else:
        B.append(P("[캡처 삽입 위치] results/screenshots/ 에 PNG 를 넣고 다시 생성하거나, Word 에서 직접 붙여 넣으세요.", todo=True))

    B.append(H("7. 한계와 해석 주의"))
    B.append(BULLETS([
        "평가셋과 채점은 LLM 자동 생성·판정이다. 사람 검수는 표본 확인에 그쳤다.",
        "무료 API 한도 때문에 LLM 비교는 30문항 부분집합으로 수행했다. 표본이 작아 작은 차이는 우연일 수 있다.",
        "chunk 가 클수록 Recall 은 오르지만 LLM 입력 길이도 늘어난다(표의 top-5 글자 수 참고).",
    ]))
    B.append(H("8. 고찰"))
    B.append(P("[작성] 결과 해석, 멀티홉 검색 한계와 개선 방향, 파인튜닝 효과 등을 직접 작성하세요.", todo=True))
    return B


# ----------------------------------------------------------------- Word
def to_docx(blocks, who, path):
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    import sys
    FONT = "Apple SD Gothic Neo" if sys.platform == "darwin" else "맑은 고딕"
    d = Document()
    sec = d.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)       # A4
    for side in ("left_margin", "right_margin"):
        setattr(sec, side, Cm(2.0))
    sec.top_margin = sec.bottom_margin = Cm(2.0)
    usable = sec.page_width - sec.left_margin - sec.right_margin

    def set_font(style_or_run, size=None, bold=None, color=None):
        f = style_or_run.font
        f.name = FONT
        rpr = style_or_run.element.get_or_add_rPr() if hasattr(style_or_run.element, "get_or_add_rPr") else style_or_run.element.rPr
        if rpr is not None:
            fonts = rpr.find(qn("w:rFonts"))
            if fonts is None:
                fonts = OxmlElement("w:rFonts"); rpr.append(fonts)
            for k in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
                fonts.set(qn(k), FONT)
        if size: f.size = Pt(size)
        if bold is not None: f.bold = bold
        if color: f.color.rgb = RGBColor.from_string(color)

    for sname, size in (("Normal", 10.5), ("Heading 1", 16), ("Heading 2", 13), ("Caption", 9), ("List Bullet", 10.5)):
        st = d.styles[sname]
        set_font(st, size=size, color="111111" if sname != "Caption" else "555555")
        if sname.startswith("Heading"):
            st.font.bold = True
            st.paragraph_format.space_before = Pt(14); st.paragraph_format.space_after = Pt(6)

    h = d.add_heading(TITLE, level=1)
    if who:
        p = d.add_paragraph(who); p.runs[0].font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    def shade(cell, hex_):
        tcpr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_)
        tcpr.append(shd)

    for b in blocks:
        k = b["k"]
        if k == "h":
            d.add_heading(b["text"], level=b["level"])
        elif k == "p":
            p = d.add_paragraph()
            r = p.add_run(b["text"])
            if b["todo"]:
                r.font.color.rgb = RGBColor(0xA3, 0x33, 0x33)
        elif k == "ul":
            for it in b["items"]:
                d.add_paragraph(it, style="List Bullet")
        elif k == "table":
            ncol = len(b["headers"])
            t = d.add_table(rows=1, cols=ncol)
            t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
            t.autofit = False
            ws = b["widths"] or [1] * ncol
            tot = sum(ws)
            widths = [int(usable * w / tot) for w in ws]
            for i, txt in enumerate(b["headers"]):
                c = t.rows[0].cells[i]; c.text = ""
                run = c.paragraphs[0].add_run(txt); run.bold = True; run.font.size = Pt(8.5)
                shade(c, "F3F3F1")
            for row in b["rows"]:
                cells = t.add_row().cells
                for i, txt in enumerate(row):
                    cells[i].text = ""
                    para = cells[i].paragraphs[0]
                    run = para.add_run(txt); run.font.size = Pt(8.5)
                    if i in b["num"]:
                        para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); t._tbl.tblPr.append(lay)
            for i, col in enumerate(t.columns):
                col.width = widths[i]
            for row in t.rows:
                for i, c in enumerate(row.cells):
                    c.width = widths[i]
            d.add_paragraph()
        elif k == "img":
            d.add_picture(io.BytesIO(b["data"]), width=int(usable * b["width"]))
            d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            if b["caption"]:
                cp = d.add_paragraph(b["caption"], style="Caption")
                cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    d.save(path)


# ----------------------------------------------------------------- HTML / PDF
def to_html(blocks, who):
    out = []
    for b in blocks:
        k = b["k"]
        if k == "h":
            out.append(f"<h{b['level']}>{html.escape(b['text'])}</h{b['level']}>")
        elif k == "p":
            out.append(f"<p class='{'todo' if b['todo'] else ''}'>{html.escape(b['text'])}</p>")
        elif k == "ul":
            out.append("<ul>" + "".join(f"<li>{html.escape(i)}</li>" for i in b["items"]) + "</ul>")
        elif k == "table":
            hd = "".join(f"<th>{html.escape(c)}</th>" for c in b["headers"])
            body = "".join("<tr>" + "".join(f"<td class='{'num' if i in b['num'] else ''}'>{html.escape(c)}</td>"
                                            for i, c in enumerate(r)) + "</tr>" for r in b["rows"])
            out.append(f"<table><thead><tr>{hd}</tr></thead><tbody>{body}</tbody></table>")
        elif k == "img":
            src = f"data:image/{b['mime']};base64," + base64.b64encode(b["data"]).decode()
            out.append(f"<figure><img src='{src}' style='width:{int(b['width'] * 100)}%'>"
                       f"<figcaption>{html.escape(b['caption'])}</figcaption></figure>")
    css = """
    @page { size: A4; margin: 16mm 14mm; }
    body { font-family: 'Apple SD Gothic Neo','Noto Sans CJK KR','Malgun Gothic',sans-serif; color:#111; font-size:10.5pt; line-height:1.55; background:#fff; }
    h1 { font-size:17pt; margin:0 0 4px; } h2 { font-size:13pt; margin:22px 0 8px; border-bottom:1px solid #ccc; padding-bottom:3px; }
    table { border-collapse:collapse; width:100%; margin:6px 0 10px; font-size:9pt; }
    th, td { border:1px solid #d0d0d0; padding:3px 5px; vertical-align:top; } th { background:#f3f3f1; }
    td.num { text-align:right; font-variant-numeric: tabular-nums; }
    .todo { color:#a33; } .meta { color:#555; margin-bottom:12px; } figure { margin:8px 0; text-align:center; } figcaption { font-size:9pt; color:#555; }
    """
    return (f"<!doctype html><html lang='ko'><head><meta charset='utf-8'><title>{TITLE}</title><style>{css}</style></head><body>"
            f"<h1>{TITLE}</h1><div class='meta'>{html.escape(who)}</div>{''.join(out)}</body></html>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--author", default="")
    ap.add_argument("--student-id", default="")
    ap.add_argument("--format", choices=["docx", "pdf", "all"], default="docx")
    a = ap.parse_args()
    plt = setup_mpl()
    blocks = build(plt)
    who = " · ".join(x for x in (a.author, a.student_id) if x)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if a.format in ("docx", "all"):
        try:
            to_docx(blocks, who, RESULTS / "report.docx")
            print("보고서(Word):", RESULTS / "report.docx")
        except ImportError:
            print("python-docx 가 없습니다: pip install python-docx")
    if a.format in ("pdf", "all"):
        (RESULTS / "report.html").write_text(to_html(blocks, who), encoding="utf-8")
        try:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as p:
                b = p.chromium.launch()
                pg = b.new_page()
                pg.goto((RESULTS / "report.html").resolve().as_uri())
                pg.pdf(path=str(RESULTS / "report.pdf"), format="A4", print_background=True)
                b.close()
            print("보고서(PDF):", RESULTS / "report.pdf")
        except Exception as e:  # noqa: BLE001
            print("PDF 변환 실패(", e, ") -> results/report.html 을 브라우저에서 열어 'PDF로 저장' 하세요")


if __name__ == "__main__":
    main()
