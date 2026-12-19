"""금오공대 규정 RAG 웹 UI (Gradio).

실행:  python app.py            -> http://127.0.0.1:7860
       SHARE=1 python app.py    -> 외부 공유 링크(share=True) 생성
"""
from __future__ import annotations

import html
import os
import re
import time

import gradio as gr

from kitrag.llm import LLMError, chat
from kitrag.rag_generate import SYSTEM, user_prompt
from kitrag.retrieval import Retriever

STRATEGY = os.environ.get("RAG_STRATEGY", "article")   # 검색 실험 1위권(하이브리드+조문 단위)
METHODS = {"하이브리드 (KURE + BM25)": "hybrid:KURE-v1", "밀집 (KURE-v1)": "KURE-v1", "키워드 (BM25)": "bm25"}
MODELS = [m.strip() for m in os.environ.get(
    "RAG_MODELS", "nvidia/nemotron-3-super-120b-a12b:free,dots-studio/dots-3-note-preview:free,liquid/lfm-2.5-2.6b:free,groq:openai/gpt-oss-20b").split(",")]
EXAMPLES = [
    ["졸업하려면 최소 몇 학점을 따야 하고 평점은 얼마 이상이어야 하나요?"],
    ["휴학은 한 번에 최대 얼마 동안 할 수 있나요?"],
    ["컴퓨터공학전공 학생이 졸업하려면 교양과 전공을 각각 몇 학점 이수해야 하고, 학칙상 졸업 요건은 무엇인가요?"],
    ["복수전공을 하려면 언제 신청해야 하고, 복수전공 학생은 전공 학점을 얼마나 들어야 하나요?"],
]
_RETRIEVERS: dict = {}


def retriever(method):
    if method not in _RETRIEVERS:
        try:
            _RETRIEVERS[method] = Retriever(method, STRATEGY, use_chroma=True)
        except Exception:  # Chroma 색인이 없으면 캐시 임베딩으로
            _RETRIEVERS[method] = Retriever(method, STRATEGY)
    return _RETRIEVERS[method]


def render_sources(chunks, cited):
    parts = []
    for i, c in enumerate(chunks, 1):
        mark = "cited" if i in cited else ""
        body = html.escape(c["text"]).replace("\n", "<br>")
        parts.append(f"<details class='src {mark}' {'open' if i in cited else ''}><summary><b>[{i}]</b> "
                     f"{html.escape(c['title'])} <span class='art'>{html.escape(c.get('article') or '')}</span>"
                     f"{' <span class=badge>인용됨</span>' if i in cited else ''}</summary><div class='body'>{body}</div></details>")
    return "".join(parts)


def answer(question, method_label, model, k, search_only):
    question = (question or "").strip()
    if not question:
        return "질문을 입력하세요.", "", ""
    t0 = time.time()
    chunks = retriever(METHODS[method_label]).search(question, k=int(k))
    t_search = time.time() - t0
    if search_only:
        return "검색만 실행했습니다. 오른쪽에서 근거를 확인하세요.", render_sources(chunks, set()), \
            f"검색 {t_search:.2f}s · {METHODS[method_label]} · chunk {STRATEGY}"
    try:
        r = chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(question, chunks)}],
                 model, temperature=0.0, max_tokens=3000 if model.endswith(":free") else 800)
        text = r["text"].strip()
        meta = f"검색 {t_search:.2f}s · 생성 {r['latency']:.1f}s · {r['model']} · {METHODS[method_label]} · chunk {STRATEGY}"
    except LLMError as e:
        text, meta = f"답변 생성 실패: {e}", ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    cited = {int(x) for x in re.findall(r"\[(\d+)\]", text)}
    return text, render_sources(chunks, cited), meta


CSS = """
.src{border:1px solid var(--border-color-primary);border-radius:8px;padding:6px 10px;margin:6px 0}
.src.cited{border-color:#2f7d4a}
.src summary{cursor:pointer}
.src .art{color:var(--body-text-color-subdued)}
.src .badge{background:#2f7d4a;color:#fff;border-radius:4px;padding:0 6px;font-size:12px;margin-left:6px}
.src .body{font-size:13px;line-height:1.55;margin-top:6px;white-space:normal}
"""

with gr.Blocks(title="금오공대 규정 RAG") as demo:
    gr.Markdown("## 국립금오공과대학교 규정 질의응답\n현행 규정 172건 + 교육과정·학사안내 13건을 근거로 답합니다. 답변의 [n]은 오른쪽 근거 번호입니다.")
    with gr.Row():
        with gr.Column(scale=5):
            q = gr.Textbox(label="질문", lines=3, placeholder="예: 졸업하려면 몇 학점이 필요한가요?")
            with gr.Row():
                method = gr.Dropdown(list(METHODS), value=list(METHODS)[0], label="검색 방식")
                model = gr.Dropdown(MODELS, value=MODELS[0], label="생성 모델 (OpenRouter)", allow_custom_value=True)
            with gr.Row():
                k = gr.Slider(1, 10, value=5, step=1, label="근거 수 (top-k)")
                search_only = gr.Checkbox(False, label="검색만 실행")
            btn = gr.Button("질문하기", variant="primary")
            ans = gr.Markdown(label="답변")
            meta = gr.Markdown()
            gr.Examples(EXAMPLES, inputs=[q], label="예시 질문 (위 2개 단순, 아래 2개 학칙+교육과정 복합)")
        with gr.Column(scale=5):
            gr.Markdown("### 검색된 근거")
            src = gr.HTML()
    btn.click(answer, [q, method, model, k, search_only], [ans, src, meta])
    q.submit(answer, [q, method, model, k, search_only], [ans, src, meta])

if __name__ == "__main__":
    demo.launch(share=os.environ.get("SHARE") == "1", server_name=os.environ.get("HOST", "127.0.0.1"),
                server_port=int(os.environ.get("PORT", 7860)), css=CSS)
