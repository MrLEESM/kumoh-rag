# 실행 순서 (직접 실행용)

모든 명령은 `kumoh_rag/` 폴더에서 실행합니다. 각 단계의 출력 파일을 열어 확인한 뒤 다음 단계로 넘어가세요.

## 0. 환경 준비 (10분)

```bash
cd ~/Documents/26-2/국방특화/kumoh_rag
python3.12 -m venv .venv && source .venv/bin/activate      # 3.11도 가능
pip install -r requirements.txt pdfplumber matplotlib playwright
python -m playwright install chromium                       # 보고서 PDF 변환용
```

`.env`에 키 두 개가 들어 있습니다(`GROQ_API_KEY`, `OPENROUTER_API_KEY`). 두 키는 대화창에 노출됐으니 과제 제출 후 폐기하세요.

## 1. 이미 만들어 둔 것 (검토 대상)

| 파일 | 내용 | 만든 방법 |
|---|---|---|
| `data/processed/` | 현행 규정 172건 + 교육과정·학사안내 13건 텍스트 | `crawler/crawl_regulations.py all` + `curriculum` |
| `data/eval/evalset.jsonl` | 평가 99문항 (단순 69, 멀티홉 30) | 아래 2단계 명령. 생성 gpt-oss-120b, 멀티홉 한 문서 풀이 검사 gpt-oss-20b, 정답 근거 검수 qwen3.8-27b (모두 Groq). 멀티홉 중 20문항은 규칙 기반 |
| `data/eval/evalset_raw.jsonl` | 검수 전 101문항 | |
| `data/eval/evalset_rejected.jsonl` | 검수에서 탈락한 22문항과 사유 | |
| `data/eval/subsets.json` | LLM 비교용 30문항 (단순 15, 멀티홉 15) | 무작위 seed 5 |
| `data/eval/trainset.jsonl` | 학습 데이터 80건 (이수기준표 규칙 기반, 그중 13건은 근거 없음 응답) | `build_trainset --n-llm 0 --n-table 80` |
| `data/eval/contexts.jsonl` | 99문항별 고정 검색 근거 (하이브리드 KURE+BM25, 512자, top-5) | 4단계 명령 |

평가셋을 직접 다시 만들려면 아래 명령을 쓰면 됩니다. 다만 Groq gpt-oss-120b의 일일 토큰 한도(20만)를 오늘 이미 다 써서, 내일 19시 30분쯤까지는 재생성이 불가능합니다.

```bash
python -m kitrag.evalset --simple 70 --multi 48 --model groq:openai/gpt-oss-120b --check-model groq:openai/gpt-oss-20b
python -m kitrag.evalset finalize groq:qwen/qwen3.8-27b      # 정답-근거 검수
```

규칙 기반 멀티홉 20문항은 `kitrag/evalset.py`의 `template_multi()`가 만듭니다. 학칙 제63·64조와 졸업 안내 페이지를 이수기준표 행과 결합합니다.

크롤링을 다시 돌리면 규정이 그 사이 개정됐을 경우 평가셋의 근거 위치가 어긋납니다. 제출용 실험에서는 제공된 `data/processed`를 그대로 쓰세요.

## 2. chunk 분할 (1분)

```bash
python -m kitrag.chunking
```

출력은 `data/work/chunks_{fixed-256,fixed-512,fixed-1024,article}.jsonl`입니다. 화면에 chunk 수가 5406 / 2654 / 1371 / 4648로 나오면 정상입니다.

## 3. 임베딩 (Colab GPU, 10~15분)

```bash
cd data/work && zip chunks.zip chunks_*.jsonl && cd ../..
```

1. `colab/embed_on_colab.ipynb`를 Colab에서 엽니다. 런타임은 T4 GPU로 바꿉니다.
2. 셀을 차례로 실행하고, 업로드 창이 뜨면 `chunks.zip`을 선택합니다.
3. 받은 `embeddings.zip`을 `data/work/emb/`에 풉니다. 파일 16개(`모델__전략.npy`)가 나와야 합니다.

Mac에서 직접 계산해도 됩니다(Apple Silicon이면 mps를 자동 사용). 다만 KURE와 bge-m3는 오래 걸립니다.

```bash
python -m kitrag.retrieval KURE-v1:fixed-512 bge-m3:fixed-512 me5-base:fixed-512 ko-sroberta:fixed-512   # 모델:전략 형식
```

## 4. 임베딩 × chunk 검색 평가 (과제 1·3번, 10~20분)

```bash
python -m kitrag.eval_retrieval --only-ready
```

출력은 `results/retrieval_summary.jsonl`(조합별 요약)과 `results/retrieval_per_item/`(문항별 top-5 chunk)입니다. 비교 대상은 BM25(Kiwi 형태소), ko-sroberta, me5-base, bge-m3, KURE-v1, 하이브리드(KURE+BM25)를 chunk 4종에 각각 적용한 조합입니다.

결과를 확인할 때 볼 점:
- 문항별 파일에서 멀티홉 문항의 `both`가 0인 경우를 열어, 어느 근거를 놓쳤는지 확인합니다.
- `ctx_chars`(top-5 글자 수)를 같이 봅니다. 1024자 chunk는 Recall이 높게 나와도 입력이 2배 깁니다.

가장 좋은 조합이 512자가 아니면 5단계의 `--strategy`를 그 값으로 바꾸세요. 그 경우 Chroma 색인(8단계)도 같은 조합으로 만들어야 합니다.

## 5. 고정 검색 근거 다시 만들기 (선택, 1분)

```bash
python -m kitrag.rag_generate contexts --method hybrid:KURE-v1 --strategy fixed-512 -k 5
```

## 6. OpenRouter 무료 LLM 3종 비교 (과제 2번)

OpenRouter 무료 키는 하루 50회입니다(매일 오전 9시 초기화). 3모델 × 30문항 = 90회라서 이틀에 나눠 돌려야 합니다. 답변 생성과 채점을 분리해 두었으니, 같은 명령을 다시 실행하면 이미 받은 답변은 건너뜁니다.

```bash
# (a) 답변만 생성 — 한도가 다하면 멈춤, 오전 9시 이후 같은 명령 재실행
python -m kitrag.rag_generate run --no-judge --subset llm_compare_30 --tag llm_compare \
  --models google/gemma-4-31b-it:free nvidia/nemotron-3-super-120b-a12b:free google/gemma-4-26b-a4b-it:free --workers 2

# (b) 채점 (Groq gpt-oss-20b) + 요약표
python -m kitrag.rag_generate run --subset llm_compare_30 --tag llm_compare \
  --models google/gemma-4-31b-it:free nvidia/nemotron-3-super-120b-a12b:free google/gemma-4-26b-a4b-it:free
```

출력은 `results/generation/llm_compare.jsonl`(답변, 점수, 채점 근거)과 `llm_compare_summary.jsonl`입니다.

주의할 점:
- gemma 무료 모델은 상위 제공자(Google) 혼잡으로 429가 자주 납니다. 실패한 답변은 `status: error`로 남습니다. 표의 실패율 열을 보세요.
- `status: error`인 답변은 다음 실행 때 다시 생성됩니다.

## 7. 파인튜닝 (과제 4번)

### 7-1. 학습 데이터 추가 (선택)

현재 80건은 모두 표 기반입니다. 조문 기반 LLM 문항을 추가하려면 다음을 실행합니다.

```bash
python -m kitrag.build_trainset --n-llm 60 --n-table 80     # 기존 80건에 이어붙임, qwen 한도가 다하면 자동 중단
```

### 7-2. Colab 학습 (40~60분)

1. `notebooks/unsloth_finetune.ipynb`를 Colab에서 T4 GPU로 엽니다.
2. 업로드 창에서 `data/eval/trainset.jsonl`과 `data/eval/contexts.jsonl` 두 파일을 선택합니다.
3. 노트북은 튜닝 전 답변 생성 → QLoRA 학습 → 튜닝 후 답변 생성 순으로 진행합니다. 모델은 Qwen3-4B-Instruct-2507이고, kanana로 바꾸려면 첫 셀의 `MODEL`만 수정하면 됩니다.
4. 받은 `answers_finetune.jsonl`과 `train_log.csv`를 `results/`에 넣습니다.

### 7-3. 튜닝 전/후 채점

```bash
python -m kitrag.rag_generate run --answers results/answers_finetune.jsonl --subset llm_compare_30 --tag finetune
# Groq 한도가 남으면 --subset 을 빼고 99문항 전체 채점
```

출력은 `results/generation/finetune_summary.jsonl`입니다.

## 8. 웹 UI와 화면 캡처

```bash
python -c "from kitrag.retrieval import index_chroma; index_chroma('KURE-v1','fixed-512')"   # ChromaDB 색인
python app.py                 # http://127.0.0.1:7860
SHARE=1 python app.py         # 외부 공유 링크 (share=True)
```

캡처는 `results/screenshots/`에 PNG로 저장하세요. 보고서에는 파일명 순서대로 들어가니, 예를 들어 `01_단순질의.png`, `02_복합질의_학칙+교육과정.png`처럼 번호를 붙이면 됩니다. 오른쪽 근거 패널에서 답변이 인용한 [n]이 실제 규정 문장인지 확인하는 장면을 넣으세요.

## 9. 보고서 PDF

```bash
python -m kitrag.make_report --author <이름> --student-id <학번>
```

출력은 `results/report.pdf`입니다. 결과 파일이 없는 절은 "미실행"으로 표시되고, 수치는 결과 파일에서만 가져옵니다. 고찰은 HTML(`results/report.html`)을 직접 고치거나 PDF에 덧붙이세요.

## 무료 한도 현황 (2026-10-09 22시 기준)

| 서비스·모델 | 상태 |
|---|---|
| Groq gpt-oss-120b | 일일 토큰 20만을 오늘 다 씀. 24시간 이동 창이라 내일 19:20~20:10에 순차 회복 |
| Groq qwen3.8-27b | 평가셋 검수에 약 12만 사용 |
| Groq gpt-oss-20b | 멀티홉 검사에 일부 사용. 채점에 사용 예정 |
| OpenRouter 무료 | 하루 50회. 오늘 확인 호출로 약 12회 사용, 내일 09:00 초기화 |
