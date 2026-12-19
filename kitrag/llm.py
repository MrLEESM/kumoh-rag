"""OpenRouter 호출 (재시도, JSON 파싱, 사용량 기록)."""
from __future__ import annotations

import json
import os
import re
import time

import requests

from . import common  # noqa: F401  (.env 로드)

import threading

PROVIDERS = {
    # 모델 이름 앞에 'groq:' 를 붙이면 Groq, 아니면 OpenRouter
    "openrouter": {"url": "https://openrouter.ai/api/v1/chat/completions", "env": "OPENROUTER_API_KEY"},
    "groq": {"url": "https://api.groq.com/openai/v1/chat/completions", "env": "GROQ_API_KEY"},
}
# 무료 등급 분당 한도 보호: OpenRouter :free 20 RPM, Groq 모델별 약 30 RPM
MIN_INTERVAL = {"openrouter": 3.3, "groq": 2.1}
_last_call: dict = {}
_lock = threading.Lock()
CALL_LOG: list = []   # (provider, model, status) 기록 -> 일일 한도 관리용


class LLMError(RuntimeError):
    pass


def _throttle(provider, model):
    if provider == "openrouter" and not model.endswith(":free"):
        return
    with _lock:
        wait = _last_call.get(provider, 0) + MIN_INTERVAL[provider] - time.time()
        if wait > 0:
            time.sleep(wait)
        _last_call[provider] = time.time()


def chat(messages, model, temperature=0.0, max_tokens=1200, json_mode=False, retries=5, timeout=180):
    provider = "groq" if model.startswith("groq:") else "openrouter"
    api_model = model.split(":", 1)[1] if provider == "groq" else model
    key = os.environ.get(PROVIDERS[provider]["env"])
    if not key:
        raise LLMError(f"{PROVIDERS[provider]['env']} 가 없습니다(.env 또는 환경변수)")
    URL = PROVIDERS[provider]["url"]
    payload = {"model": api_model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if provider == "openrouter":
        # 추론형 모델의 사고 토큰이 출력 한도를 다 쓰지 않도록 낮은 추론 강도 요청(지원 모델만 적용)
        payload["reasoning"] = {"effort": "low", "exclude": True}
    elif "gpt-oss" in api_model:
        payload["reasoning_effort"] = "low"
    elif "qwen" in api_model:
        payload["reasoning_effort"] = "none"
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
               "HTTP-Referer": "https://github.com/kumoh-regulation-rag", "X-Title": "KIT Regulation RAG"}
    last = ""
    free = provider == "openrouter" and model.endswith(":free")
    if free:
        retries = min(retries, 3)   # 실패 호출도 일일 50회 한도에 포함될 수 있음
    for a in range(retries):
        _throttle(provider, model)
        t0 = time.time()
        try:
            r = requests.post(URL, headers=headers, json=payload, timeout=timeout)
            data = r.json() if r.content else {}
            ch = (data or {}).get("choices") or []
            CALL_LOG.append((provider, model, r.status_code))
            if r.ok and ch and ch[0].get("message", {}).get("content"):
                return {"text": ch[0]["message"]["content"], "model": model if provider == "groq" else data.get("model", model),
                        "usage": data.get("usage", {}), "latency": round(time.time() - t0, 2)}
            err = (data or {}).get("error", {})
            last = f"HTTP {r.status_code} {str(err.get('message', err) if isinstance(err, dict) else err)[:200]}"
            if json_mode and r.status_code == 400 and ("response_format" in last.lower() or "json" in last.lower()):
                payload.pop("response_format", None)   # JSON 모드 미지원 모델
                continue
            if r.status_code == 429 and "per-day" in last.lower():
                raise LLMError(f"{model}: 일일 무료 한도 소진 ({last})")
            if r.status_code in (400, 401, 402, 403, 404):
                break
            if r.ok and free and a >= 1:      # 200 인데 빈 응답이 반복되면 한도 낭비를 막기 위해 중단
                break
            if r.status_code == 429:
                time.sleep(20 * (a + 1) if free else 10 * (a + 1))
                continue
        except (requests.RequestException, ValueError) as e:
            last = f"{type(e).__name__}: {str(e)[:200]}"
        time.sleep(min(2 ** a * 2, 30))
    raise LLMError(f"{model}: {last}")


def parse_json(text: str):
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.M).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", t, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    raise ValueError("JSON 파싱 실패: " + t[:200])
