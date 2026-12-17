"""Minimal synchronous OpenAI-compatible chat client."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import httpx

ENV_PATH = Path(__file__).resolve().parents[3] / "config" / ".env"
DEFAULT_BASE_URL = "https://maas.qianwenaiapi.com/compatible-mode/v1"
DEFAULT_MODEL = "deepseek-v4.1-flash-1017"

def _load_env_file() -> dict[str, str]:
    out: dict[str, str] = {}
    if not ENV_PATH.exists():
        return out
    for line in ENV_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out

_FILE_ENV = _load_env_file()

def _pick(*names: str) -> str:
    for name in names:
        value = os.getenv(name) or _FILE_ENV.get(name)
        if value:
            return value
    return ""

class LLM:
    def __init__(self, base_url: str = "", model: str = "", api_key: str = "",
                 temperature: float = 0.0, timeout: float = 600.0, seed: int = 42):
        self.base_url = (base_url or _pick("HYPOTHESIS_LLM_BASE_URL", "MAAS_BASE_URL")
                         or DEFAULT_BASE_URL).rstrip("/")
        self.model = model or _pick("HYPOTHESIS_LLM_MODEL") or DEFAULT_MODEL
        self.api_key = api_key or _pick("HYPOTHESIS_LLM_API_KEY", "MAAS_API_KEY", "LLM_API_KEY")
        self.temperature = temperature
        self.timeout = timeout
        self.seed = int(seed)

    def chat(self, system: str, user: str, *, max_tokens: int = 4000) -> str:
        msg = self.chat_raw([{"role": "system", "content": system},
                             {"role": "user", "content": user}], max_tokens=max_tokens)
        return msg.get("content") or ""

    def chat_json(self, system: str, user: str, *, max_tokens: int = 4000) -> dict:
        raw = self.chat(system, user, max_tokens=max_tokens)
        return _extract_json(raw)

    def chat_raw(self, messages: list[dict], *, tools: list[dict] | None = None,
                 tool_choice: str = "auto", max_tokens: int = 4000) -> dict:
        """发一次请求，返回 assistant message（含 `tool_calls` 时原样带回）。"""
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "seed": self.seed,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        last: Exception | None = None
        for attempt in range(5):
            try:
                resp = httpx.post(self.base_url + "/chat/completions", json=body, headers=headers,
                                  timeout=self.timeout)
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]
            except Exception as exc:  # noqa: BLE001
                last = exc
                if attempt < 4:
                    import time as _time
                    _time.sleep(2 * (attempt + 1))
        raise last  # type: ignore[misc]

def _extract_json(text: str) -> dict:
    text = (text or "").strip()
    text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
    text = re.sub(r"\n?```$", "", text).strip()
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        raise ValueError("no JSON object")
    return json.loads(m.group(0))