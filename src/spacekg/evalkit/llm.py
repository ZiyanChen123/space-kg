"""本地 LM Studio（OpenAI 兼容）调用与 JSON 解析。"""

from __future__ import annotations

import time
from typing import Any, Callable, Optional, Tuple

import requests

from spacekg.evalkit.json_utils import extract_json_object

LM_URL = "http://127.0.0.1:1234/v1/chat/completions"
MODEL = "qwen/qwen3.5-9b"

def parse_obj(text: str) -> dict:
    """解析成 dict；失败要**抛异常**，不能返回空 dict。

    旧实现写成 ``if data is None: raise``，但 ``extract_json_object`` 解析失败时
    返回的是 ``{}`` 而不是 ``None``，于是这个分支永远不成立 —— 函数把 ``{}``
    当成功结果返回，``chat_json`` 里的 ``retries`` **一次都不会触发**。

    后果：模型偶发吐出的不可解析回复（截断、括号错位）直接被当成"裁判返回空
    对象"，上层记成 ``unjudged`` 把题毙掉，而本来只要再请求一次就能拿到正常
    回复。线上 v2/v3/v4 各有 1~3 条这样白白损失。
    """
    data = extract_json_object(text)
    if not data:
        raise ValueError("no JSON object in response: %r" % (text or "")[:200])
    return data

def chat(
    prompt: str,
    *,
    max_tokens: int,
    temperature: float = 0.0,
    timeout: float = 300.0,
    retries: int = 1,
    backoff: float = 3.0,
    reasoning_effort: Optional[str] = "none",
    extra_body: Optional[dict] = None,
    url: str = LM_URL,
    model: str = MODEL,
) -> str:
    payload: dict = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if extra_body:
        payload.update(extra_body)

    for attempt in range(retries):
        try:
            resp = requests.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(backoff * (attempt + 1))
    raise RuntimeError("unreachable")

def chat_json(
    prompt: str,
    *,
    max_tokens: int,
    parser: Callable[[str], Any] = parse_obj,
    **kwargs: Any,
) -> Tuple[Any, str]:
    """返回 (解析结果, 原始内容)；HTTP 与解析错误都按 ``retries`` 重试。"""
    retries = int(kwargs.pop("retries", 1))
    last: Optional[Exception] = None
    for attempt in range(retries):
        try:
            content = chat(prompt, max_tokens=max_tokens, retries=1, **kwargs)
            return parser(content), content
        except Exception as exc:
            last = exc
            if attempt == retries - 1:
                break
            time.sleep(float(kwargs.get("backoff", 3.0)) * (attempt + 1))
    assert last is not None
    raise last
