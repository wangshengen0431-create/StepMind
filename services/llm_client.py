"""
OpenAI 兼容推理 / 多模态客户端 + 离线 Demo 安全降级封装
优先使用 httpx；若本机未安装 httpx 则无缝回退至标准库 urllib.request，确保零报错运行。
"""
import json
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from config import settings


def _post_json(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: float = 30.0) -> Optional[Dict[str, Any]]:
    try:
        import httpx  # type: ignore

        with httpx.Client(timeout=timeout) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            return resp.json()
    except ImportError:
        pass
    except Exception:
        return None

    try:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None


def chat_completion(
    messages: List[Dict[str, Any]],
    temperature: float = 0.25,
    max_tokens: int = 900,
    json_mode: bool = False,
) -> Optional[str]:
    """Call OpenAI-compatible Chat Completions endpoint in Live mode; return None in Demo mode."""
    if settings.demo_mode or not settings.llm_api_key:
        return None

    url = f"{settings.llm_base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.llm_api_key}",
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {
        "model": settings.reasoning_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    body = _post_json(url, headers, payload, timeout=35.0)
    if not body:
        return None
    try:
        return body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None


def vision_completion(
    messages: List[Dict[str, Any]],
    max_tokens: int = 1000,
) -> Optional[str]:
    """Call OpenAI-compatible VLM endpoint in Live mode; return None in Demo mode."""
    if not settings.vlm_live_enabled:
        return None

    url = f"{settings.vlm_base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.vlm_api_key}",
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {
        "model": settings.vlm_model,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": max_tokens,
    }
    body = _post_json(url, headers, payload, timeout=45.0)
    if not body:
        return None
    try:
        return body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None


def extract_json_object(text: Optional[str]) -> Optional[Dict[str, Any]]:
    """Safely extract first JSON object from LLM text output."""
    if not text:
        return None
    raw = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.S)
    if fence:
        raw = fence.group(1)
    else:
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end > start:
            raw = raw[start : end + 1]
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None
