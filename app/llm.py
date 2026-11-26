import json
import logging
import random
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
from json_repair import repair_json

from app.config import Settings
from app.parsers import PageImage

logger = logging.getLogger(__name__)

_semaphore: threading.BoundedSemaphore | None = None
_semaphore_size: int | None = None
_semaphore_lock = threading.Lock()


@dataclass
class ModelUsage:
    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0


@dataclass
class UsageTracker:
    models: dict[str, ModelUsage] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, model: str, usage: dict[str, Any] | None) -> None:
        with self._lock:
            item = self.models.setdefault(model, ModelUsage())
            item.calls += 1
            usage = usage or {}
            item.tokens_in += int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
            item.tokens_out += int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
            item.cost_usd += float(usage.get("cost") or 0)

    def metadata(self) -> dict[str, Any]:
        with self._lock:
            return {
                "model_calls": sum(item.calls for item in self.models.values()),
                "tokens_in": sum(item.tokens_in for item in self.models.values()),
                "tokens_out": sum(item.tokens_out for item in self.models.values()),
                "cost_usd": round(sum(item.cost_usd for item in self.models.values()), 8),
                "models": {
                    model: {
                        "calls": item.calls,
                        "tokens_in": item.tokens_in,
                        "tokens_out": item.tokens_out,
                        "cost_usd": round(item.cost_usd, 8),
                    }
                    for model, item in self.models.items()
                },
            }


class LLMGateway:
    def __init__(self, settings: Settings, tracker: UsageTracker):
        self.settings = settings
        self.tracker = tracker
        self.endpoint = f"{settings.llm_base_url.rstrip('/')}/chat/completions"
        self.semaphore = _get_semaphore(settings.max_llm_concurrency)

    def json_completion(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        images: list[PageImage] | None = None,
        max_tokens: int = 12_000,
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for image in images or []:
            content.append(
                {"type": "text", "text": f"The following image is PDF page {image.page_number}."}
            )
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{image.mime_type};base64,{image.base64_data}"
                    },
                }
            )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ]
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        response = self._request(payload)
        choice = response.get("choices", [{}])[0]
        message = choice.get("message", {})
        raw_content = message.get("content", "")
        if isinstance(raw_content, list):
            raw_content = "".join(
                part.get("text", "") for part in raw_content if isinstance(part, dict)
            )
        self.tracker.record(model, response.get("usage"))
        return _parse_json(str(raw_content))

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.settings.llm_api_key}",
            "Content-Type": "application/json",
        }
        last_error: Exception | None = None
        for attempt in range(6):
            try:
                with self.semaphore:
                    with httpx.Client(timeout=httpx.Timeout(180, connect=20)) as client:
                        response = client.post(self.endpoint, headers=headers, json=payload)
                if response.status_code == 400 and "response_format" in payload:
                    logger.info("model rejected response_format; retrying without it")
                    payload = {key: value for key, value in payload.items() if key != "response_format"}
                    continue
                if response.status_code == 429 or response.status_code >= 500:
                    retry_after = response.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else 2**attempt
                    time.sleep(min(delay + random.random(), 30))
                    continue
                response.raise_for_status()
                return response.json()
            except (httpx.TimeoutException, httpx.NetworkError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < 5:
                    time.sleep(min(2**attempt + random.random(), 30))
        raise RuntimeError(f"LLM request failed after retries: {last_error or 'provider error'}")


def _get_semaphore(size: int) -> threading.BoundedSemaphore:
    global _semaphore, _semaphore_size
    with _semaphore_lock:
        if _semaphore is None:
            _semaphore = threading.BoundedSemaphore(size)
            _semaphore_size = size
        elif _semaphore_size != size:
            logger.warning(
                "LLM concurrency was already configured as %s; ignoring %s",
                _semaphore_size,
                size,
            )
        return _semaphore


def _parse_json(content: str) -> dict[str, Any]:
    cleaned = content.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0:
            raise ValueError("model response did not contain a JSON object")
        candidate = cleaned[start : end + 1] if end > start else cleaned[start:]
        value = json.loads(repair_json(candidate))
    if not isinstance(value, dict):
        raise ValueError("model response JSON must be an object")
    return value

