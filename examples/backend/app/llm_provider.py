import asyncio
import json
import re
import time
from typing import Protocol

import httpx

from app.config import settings


class LlmProviderError(Exception):
    """Base error for LLM transport or output issues."""


class LlmUpstreamError(LlmProviderError):
    """Raised when the upstream model API times out or returns an HTTP error."""


class LlmOutputFormatError(LlmProviderError):
    """Raised when the model returns non-JSON or malformed JSON."""


class LlmProvider(Protocol):
    provider_name: str
    model_name: str

    async def analyze_document(self, text: str, repair_hint: str | None = None) -> tuple[str, float, int]:
        """Returns (raw_json_string, latency_ms, retries_used)."""
        ...


def _extract_json_block(content: str) -> str:
    cleaned = content.strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, flags=re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1].strip()
    return cleaned


class DeterministicMockProvider:
    """Offline deterministic provider for development, CI tests, and evaluation runs."""

    provider_name = "mock"

    def __init__(self, model_name: str | None = None, simulated_delay_s: float = 0.01):
        self.model_name = model_name or settings.llm_model
        self.simulated_delay_s = simulated_delay_s

    async def analyze_document(self, text: str, repair_hint: str | None = None) -> tuple[str, float, int]:
        start_t = time.perf_counter()
        if self.simulated_delay_s > 0:
            await asyncio.sleep(self.simulated_delay_s)

        lowered = text.lower()
        if any(word in lowered for word in ("outage", "incident", "critical", "down", "failure", "urgent", "breach")):
            urgency = "CRITICAL"
            sentiment = "NEGATIVE"
        elif any(word in lowered for word in ("risk", "delay", "issue", "warning", "bug", "problem")):
            urgency = "HIGH"
            sentiment = "NEGATIVE"
        elif any(word in lowered for word in ("great", "success", "improved", "on track", "approved")):
            urgency = "LOW"
            sentiment = "POSITIVE"
        else:
            urgency = "MEDIUM"
            sentiment = "NEUTRAL"

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if len(s.strip()) > 10]
        summary = " ".join(sentences[:2]) if sentences else text.strip()[:220]
        if len(summary) < 12:
            summary = f"Document summary: {text.strip()} — extracted for action tracking."

        key_points = sentences[:3] if sentences else [text.strip()[:120] or "Review document contents"]
        key_points = [kp[:240] for kp in key_points if kp.strip()] or ["Review document details"]

        tasks: list[dict[str, str | None]] = []
        if urgency in ("CRITICAL", "HIGH"):
            tasks.append(
                {
                    "title": "Investigate and mitigate high-priority issue from document",
                    "priority": "HIGH",
                    "due_hint": "Today",
                }
            )
        if any(word in lowered for word in ("report", "review", "update", "send", "follow up", "audit", "deploy")):
            tasks.append(
                {
                    "title": "Follow up on requested review or deliverable",
                    "priority": "MEDIUM",
                    "due_hint": "This week",
                }
            )
        if not tasks:
            tasks.append(
                {
                    "title": "Confirm next steps with stakeholders",
                    "priority": "LOW",
                    "due_hint": "Next sprint",
                }
            )

        payload = {
            "summary": summary[:1400],
            "sentiment": sentiment,
            "urgency": urgency,
            "key_points": key_points[:6],
            "tasks": tasks[:5],
        }
        latency_ms = round((time.perf_counter() - start_t) * 1000, 2)
        retries_used = 1 if repair_hint else 0
        return json.dumps(payload), latency_ms, retries_used


class OpenAICompatibleProvider:
    """Works with OpenAI, Ollama (/v1), vLLM, LM Studio, or any OpenAI-compatible chat endpoint."""

    provider_name = "openai_compatible"

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model_name: str | None = None,
        timeout_seconds: float | None = None,
        temperature: float | None = None,
    ):
        self.base_url = (base_url or settings.llm_base_url).rstrip("/")
        self.api_key = api_key if api_key is not None else settings.llm_api_key
        self.model_name = model_name or settings.llm_model
        self.timeout_seconds = timeout_seconds if timeout_seconds is not None else settings.llm_timeout_seconds
        self.temperature = temperature if temperature is not None else settings.llm_temperature

    async def analyze_document(self, text: str, repair_hint: str | None = None) -> tuple[str, float, int]:
        system_prompt = (
            "You are a precise enterprise document analyst. Return ONLY a valid JSON object with keys: "
            "'summary' (string), 'sentiment' ('POSITIVE'|'NEUTRAL'|'NEGATIVE'), "
            "'urgency' ('LOW'|'MEDIUM'|'HIGH'|'CRITICAL'), 'key_points' (array of non-empty strings), "
            "and 'tasks' (array of objects with 'title', 'priority' in {'LOW','MEDIUM','HIGH'}, 'due_hint' or null)."
        )
        user_prompt = f"Analyze this document:\n\n{text}"
        if repair_hint:
            user_prompt += f"\n\nPrevious output had validation issues. Fix them strictly:\n{repair_hint}"

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        body = {
            "model": self.model_name,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

        start_t = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(f"{self.base_url}/chat/completions", headers=headers, json=body)
        except httpx.TimeoutException as exc:
            raise LlmUpstreamError(f"LLM request timed out after {self.timeout_seconds}s") from exc
        except httpx.HTTPError as exc:
            raise LlmUpstreamError(f"LLM transport error: {exc}") from exc

        latency_ms = round((time.perf_counter() - start_t) * 1000, 2)

        if response.status_code >= 400:
            raise LlmUpstreamError(f"LLM upstream HTTP {response.status_code}: {response.text[:300]}")

        try:
            data = response.json()
            raw_content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LlmOutputFormatError("Unexpected response structure from LLM provider") from exc

        extracted = _extract_json_block(raw_content)
        try:
            json.loads(extracted)
        except json.JSONDecodeError as exc:
            raise LlmOutputFormatError(f"Model output is not valid JSON: {exc}") from exc

        retries_used = 1 if repair_hint else 0
        return extracted, latency_ms, retries_used


def build_llm_provider() -> LlmProvider:
    mode = settings.llm_provider.strip().lower()
    if mode == "mock":
        return DeterministicMockProvider()
    return OpenAICompatibleProvider()