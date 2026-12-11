"""Pinned P8 classifier; credentials come only from OPENAI_API_KEY.

CLI: set P8_OPENAI_USAGE_JSONL to a caller-chosen path, then pass
``--p8-client citelink.p8_openai_client:make_client``. Python callers can pass
``usage_log_path=...`` instead. The append-only log contains numeric usage and
HTTP status for each attempt, never prompts, completions, or credentials.
Tests inject a callable ``transport(payload)`` returning a decoded API response.
No network request is made during construction.
"""

from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import math
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .citetracer_adapter import MODEL, _classification_payload, _core

ENDPOINT = "https://api.openai.com/v1/chat/completions"


class P8APIError(RuntimeError):
    """Sanitized API failure (no server body or credentials)."""


def _request(payload):
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise P8APIError("OPENAI_API_KEY is required")
    request = Request(
        ENDPOINT, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=60) as response:
        return json.load(response)


def _retry_delay(headers, attempt):
    delay = min(60.0, 2.0 ** (attempt - 1))
    value = headers.get("Retry-After") if headers else None
    if value is not None:
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            try:
                seconds = (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                seconds = 0.0
        if seconds > 120:
            raise P8APIError("OpenAI Retry-After exceeds 120 seconds") from None
        if math.isfinite(seconds):
            delay = max(delay, seconds)
    return delay


def _unsupported_control(error):
    # Some model/API combinations reject temperature or seed. Only remove a
    # control when a structured 400 explicitly identifies that control.
    try:
        detail = json.load(error).get("error", {})
        if detail.get("code") in {"unsupported_parameter", "unsupported_value"}:
            parameter = detail.get("param")
            if parameter in {"temperature", "seed"}:
                return parameter
    except (ValueError, TypeError, AttributeError):
        pass
    return None


class P8OpenAIClient:
    model_id = MODEL

    def __init__(self, usage_log_path, *, transport=None, max_attempts=5, sleep=None):
        if not isinstance(max_attempts, int) or max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        self.usage_log_path = Path(usage_log_path)
        # Check the caller's log destination before any potentially paid call.
        with self.usage_log_path.open("a", encoding="utf-8"):
            pass
        self.transport = transport if transport is not None else _request
        self.max_attempts = max_attempts
        self.sleep = sleep if sleep is not None else time.sleep
        self._unsupported = set()

    def check_usable(self):
        """Check credentials without a request; injected transports need no key."""
        if self.transport is _request and not os.environ.get("OPENAI_API_KEY"):
            raise P8APIError("OPENAI_API_KEY is required")

    def _log(self, attempt, status, usage=None):
        usage = usage if isinstance(usage, dict) else {}
        counts = {}
        for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = usage.get(name)
            counts[name] = value if type(value) is int and value >= 0 else None
        row = {"model": MODEL, "attempt": attempt, "status": status, "usage": counts}
        with self.usage_log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")

    def classify(self, citation_authors, candidate_authors, citation_venue="",
                 candidate_venue="", citation_publisher="", candidate_publisher=""):
        self.check_usable()
        prompt = _core().bedrock_agents.FIELD_CLASSIFIER_PROMPT.format(
            citation_authors=list(citation_authors or []),
            candidate_authors=list(candidate_authors or []),
            citation_venue=citation_venue or "", candidate_venue=candidate_venue or "",
            citation_publisher=citation_publisher or "",
            candidate_publisher=candidate_publisher or "",
        )
        payload = {
            "model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "seed": 0, "max_completion_tokens": 2048,
            "response_format": {"type": "json_object"},
        }
        for parameter in self._unsupported:
            payload.pop(parameter)
        for attempt in range(1, self.max_attempts + 1):
            try:
                response = self.transport(payload)
            except HTTPError as error:
                self._log(attempt, error.code)
                parameter = _unsupported_control(error) if error.code == 400 else None
                error.close()
                if attempt < self.max_attempts:
                    if parameter in payload:
                        payload.pop(parameter)
                        self._unsupported.add(parameter)
                        continue
                    if error.code == 429 or 500 <= error.code <= 599:
                        self.sleep(_retry_delay(error.headers, attempt))
                        continue
                raise P8APIError(f"OpenAI HTTP {error.code}") from None
            except Exception:
                self._log(attempt, None)
                raise P8APIError("OpenAI transport failed") from None
            self._log(attempt, 200, response.get("usage") if isinstance(response, dict) else None)
            try:
                choice = response["choices"][0]
                if choice["finish_reason"] != "stop" or choice["message"].get("refusal"):
                    raise ValueError("incomplete classification")
                result = _classification_payload(json.loads(choice["message"]["content"]))
                publisher = result.get("publisher", {})
                if publisher.get("overall") not in {"exact", "alias", "different"}:
                    raise ValueError("invalid publisher verdict")
                return result
            except (KeyError, IndexError, ValueError, TypeError, AttributeError):
                raise P8APIError("OpenAI returned an invalid classification") from None


def make_client(*, usage_log_path=None, transport=None, max_attempts=5, sleep=None):
    """Factory compatible with h1a_cli's zero-argument MODULE:FACTORY loader."""
    if usage_log_path is None:
        usage_log_path = os.environ.get("P8_OPENAI_USAGE_JSONL")
    if not usage_log_path:
        raise ValueError("provide usage_log_path or set P8_OPENAI_USAGE_JSONL")
    return P8OpenAIClient(usage_log_path, transport=transport,
                          max_attempts=max_attempts, sleep=sleep)
