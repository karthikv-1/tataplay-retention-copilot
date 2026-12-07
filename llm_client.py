import os
import time
import warnings

import requests

import mock_llm

DEFAULT_MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
MAX_RETRIES = 3

_CLIENT_STATS = {
    "post_calls": 0,
    "retries_429": 0,
    "last_finish_reason": None,
}


class LLMClientError(RuntimeError):
    """Raised when the chat completion endpoint returns a non-retryable HTTP error."""

    def __init__(self, status_code, message):
        """Store the HTTP status code and formatted error message."""
        self.status_code = status_code
        super().__init__(f"HTTP {status_code}: {message}")


def reset_client_stats():
    """Reset the call and 429-retry counters tracked by this client."""
    _CLIENT_STATS["post_calls"] = 0
    _CLIENT_STATS["retries_429"] = 0
    _CLIENT_STATS["last_finish_reason"] = None


def get_client_stats():
    """Return a copy of the tracked call count, retry count, and finish reason."""
    return dict(_CLIENT_STATS)


def _post_request(url, headers, payload):
    """Send the POST request to the live API when LLM_MODE=live or to mock_llm otherwise."""
    mode = os.environ.get("LLM_MODE", "mock").strip().lower()
    if mode == "live":
        return requests.post(url, headers=headers, json=payload, timeout=30)
    return mock_llm.post(url, headers=headers, json=payload)


def _build_headers(api_key=None):
    """Build Authorization and Content-Type request headers from environment configuration."""
    mode = os.environ.get("LLM_MODE", "mock").strip().lower()
    if api_key is None:
        if mode == "live":
            api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("LLM_API_KEY", "")
            if not api_key:
                raise LLMClientError(401, "LLM_MODE=live requires OPENROUTER_API_KEY or LLM_API_KEY in environment")
        else:
            api_key = os.environ.get("OPENROUTER_API_KEY") or "mock-api-key"

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def call_llm(messages, temperature=0.0, max_tokens=300, url=None, headers=None):
    """Call the chat completion endpoint, retrying only on HTTP 429 with exponential backoff."""
    target_url = url if url is not None else os.environ.get("LLM_API_URL", mock_llm.URL)
    req_headers = headers if headers is not None else _build_headers()
    payload = {
        "model": DEFAULT_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for attempt in range(MAX_RETRIES + 1):
        _CLIENT_STATS["post_calls"] += 1
        resp = _post_request(target_url, req_headers, payload)
        status = resp.status_code

        if status == 200:
            choice = resp.json()["choices"][0]
            finish_reason = choice.get("finish_reason")
            _CLIENT_STATS["last_finish_reason"] = finish_reason
            if finish_reason == "length":
                warnings.warn(
                    f"LLM response truncated due to max_tokens={max_tokens} (finish_reason='length').",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return choice["message"]["content"]

        if status == 429:
            if attempt < MAX_RETRIES:
                _CLIENT_STATS["retries_429"] += 1
                time.sleep(BASE_DELAY * (2 ** attempt))
                continue
            raise LLMClientError(429, "Rate limit exceeded after maximum retries")

        if status in (400, 401, 404):
            err_msg = resp.json().get("error", {}).get("message", "Request failed")
            raise LLMClientError(status, err_msg)

        raise LLMClientError(status, f"Unexpected status code {status}")

    raise LLMClientError(429, "Rate limit exceeded")
