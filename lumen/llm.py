"""Single entry point for every LLM call, through LiteLLM.

Switching model is a configuration change (a LiteLLM model string such as
"groq/openai/gpt-oss-20b" or "ollama/qwen2.5:3b"), not a code change.
When LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY are set, every call is traced
in Langfuse with its prompt name and version as metadata.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


@dataclass
class LLMResult:
    text: str
    latency_s: float
    cost_usd: float = 0.0


class ChatFn(Protocol):
    def __call__(
        self, messages: list[dict], *, model: str, json_mode: bool = False, metadata: dict | None = None
    ) -> LLMResult: ...


def load_prompt(name: str) -> tuple[str, str]:
    """Return (version, text). The first line of a prompt file is `# version: vN`."""
    raw = (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8")
    first, _, body = raw.partition("\n")
    version = first.split(":", 1)[1].strip() if first.startswith("# version:") else "v0"
    return version, body.strip()


_langfuse_ready = False


def _setup_tracing() -> None:
    global _langfuse_ready
    if _langfuse_ready:
        return
    import litellm

    if os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"):
        litellm.success_callback = ["langfuse"]
        litellm.failure_callback = ["langfuse"]
    _langfuse_ready = True


# Free tiers limit tokens per minute (Groq free: 8,000 TPM). On a rate-limit error we wait
# the delay the provider asks for and retry, instead of recording a failed answer.
MAX_RATE_LIMIT_WAITS = 15
_RETRY_AFTER = re.compile(r"try again in (?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)(ms|s))?")
MAX_WAIT_S = 120.0


class DailyLimitReached(RuntimeError):
    """The provider's daily quota is used up: waiting minutes will not help."""


def _retry_after_seconds(message: str) -> float:
    m = _RETRY_AFTER.search(message)
    if not m or not any(m.groups()):
        return 20.0
    hours, minutes, value, unit = m.groups()
    seconds = 0.0 if value is None else (float(value) / 1000 if unit == "ms" else float(value))
    return seconds + 60 * float(minutes or 0) + 3600 * float(hours or 0)


def litellm_chat(
    messages: list[dict], *, model: str, json_mode: bool = False, metadata: dict | None = None
) -> LLMResult:
    import litellm

    _setup_tracing()
    litellm.suppress_debug_info = True
    kwargs: dict = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "num_retries": 2,  # transient network errors only; rate limits are handled below
        "timeout": 90,
        "drop_params": True,
    }
    if "gpt-oss" in model:
        # gpt-oss models reason before answering; reasoning tokens count against the TPM limit.
        kwargs["reasoning_effort"] = os.environ.get("LUMEN_REASONING_EFFORT", "low")
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if metadata:
        kwargs["metadata"] = metadata

    for _ in range(MAX_RATE_LIMIT_WAITS):
        start = time.perf_counter()
        try:
            resp = litellm.completion(**kwargs)
            break
        except litellm.RateLimitError as e:
            wait = _retry_after_seconds(str(e))
            if "per day" in str(e) or "(TPD)" in str(e) or "(RPD)" in str(e) or wait > MAX_WAIT_S:
                raise DailyLimitReached(
                    f"{model}: daily quota reached, retry in about {wait / 60:.0f} min. {str(e)[:160]}"
                ) from e
            time.sleep(wait + 1.0)
    else:
        raise RuntimeError(f"{model}: still rate-limited after {MAX_RATE_LIMIT_WAITS} waits")
    latency = time.perf_counter() - start
    try:
        cost = float(litellm.completion_cost(completion_response=resp) or 0.0)
    except Exception:  # pricing unknown for some models
        cost = 0.0
    return LLMResult(text=resp.choices[0].message.content or "", latency_s=latency, cost_usd=cost)
