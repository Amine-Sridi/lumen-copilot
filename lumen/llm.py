"""Single entry point for every LLM call, through LiteLLM.

Switching model is a configuration change (a LiteLLM model string such as
"groq/llama-3.1-8b-instant" or "gemini/gemini-2.0-flash"), not a code change.
When LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY are set, every call is traced
in Langfuse with its prompt name and version as metadata.
"""

from __future__ import annotations

import os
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


def litellm_chat(
    messages: list[dict], *, model: str, json_mode: bool = False, metadata: dict | None = None
) -> LLMResult:
    import litellm

    _setup_tracing()
    kwargs: dict = {"model": model, "messages": messages, "temperature": 0, "num_retries": 4, "timeout": 60}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if metadata:
        kwargs["metadata"] = metadata
    start = time.perf_counter()
    resp = litellm.completion(**kwargs)
    latency = time.perf_counter() - start
    try:
        cost = float(litellm.completion_cost(completion_response=resp) or 0.0)
    except Exception:  # pricing unknown for some models
        cost = 0.0
    return LLMResult(text=resp.choices[0].message.content or "", latency_s=latency, cost_usd=cost)
