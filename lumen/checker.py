"""Check that every number in a generated answer comes from the tool result.

The writer LLM is told to reuse the tool's numbers only. This check enforces
it in code: any number in the answer that is not in the tool result (or in the
question itself) is reported as unsupported.
"""

from __future__ import annotations

import re
from typing import Any

PRODUCT_ID = re.compile(r"\b[A-Z]+_\d+_\d+\b")
# 1 234,5 / 1234.5 / 12 ; thin and non-breaking spaces as thousand separators
NUMBER = re.compile(r"(?<![\w.,])\d{1,3}(?:[   ]\d{3})+(?:[.,]\d+)?(?![\w])|(?<![\w])\d+(?:[.,]\d+)?")


def extract_numbers(text: str) -> list[float]:
    text = PRODUCT_ID.sub(" ", text)
    out = []
    for m in NUMBER.finditer(text):
        raw = re.sub(r"[   ]", "", m.group()).replace(",", ".")
        try:
            out.append(float(raw))
        except ValueError:
            continue
    return out


def product_ids(text: str) -> set[str]:
    return set(PRODUCT_ID.findall(text.upper()))


def _collect(value: Any, acc: list[float]) -> None:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        acc.append(float(value))
    elif isinstance(value, str):
        acc.extend(extract_numbers(value))
    elif isinstance(value, dict):
        for v in value.values():
            _collect(v, acc)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _collect(v, acc)


def matches(found: float, expected: float) -> bool:
    """Accept the value itself or the value rounded to the unit or the tenth."""
    return any(
        abs(found - candidate) < 1e-6
        for candidate in (expected, round(expected), round(expected, 1), float(int(expected)))
    )


def allowed_numbers(result: dict, question: str = "") -> list[float]:
    acc: list[float] = []
    _collect(result, acc)
    acc.extend(extract_numbers(question))
    return acc


def unsupported_numbers(answer: str, result: dict, question: str = "") -> list[float]:
    allowed = allowed_numbers(result, question)
    return [n for n in extract_numbers(answer) if not any(matches(n, a) for a in allowed)]
