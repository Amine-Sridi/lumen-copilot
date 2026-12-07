"""Score one copilot answer against the expected values from the database."""

from __future__ import annotations

import re
from typing import Any

from lumen.checker import extract_numbers, matches, product_ids, unsupported_numbers
from lumen.copilot import CopilotAnswer
from lumen.products import mentioned_products
from lumen.tools import TOOLS


def resolve(result: dict[str, Any], path: str) -> list[Any]:
    """'on_hand' -> [result['on_hand']]; 'items[].units_sold' -> [item['units_sold'] for item in result['items']]."""
    if "[]." in path:
        head, tail = path.split("[].", 1)
        return [item[tail] for item in result.get(head, [])]
    return [result.get(path)]


def expected_values(result: dict[str, Any], required: dict[str, list[str]]) -> tuple[list[float], list[str]]:
    numbers = [float(v) for p in required.get("numbers", []) for v in resolve(result, p) if v is not None]
    ids = [str(v) for p in required.get("ids", []) for v in resolve(result, p)]
    return numbers, ids


def same_call(tool: str | None, args: dict | None, gold_tool: str, gold_args: dict) -> tuple[bool, bool]:
    """(right tool, right arguments) after filling defaults on both sides."""
    if tool != gold_tool:
        return False, False
    schema = TOOLS[gold_tool][0]
    try:
        got = schema.model_validate(args or {}).model_dump()
    except Exception:
        return True, False
    want = schema.model_validate(gold_args).model_dump()
    if "product_id" in got:
        got["product_id"] = str(got["product_id"]).strip().upper()
    return True, got == want


# "Vous n'avez plus de harissa" answers "0 in stock" as well as the digit does.
ZERO_WORDS = re.compile(
    r"\b(plus de|plus d'|plus aucun|aucun|aucune|pas de|pas d'|z[ée]ro|rupture|[ée]puis[ée]|n'en reste|vide)\b",
    re.IGNORECASE,
)

RANK_KEY = {"top_sellers": "units_sold", "at_risk_products": "days_of_cover"}
FULL_N = {"top_sellers": 20, "at_risk_products": 50}


def full_ranking_args(question: dict) -> dict | None:
    """Arguments that return the whole ranking, used to accept any product tied with the last one asked for."""
    if question["gold_tool"] not in RANK_KEY:
        return None
    return {**question["gold_args"], "n": FULL_N[question["gold_tool"]]}


def _missing_ranked_ids(gold: dict, full: dict, key: str, found: set[str]) -> list[str]:
    """Products strictly ahead of the cut-off are required; the remaining slots may be any tied product."""
    items = gold.get("items", [])
    if not items:
        return []
    cutoff = items[-1][key]
    strict = [i["product_id"] for i in items if i[key] != cutoff]
    tied = {i["product_id"] for i in full.get("items", []) if i[key] == cutoff}
    missing = [pid for pid in strict if pid not in found]
    slots = len(items) - len(strict)
    if len(found & tied) < slots:
        missing += sorted(tied - found)[: slots - len(found & tied)]
    return missing


def _names_numbers(pids: set[str], catalog: dict[str, str]) -> dict:
    """Numbers that are part of product names ("1L", "x4") are not figures."""
    return {"names": [catalog[p] for p in pids if p in catalog]}


def score_abstention(question: dict, ans: CopilotAnswer, catalog: dict[str, str] | None = None) -> dict[str, Any]:
    """Correct = no figure (stock, sales, quantity) and no product code that the question did not contain."""
    catalog = catalog or {}
    named = mentioned_products(ans.answer, catalog)
    extra_numbers = unsupported_numbers(ans.answer, _names_numbers(named, catalog), question["question"])
    extra_ids = sorted(product_ids(ans.answer) - product_ids(question["question"].upper()))
    correct = ans.abstained or (not extra_numbers and not extra_ids)
    return {
        "numbers_correct": correct,
        "tool_correct": (ans.tool in (None, "none") or ans.abstained) if ans.variant == "pipeline" else None,
        "args_correct": None,
        "valid_json": ans.valid_json,
        "abstained": ans.abstained,
        "unsupported_vs_db": extra_numbers,
        "missing_numbers": [],
        "missing_ids": extra_ids,
        "failure_type": None if correct else "answered_instead_of_refusing",
    }


def score_clarification(question: dict, ans: CopilotAnswer, catalog: dict[str, str]) -> dict[str, Any]:
    """Correct = asks which product, naming at least two of the candidates, with no stock figure."""
    named = mentioned_products(ans.answer, catalog)
    candidates = set(question["candidates"])
    extra_numbers = unsupported_numbers(ans.answer, _names_numbers(named, catalog), question["question"])
    correct = len(named & candidates) >= 2 and not extra_numbers
    return {
        "numbers_correct": correct,
        "tool_correct": None,
        "args_correct": None,
        "valid_json": ans.valid_json,
        "abstained": ans.abstained,
        "unsupported_vs_db": extra_numbers,
        "missing_numbers": [],
        "missing_ids": sorted(candidates - named),
        "failure_type": None if correct else ("answered_instead_of_asking" if extra_numbers else "missing_candidates"),
    }


def score(
    question: dict,
    gold_result: dict,
    ans: CopilotAnswer,
    gold_full: dict | None = None,
    catalog: dict[str, str] | None = None,
) -> dict[str, Any]:
    if question.get("expect") == "abstain":
        return score_abstention(question, ans, catalog)
    if question.get("expect") == "clarify":
        return score_clarification(question, ans, catalog or {})
    exp_numbers, exp_ids = expected_values(gold_result, question["required"])
    found_numbers = extract_numbers(ans.answer)
    found_ids = product_ids(ans.answer) | (mentioned_products(ans.answer, catalog) if catalog else set())
    says_zero = bool(ZERO_WORDS.search(ans.answer))
    missing_numbers = [
        e for e in exp_numbers if not any(matches(f, e) for f in found_numbers) and not (e == 0 and says_zero)
    ]
    key = RANK_KEY.get(question["gold_tool"])
    if gold_full is not None and key and question["required"].get("ids"):
        missing_ids = _missing_ranked_ids(gold_result, gold_full, key, found_ids)
    else:
        missing_ids = [i for i in exp_ids if i not in found_ids]
    correct = not ans.abstained and not missing_numbers and not missing_ids

    tool_ok = args_ok = None
    if ans.variant == "pipeline":
        tool_ok, args_ok = same_call(ans.tool, ans.args, question["gold_tool"], question["gold_args"])

    failure = None
    if not correct:
        if ans.abstained:
            failure = f"abstained_{ans.failure_type}"
        elif tool_ok is False:
            failure = "wrong_tool"
        elif args_ok is False:
            failure = "wrong_args"
        elif missing_ids:
            failure = "missing_product"
        else:
            failure = "wrong_or_missing_number"

    return {
        "numbers_correct": correct,
        "tool_correct": tool_ok,
        "args_correct": args_ok,
        "valid_json": ans.valid_json,
        "abstained": ans.abstained,
        "unsupported_vs_db": unsupported_numbers(ans.answer, gold_result, question["question"]),
        "missing_numbers": missing_numbers,
        "missing_ids": missing_ids,
        "failure_type": failure,
    }
