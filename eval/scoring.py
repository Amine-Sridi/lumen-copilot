"""Score one copilot answer against the expected values from the database."""

from __future__ import annotations

from typing import Any

from lumen.checker import extract_numbers, matches, product_ids, unsupported_numbers
from lumen.copilot import CopilotAnswer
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


def score(question: dict, gold_result: dict, ans: CopilotAnswer) -> dict[str, Any]:
    exp_numbers, exp_ids = expected_values(gold_result, question["required"])
    found_numbers = extract_numbers(ans.answer)
    found_ids = product_ids(ans.answer)
    missing_numbers = [e for e in exp_numbers if not any(matches(f, e) for f in found_numbers)]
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
