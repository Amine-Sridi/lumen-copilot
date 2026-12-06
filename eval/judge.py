"""LLM-as-a-judge: is an answer acceptable for a shopkeeper?

The judge must be a different model from the one that produced the answer, to
limit self-preference. Its verdicts are only trusted after calibration against
human labels (see eval/kappa.py).
"""

from __future__ import annotations

import json

from lumen.copilot import _parse_json
from lumen.llm import ChatFn, load_prompt


def judge(question: str, db_result: dict, answer: str, chat: ChatFn, model: str) -> dict:
    version, system = load_prompt("judge")
    user = (
        f"Question : {question}\n\nRésultat exact de la base (JSON) :\n"
        f"{json.dumps(db_result, ensure_ascii=False)}\n\nRéponse de l'assistant :\n{answer}"
    )
    r = chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        model=model,
        json_mode=True,
        metadata={"step": "judge", "prompt_version": version},
    )
    try:
        verdict = _parse_json(r.text)
        acceptable = bool(verdict["acceptable"])
        reason = str(verdict.get("reason", ""))
    except (ValueError, KeyError):
        acceptable, reason = None, f"unparseable judge output: {r.text[:120]}"
    return {"judge_acceptable": acceptable, "judge_reason": reason, "judge_cost_usd": r.cost_usd}
