"""The copilot: answer a shopkeeper's question with numbers from the database.

Pipeline (four steps):
  1. route   - the LLM picks one tool and its arguments (JSON, validated by Pydantic)
  2. execute - the tool runs fixed SQLAlchemy queries and the demand forecast
  3. write   - the LLM writes a short French answer from the tool result only
  4. check   - code verifies every number in the answer appears in the tool result;
               one retry with feedback, then an abstention

Baseline (one step): the LLM gets a table of every product and answers directly.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from typing import Any, Literal

from pydantic import BaseModel, ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from lumen import tools as T
from lumen.checker import unsupported_numbers
from lumen.db import Product, Sale, StockLevel
from lumen.llm import ChatFn, load_prompt
from lumen.tools import TOOLS, AmbiguousProductError, ToolError, run_tool, tool_catalog

ABSTAIN = "Je ne peux pas répondre de façon fiable à cette question avec les données disponibles."

ToolName = Literal["get_stock", "top_sellers", "days_of_cover", "at_risk_products", "reorder_suggestion", "none"]


class ToolCall(BaseModel):
    tool: ToolName
    args: dict[str, Any] = {}


@dataclass
class CopilotAnswer:
    answer: str
    variant: str
    model: str
    tool: str | None = None
    args: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    valid_json: bool | None = None
    abstained: bool = False
    unsupported: list[float] = field(default_factory=list)
    failure_type: str | None = None
    latency_s: float = 0.0
    cost_usd: float = 0.0
    llm_calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{") :]
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start : end + 1])


def route(question: str, chat: ChatFn, model: str, out: CopilotAnswer) -> ToolCall | None:
    version, template = load_prompt("router")
    system = template.format(tools=json.dumps(tool_catalog(), ensure_ascii=False, separators=(",", ":")))
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    out.valid_json = True  # becomes False if the first answer fails validation
    for _ in range(2):
        r = chat(messages, model=model, json_mode=True, metadata={"step": "route", "prompt_version": version})
        out.latency_s += r.latency_s
        out.cost_usd += r.cost_usd
        out.llm_calls += 1
        try:
            call = ToolCall.model_validate(_parse_json(r.text))
            if call.tool != "none":
                TOOLS[call.tool][0].model_validate(call.args)
            return call
        except (ValueError, ValidationError) as e:
            out.valid_json = False
            messages += [
                {"role": "assistant", "content": r.text},
                {"role": "user", "content": f"Sortie invalide ({str(e)[:200]}). Renvoie seulement le JSON demandé."},
            ]
    return None


def write(question: str, result: dict, chat: ChatFn, model: str, out: CopilotAnswer) -> str | None:
    version, system = load_prompt("writer")
    user = f"Question : {question}\n\nRésultat de l'outil (JSON) :\n{json.dumps(result, ensure_ascii=False)}"
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for _ in range(2):
        r = chat(messages, model=model, metadata={"step": "write", "prompt_version": version})
        out.latency_s += r.latency_s
        out.cost_usd += r.cost_usd
        out.llm_calls += 1
        bad = unsupported_numbers(r.text, result, question)
        if not bad:
            out.unsupported = []
            return r.text.strip()
        out.unsupported = bad
        messages += [
            {"role": "assistant", "content": r.text},
            {
                "role": "user",
                "content": f"Ces nombres ne figurent pas dans le résultat : {bad}. "
                "Réécris la réponse avec uniquement les nombres du résultat.",
            },
        ]
    return None


def answer_pipeline(s: Session, question: str, chat: ChatFn, model: str) -> CopilotAnswer:
    out = CopilotAnswer(answer=ABSTAIN, variant="pipeline", model=model)
    call = route(question, chat, model, out)
    if call is None:
        out.abstained, out.failure_type = True, "invalid_json"
        return out
    out.tool, out.args = call.tool, call.args
    if call.tool == "none":  # the router found no tool that answers: say so rather than guess
        out.abstained, out.failure_type = True, "no_tool"
        return out
    try:
        out.result = run_tool(s, call.tool, call.args)
    except AmbiguousProductError as e:  # several products fit: ask, do not guess
        out.result = {"candidates": [{"product_id": p, "name": n} for p, n in e.candidates]}
        names = ", ".join(n for _, n in e.candidates[:-1]) + f" ou {e.candidates[-1][1]}"
        out.answer = f"Plusieurs produits correspondent à « {e.query} » : {names}. Lequel voulez-vous dire ?"
        out.abstained, out.failure_type = True, "ambiguous_product"
        return out
    except (ToolError, ValidationError) as e:
        out.abstained, out.failure_type = True, "tool_error"
        out.result = {"error": str(e)[:200]}
        return out
    text = write(question, out.result, chat, model, out)
    if text is None:
        out.abstained, out.failure_type = True, "unsupported_number"
        return out
    out.answer = text
    return out


# ---------- baseline ----------


def shop_table(s: Session) -> tuple[str, str]:
    as_of = s.scalar(select(func.max(StockLevel.as_of)))
    lines = []
    for p in s.scalars(select(Product).order_by(Product.id)):
        u7 = s.scalar(
            select(func.coalesce(func.sum(Sale.units), 0)).where(
                Sale.product_id == p.id, Sale.day > as_of - timedelta(days=7)
            )
        )
        u28 = s.scalar(
            select(func.coalesce(func.sum(Sale.units), 0)).where(
                Sale.product_id == p.id, Sale.day > as_of - timedelta(days=28)
            )
        )
        rate = T._rate(s, p.id)
        lines.append(f"{p.id} | {p.name} | {p.category} | {p.stock.on_hand} | {int(u7)} | {int(u28)} | {rate}")
    return str(as_of), "\n".join(lines)


_TABLE_CACHE: dict[int, tuple[str, str]] = {}


def answer_baseline(s: Session, question: str, chat: ChatFn, model: str) -> CopilotAnswer:
    out = CopilotAnswer(answer="", variant="baseline", model=model)
    key = id(s.get_bind())
    if key not in _TABLE_CACHE:
        _TABLE_CACHE[key] = shop_table(s)
    as_of, table = _TABLE_CACHE[key]
    version, template = load_prompt("baseline")
    messages = [
        {"role": "system", "content": template.format(as_of=as_of, table=table)},
        {"role": "user", "content": question},
    ]
    r = chat(messages, model=model, metadata={"step": "baseline", "prompt_version": version})
    out.answer, out.latency_s, out.cost_usd, out.llm_calls = r.text.strip(), r.latency_s, r.cost_usd, 1
    return out


def answer(s: Session, question: str, chat: ChatFn, model: str, variant: str = "pipeline") -> CopilotAnswer:
    fn = answer_pipeline if variant == "pipeline" else answer_baseline
    return fn(s, question, chat, model)
