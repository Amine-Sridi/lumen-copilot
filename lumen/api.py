"""FastAPI service.

uvicorn lumen.api:app --reload
POST /ask           {"question": "...", "model": "groq/llama-3.1-8b-instant", "variant": "pipeline"}
POST /tools/{name}  call one deterministic tool directly
POST /eval/runs     start an evaluation in the background
GET  /eval/runs     list recorded runs and their metrics
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Literal

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException
from pydantic import BaseModel, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from lumen.copilot import answer
from lumen.db import EvalRun, make_session_factory
from lumen.llm import ChatFn, litellm_chat
from lumen.tools import ToolError, run_tool, tool_catalog

DEFAULT_MODEL = os.environ.get("LUMEN_MODEL", "groq/llama-3.1-8b-instant")

app = FastAPI(title="Lumen Copilot", version="0.1.0")


@lru_cache
def session_factory() -> sessionmaker[Session]:
    return make_session_factory()


def get_session():
    with session_factory()() as s:
        yield s


def get_chat() -> ChatFn:
    return litellm_chat


class AskRequest(BaseModel):
    question: str
    model: str = DEFAULT_MODEL
    variant: Literal["pipeline", "baseline"] = "pipeline"


class EvalRequest(BaseModel):
    model: str = DEFAULT_MODEL
    variant: Literal["pipeline", "baseline"] = "pipeline"
    split: Literal["dev", "test", "all"] = "dev"
    judge_model: str | None = None


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/tools")
def list_tools() -> list[dict[str, Any]]:
    return tool_catalog()


@app.post("/tools/{name}")
def call_tool(name: str, args: dict[str, Any], s: Session = Depends(get_session)) -> dict[str, Any]:
    try:
        return run_tool(s, name, args)
    except (ToolError, ValidationError) as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


@app.post("/ask")
def ask(req: AskRequest, s: Session = Depends(get_session), chat: ChatFn = Depends(get_chat)) -> dict[str, Any]:
    return answer(s, req.question, chat, req.model, req.variant).to_dict()


def _run_eval(req: EvalRequest, chat: ChatFn) -> None:
    from eval.run_eval import load_questions, run_one

    run_one(session_factory(), load_questions(req.split), req.model, req.variant, chat, req.judge_model, chat)


@app.post("/eval/runs", status_code=202)
def start_eval(req: EvalRequest, background: BackgroundTasks, chat: ChatFn = Depends(get_chat)) -> dict[str, str]:
    background.add_task(_run_eval, req, chat)
    return {"status": "started", "model": req.model, "variant": req.variant, "split": req.split}


@app.get("/eval/runs")
def list_runs(s: Session = Depends(get_session)) -> list[dict[str, Any]]:
    runs = s.scalars(select(EvalRun).order_by(EvalRun.id.desc()))
    return [
        {
            "id": r.id,
            "created_at": str(r.created_at),
            "model": r.model,
            "variant": r.variant,
            "split": r.split,
            "metrics": r.metrics,
        }
        for r in runs
    ]
