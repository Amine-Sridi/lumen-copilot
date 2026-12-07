import json
import sys

import pytest

from eval import run_eval
from lumen.llm import DailyLimitReached, LLMResult


def test_a_run_stopped_by_the_daily_quota_resumes_where_it_stopped(Session, monkeypatch, tmp_path):
    questions = [
        {
            "id": f"q{i}",
            "split": "real",
            "type": "stock",
            "question": "Stock de lait entier ?",
            "gold_tool": "get_stock",
            "gold_args": {"product_id": "FOODS_1_001"},
            "required": {"numbers": ["on_hand"]},
        }
        for i in range(3)
    ]
    calls = {"n": 0, "limit": 3}

    def chat(messages, *, model, json_mode=False, metadata=None):
        calls["n"] += 1
        if calls["n"] > calls["limit"]:
            raise DailyLimitReached("quota")
        step = (metadata or {}).get("step")
        text = (
            '{"tool": "get_stock", "args": {"product_id": "lait entier"}}' if step == "route" else "Il reste 10 unités."
        )
        return LLMResult(text=text, latency_s=0.01)

    monkeypatch.setattr(run_eval, "make_session_factory", lambda: Session)
    monkeypatch.setattr(run_eval, "load_questions", lambda split, path: questions)
    monkeypatch.setattr(run_eval, "litellm_chat", chat)
    monkeypatch.setattr(run_eval, "preflight", lambda models, chat: [])
    argv = [
        "run_eval",
        "--models",
        "fake",
        "--variants",
        "pipeline",
        "--split",
        "real",
        "--tag",
        "t",
        "--run-dir",
        str(tmp_path / "run"),
        "--out",
        str(tmp_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit, match="resumes where it stopped"):
        run_eval.main()  # 2 calls per question: question 1 answered, question 2 stopped by the quota
    saved = (tmp_path / "run" / "fake__pipeline.jsonl").read_text().splitlines()
    assert [json.loads(r)["id"] for r in saved] == ["q0"]

    calls.update(n=0, limit=100)
    run_eval.main()
    rows = [json.loads(r) for r in (tmp_path / "run" / "fake__pipeline.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == ["q0", "q1", "q2"] and all(r["numbers_correct"] for r in rows)
    assert json.loads((tmp_path / "llm_benchmark_t.json").read_text())[0]["summary"]["n"] == 3
