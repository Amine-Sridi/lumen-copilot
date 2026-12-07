"""Run the copilot over the evaluation set and record the scores.

Usage (needs at least one provider key, e.g. GROQ_API_KEY):
    python -m eval.run_eval --split test \
        --models groq/openai/gpt-oss-20b,groq/openai/gpt-oss-120b \
        --variants pipeline,baseline --judge-model groq/openai/gpt-oss-120b

Each (model, variant) pair becomes one EvalRun row in the database, one
answers.jsonl file under results/eval_runs/<timestamp>/, and one line in
results/llm_benchmark.md.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import select

from eval.judge import judge
from eval.scoring import full_ranking_args, score
from lumen.copilot import answer
from lumen.db import EvalRun, EvalScore, Product, make_session_factory
from lumen.llm import ChatFn, DailyLimitReached, litellm_chat
from lumen.tools import run_tool

QUESTIONS = Path("eval/questions.yaml")


def load_questions(split: str, path: Path = QUESTIONS) -> list[dict]:
    qs = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return [q for q in qs if split == "all" or q["split"] == split]


def summarise(rows: list[dict]) -> dict[str, Any]:
    n = len(rows)

    def rate(key: str) -> float | None:
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(sum(bool(v) for v in vals) / len(vals), 3) if vals else None

    judged = [r["judge_acceptable"] for r in rows if r.get("judge_acceptable") is not None]
    answered = [r for r in rows if r["failure_type"] != "provider_error"]
    cost = sum(r["cost_usd"] for r in rows)
    return {
        "n": n,
        "numbers_correct": rate("numbers_correct"),
        "tool_correct": rate("tool_correct"),
        "args_correct": rate("args_correct"),
        "valid_json_first_try": rate("valid_json"),
        "abstained": rate("abstained"),
        "with_unsupported_number": round(sum(bool(r["unsupported_vs_db"]) for r in rows) / n, 3) if n else None,
        "judge_acceptable": round(sum(judged) / len(judged), 3) if judged else None,
        "provider_errors": n - len(answered),
        "median_latency_s": round(statistics.median(r["latency_s"] for r in answered), 2) if answered else None,
        "cost_usd_per_1000": round(cost / n * 1000, 4) if n else None,
        "failures": {
            k: sum(1 for r in rows if r["failure_type"] == k)
            for k in sorted({r["failure_type"] for r in rows if r["failure_type"]})
        },
    }


def run_one(
    Session,
    questions: list[dict],
    model: str,
    variant: str,
    chat: ChatFn,
    judge_model: str | None = None,
    judge_chat: ChatFn | None = None,
    sleep_s: float = 0.0,
    on_row: Callable[[dict], None] | None = None,
    record: bool = True,
) -> tuple[dict, list[dict]]:
    """Answer and score every question. `on_row` saves each row as soon as it exists, so a run stopped
    by a daily quota can resume; `record` stores the finished run in the database."""
    rows = []
    with Session() as s:
        catalog = dict(s.execute(select(Product.id, Product.name)).all())
        for q in questions:
            if q.get("expect") in ("abstain", "clarify"):
                gold, full_args = {}, None
            else:
                gold, full_args = run_tool(s, q["gold_tool"], q["gold_args"]), full_ranking_args(q)
            gold_full = run_tool(s, q["gold_tool"], full_args) if full_args else None
            try:
                ans = answer(s, q["question"], chat, model, variant)
                row = {**ans.to_dict(), **score(q, gold, ans, gold_full, catalog)}
            except DailyLimitReached:
                raise  # stop the run: every later answer would fail the same way
            except Exception as e:  # a provider error is a failed answer, not a crashed run
                row = {
                    "answer": "",
                    "variant": variant,
                    "model": model,
                    "latency_s": 0.0,
                    "cost_usd": 0.0,
                    "numbers_correct": False,
                    "tool_correct": None,
                    "args_correct": None,
                    "valid_json": None,
                    "abstained": False,
                    "unsupported_vs_db": [],
                    "failure_type": "provider_error",
                    "error": str(e)[:300],
                }
            row.update({"id": q["id"], "type": q["type"], "question": q["question"], "gold": gold})
            if judge_model and judge_chat and judge_model != model and row["answer"]:
                try:
                    row.update(judge(q["question"], gold, row["answer"], judge_chat, judge_model))
                except Exception as e:
                    row.update({"judge_acceptable": None, "judge_reason": f"judge error: {str(e)[:200]}"})
            rows.append(row)
            if on_row:
                on_row(row)
            if len(rows) == 3 and all(r["failure_type"] == "provider_error" for r in rows):
                raise RuntimeError(
                    f"{model}: first 3 calls failed, check the API key or model name: {rows[0]['error']}"
                )
            if sleep_s:
                time.sleep(sleep_s)

    summary = summarise(rows) if rows else {}
    if record and rows:
        summary["run_id"] = record_run(Session, model, variant, questions[0]["split"], rows, summary)
    return summary, rows


def record_run(Session, model: str, variant: str, split: str, rows: list[dict], summary: dict) -> int:
    with Session() as s:
        run = EvalRun(model=model, variant=variant, split=split, metrics=summary)
        run.scores = [
            EvalScore(
                question_id=r["id"],
                numbers_correct=bool(r["numbers_correct"]),
                tool_correct=r.get("tool_correct"),
                valid_json=r.get("valid_json"),
                abstained=bool(r.get("abstained")),
                latency_s=float(r["latency_s"]),
                cost_usd=float(r["cost_usd"]),
                failure_type=r.get("failure_type"),
                answer=r["answer"],
            )
            for r in rows
        ]
        s.add(run)
        s.commit()
        return run.id


def preflight(models: list[str], chat: ChatFn) -> list[str]:
    """One tiny call per model; returns the error messages of the models that fail."""
    errors = []
    for m in models:
        try:
            chat([{"role": "user", "content": "Réponds seulement: ok"}], model=m)
        except Exception as e:
            errors.append(f"{m}: {str(e).splitlines()[0][:200]}")
    return errors


def benchmark_markdown(results: list[dict], split: str, judge_model: str | None) -> str:
    lines = [
        "# LLM benchmark",
        "",
        f"Split: {split} ({results[0]['summary']['n'] if results else 0} questions). "
        f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by eval/run_eval.py. "
        f"Judge: {judge_model or 'none'} (not applied to its own answers).",
        "",
        "| Model | Variant | Numbers correct | Right tool | Valid JSON 1st try | Abstained | Judge acceptable "
        "| Median latency (s) | Cost / 1000 q (USD) | Provider errors |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    def pct(v):
        return "-" if v is None else f"{v:.0%}"

    for r in results:
        s = r["summary"]
        lines.append(
            f"| {r['model']} | {r['variant']} | {pct(s['numbers_correct'])} | {pct(s['tool_correct'])} "
            f"| {pct(s['valid_json_first_try'])} | {pct(s['abstained'])} | {pct(s['judge_acceptable'])} "
            f"| {s['median_latency_s']} | {s['cost_usd_per_1000']} | {s['provider_errors']} |"
        )
    lines += ["", "## Failures by type", ""]
    for r in results:
        lines.append(f"- {r['model']} / {r['variant']}: {r['summary']['failures'] or 'none'}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", required=True, help="Comma-separated LiteLLM model strings")
    parser.add_argument("--variants", default="pipeline,baseline")
    parser.add_argument("--split", default="test", choices=["dev", "test", "hard", "real", "all"])
    parser.add_argument("--questions", type=Path, default=QUESTIONS, help="Question file (eval/questions_hard.yaml)")
    parser.add_argument("--tag", default="", help="Suffix for results/llm_benchmark<_tag>.md")
    parser.add_argument(
        "--run-dir", type=Path, default=None, help="Fixed folder for this run: rerunning the command resumes it"
    )
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--sleep", type=float, default=0.0, help="Pause between questions (free-tier rate limits)")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--limit", type=int, default=None, help="Only the first N questions (CI smoke gate)")
    parser.add_argument(
        "--fail-under", type=float, default=None, help="Exit 1 if pipeline numbers_correct is below this (CI gate)"
    )
    args = parser.parse_args()

    Session = make_session_factory()
    questions = load_questions(args.split, args.questions)[: args.limit]
    if args.run_dir:
        run_dir = args.run_dir
    else:
        run_dir = args.out / "eval_runs" / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    errors = preflight(models + ([args.judge_model] if args.judge_model else []), litellm_chat)
    if errors:
        raise SystemExit(
            "These models are not reachable with your key, nothing was run:\n  "
            + "\n  ".join(errors)
            + "\nList the models your key can use with: python scripts/groq_models.py"
        )

    results = []
    for model in models:
        for variant in [v.strip() for v in args.variants.split(",")]:
            path = run_dir / f"{model.replace('/', '_')}__{variant}.jsonl"
            done = {}
            if path.exists():  # resume: keep answered questions, retry provider errors
                for line in path.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    if row.get("failure_type") != "provider_error":
                        done[row["id"]] = row
            todo = [q for q in questions if q["id"] not in done]
            print(f"-> {model} / {variant}: {len(todo)} of {len(questions)} {args.split} questions to run", flush=True)
            with path.open("w", encoding="utf-8") as f:
                for row in done.values():
                    f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                f.flush()

                def save(row: dict, f=f) -> None:
                    f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                    f.flush()

                try:
                    run_one(
                        Session,
                        todo,
                        model,
                        variant,
                        litellm_chat,
                        args.judge_model,
                        litellm_chat,
                        args.sleep,
                        on_row=save,
                        record=False,
                    )
                except DailyLimitReached as e:
                    f.flush()
                    raise SystemExit(
                        f"\nStopped: {e}\nAnswers so far are saved in {run_dir}. "
                        f"Run the same command again once the quota is back: it resumes where it stopped."
                    ) from None
            by_id = {}
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                by_id[row["id"]] = row
            rows = [by_id[q["id"]] for q in questions if q["id"] in by_id]
            summary = summarise(rows)
            summary["run_id"] = record_run(Session, model, variant, args.split, rows, summary)
            results.append({"model": model, "variant": variant, "judge_model": args.judge_model, "summary": summary})
            print(json.dumps(summary, ensure_ascii=False), flush=True)

    (run_dir / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    md = benchmark_markdown(results, args.split, args.judge_model)
    suffix = f"_{args.tag}" if args.tag else ""
    (args.out / f"llm_benchmark{suffix}.md").write_text(md, encoding="utf-8")
    (args.out / f"llm_benchmark{suffix}.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(md)

    if args.fail_under is not None:
        worst = min(r["summary"]["numbers_correct"] for r in results if r["variant"] == "pipeline")
        if worst < args.fail_under:
            raise SystemExit(f"Eval gate failed: pipeline numbers_correct {worst:.2f} < {args.fail_under}")
        print(f"Eval gate passed: pipeline numbers_correct >= {args.fail_under}")


if __name__ == "__main__":
    main()
