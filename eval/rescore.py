"""Re-score saved answers with the current scoring code, without calling any model.

Usage:
    python -m eval.rescore --run results/eval_runs/<stamp>
Rewrites the run's jsonl files and summary.json, results/llm_benchmark.md and .json.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import yaml
from sqlalchemy import select

from eval.run_eval import QUESTIONS, benchmark_markdown, summarise
from eval.scoring import full_ranking_args, score
from lumen.copilot import CopilotAnswer
from lumen.db import Product, make_session_factory
from lumen.tools import run_tool

ANSWER_FIELDS = {f.name for f in dataclasses.fields(CopilotAnswer)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    questions = {q["id"]: q for q in yaml.safe_load(args.questions.read_text(encoding="utf-8"))}
    Session = make_session_factory()
    results, judge_model, split = [], None, "test"
    with Session() as s:
        catalog = dict(s.execute(select(Product.id, Product.name)).all())
        for path in sorted(args.run.glob("*.jsonl")):
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            for row in rows:
                q = questions[row["id"]]
                split = q["split"]
                if row.get("failure_type") == "provider_error":
                    continue
                if q.get("expect") in ("abstain", "clarify"):
                    gold, gold_full = {}, None
                else:
                    gold = run_tool(s, q["gold_tool"], q["gold_args"])
                    full_args = full_ranking_args(q)
                    gold_full = run_tool(s, q["gold_tool"], full_args) if full_args else None
                ans = CopilotAnswer(**{k: v for k, v in row.items() if k in ANSWER_FIELDS})
                # the saved failure_type is the scored one: recover the copilot's own reason
                ft = ans.failure_type or ""
                while ft.startswith("abstained_"):
                    ft = ft.removeprefix("abstained_")
                ans.failure_type = ft if ans.abstained and ft else None
                row.update(score(q, gold, ans, gold_full, catalog))
                row["gold"] = gold
            with path.open("w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            model, variant = rows[0]["model"], rows[0]["variant"]
            results.append({"model": model, "variant": variant, "summary": summarise(rows)})

    summary_path = args.run / "summary.json"
    if summary_path.exists():
        old = json.loads(summary_path.read_text())
        judge_model = next((r.get("judge_model") for r in old if r.get("judge_model")), None)
    order = {"pipeline": 0, "baseline": 1}
    results.sort(key=lambda r: (r["model"], order.get(r["variant"], 2)))
    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    suffix = f"_{args.tag}" if args.tag else ""
    (args.out / f"llm_benchmark{suffix}.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    md = benchmark_markdown(results, split, judge_model or "groq/openai/gpt-oss-120b")
    (args.out / f"llm_benchmark{suffix}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
