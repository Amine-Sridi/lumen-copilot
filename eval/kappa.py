"""Calibrate the LLM judge against human labels with Cohen's kappa.

Step 1 - export answers to label (the judge's verdict is hidden):
    python -m eval.kappa export --run results/eval_runs/<stamp> --n 40
Step 2 - open eval/annotations.csv and fill the `human_acceptable` column with 1 or 0.
Step 3 - compute agreement:
    python -m eval.kappa score
Below 0.6, fix the judge rubric (prompts/judge.txt) before trusting its scores.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

ANNOTATIONS = Path("eval/annotations.csv")
FIELDS = ["key", "question", "answer", "human_acceptable", "judge_acceptable"]


def cohen_kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    if n == 0:
        raise ValueError("no paired labels")
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def export(run_dir: Path, n: int, seed: int = 0) -> int:
    rows = []
    for path in sorted(run_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("judge_acceptable") is not None:
                rows.append(
                    {
                        "key": f"{path.stem}:{r['id']}",
                        "question": r["question"],
                        "answer": r["answer"],
                        "human_acceptable": "",
                        "judge_acceptable": int(r["judge_acceptable"]),
                    }
                )
    random.Random(seed).shuffle(rows)
    rows = rows[:n]
    with ANNOTATIONS.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def score() -> dict:
    with ANNOTATIONS.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["human_acceptable"].strip() in {"0", "1"}]
    human = [int(r["human_acceptable"]) for r in rows]
    judge = [int(r["judge_acceptable"]) for r in rows]
    agreement = sum(h == j for h, j in zip(human, judge, strict=True)) / len(rows)
    return {"n": len(rows), "agreement": round(agreement, 3), "cohen_kappa": round(cohen_kappa(human, judge), 3)}


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--run", type=Path, required=True)
    e.add_argument("--n", type=int, default=40)
    sub.add_parser("score")
    args = parser.parse_args()
    if args.cmd == "export":
        print(f"{export(args.run, args.n)} answers to label -> {ANNOTATIONS}")
    else:
        result = score()
        Path("results/judge_calibration.json").write_text(json.dumps(result, indent=2))
        print(result)


if __name__ == "__main__":
    main()
