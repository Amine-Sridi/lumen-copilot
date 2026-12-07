"""Print the measured numbers behind the CV entry, straight from results/.

Nothing here is estimated: every figure is read from a results file written by
lumen.backtest or eval.run_eval. If a file is missing, the line says so.
"""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path("results")


def pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100:.0f} %"


def main() -> None:
    fc_path = RESULTS / "forecast_backtest.json"
    if fc_path.exists():
        fc = {r["method"]: r for r in json.loads(fc_path.read_text())["overall"]}
        best = min(fc.values(), key=lambda r: r["total_horizon_wape"])
        print(
            f"Forecast: {best['method']} WAPE {best['total_horizon_wape']:.3f} on 28-day totals "
            f"vs {fc['naive_7d']['total_horizon_wape']:.3f} for the 7-day naive mean (150 M5 products, 3 windows)."
        )
    else:
        print("Forecast: results/forecast_backtest.json missing (run scripts/download_data.sh).")

    sets = (
        ("_real", "real split, 60 realistic hand-written questions"),
        ("", "test split, 20 templated questions"),
        ("_hard", "hard split, 20 hand-written questions"),
    )
    for tag, label in sets:
        path = RESULTS / f"llm_benchmark{tag}.json"
        if not path.exists():
            print(f"LLM benchmark ({label}): {path} missing (run scripts/bench.sh).")
            continue
        runs = json.loads(path.read_text())
        errors = sum(r["summary"].get("provider_errors", 0) for r in runs)
        print(f"\nLLM benchmark ({label}):")
        if errors:
            print(f"  {errors} answers failed on provider errors: not valid, rerun scripts/bench.sh.")
            continue
        by_model: dict[str, dict] = {}
        for r in runs:
            by_model.setdefault(r["model"], {})[r["variant"]] = r["summary"]
        for model, v in by_model.items():
            p, b = v.get("pipeline", {}), v.get("baseline", {})
            print(
                f"  {model}: pipeline {pct(p.get('numbers_correct'))} vs baseline {pct(b.get('numbers_correct'))} "
                f"correct; right tool {pct(p.get('tool_correct'))}; abstained {pct(p.get('abstained'))}; "
                f"median latency {p.get('median_latency_s')} s"
            )

    calib = RESULTS / "judge_calibration.json"
    if calib.exists():
        print(f"\nJudge calibration: {json.loads(calib.read_text())}")


if __name__ == "__main__":
    main()
