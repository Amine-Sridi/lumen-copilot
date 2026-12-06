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

    bench_path = RESULTS / "llm_benchmark.json"
    if not bench_path.exists():
        print("LLM benchmark: results/llm_benchmark.json missing (run scripts/bench.sh).")
        return
    runs = json.loads(bench_path.read_text())
    by_model: dict[str, dict] = {}
    for r in runs:
        by_model.setdefault(r["model"], {})[r["variant"]] = r["summary"]

    print("\nLLM benchmark (test split):")
    for model, v in by_model.items():
        p, b = v.get("pipeline", {}), v.get("baseline", {})
        print(
            f"  {model}: pipeline {pct(p.get('numbers_correct'))} vs baseline {pct(b.get('numbers_correct'))} "
            f"numbers correct; right tool {pct(p.get('tool_correct'))}; "
            f"median latency {p.get('median_latency_s')} s; cost/1000 q ${p.get('cost_usd_per_1000')}"
        )

    errors = sum(r["summary"].get("provider_errors", 0) for r in runs)
    if errors:
        print(f"\n{errors} answers failed on provider errors: these numbers are not valid, rerun scripts/bench.sh.")
        return
    complete = {m: v for m, v in by_model.items() if "pipeline" in v and "baseline" in v}
    if not complete:
        return
    model, v = max(complete.items(), key=lambda kv: kv[1]["pipeline"]["numbers_correct"] or 0)
    n = v["pipeline"]["n"]
    models = ", ".join(m.split("/")[-1] for m in by_model)
    print("\nCV bullets 3 and 4 (French), with the measured values:")
    print(
        f"- Obtenu {pct(v['pipeline']['numbers_correct'])} de réponses aux chiffres exacts contre "
        f"{pct(v['baseline']['numbers_correct'])} quand le LLM lit directement le tableau, "
        f"sur {n} questions test ({model.split('/')[-1]})."
    )
    print(
        f"- Routé tous les appels par LiteLLM et tracé dans Langfuse pour comparer {models} sur la justesse, "
        "la latence et le coût sans changer le code applicatif, au prix d'une couche d'abstraction de plus."
    )
    calib = RESULTS / "judge_calibration.json"
    if calib.exists():
        print(f"\nJudge calibration: {json.loads(calib.read_text())}")


if __name__ == "__main__":
    main()
