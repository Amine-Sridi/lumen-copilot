"""Generate the fixed evaluation set: 40 shopkeeper questions in six types.

Questions come from hand-written French templates (several phrasings per type)
filled with products drawn with a fixed seed. Each question stores the tool
call that answers it; the expected numbers are recomputed from the database at
evaluation time, never written by an LLM. Questions alternate between the dev
split (for prompt tuning) and the test split (reported results).

Usage:
    python -m eval.make_questions --out eval/questions.yaml
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import yaml

from lumen.db import make_session_factory
from lumen.tools import run_tool

SEED = 7

TEMPLATES = {
    "stock": [
        "Combien de {pid} me reste-t-il en stock ?",
        "Il me reste combien d'unités de {pid} ?",
        "Quel est mon stock actuel pour {pid} ?",
        "J'ai encore du {pid} en rayon ? Combien exactement ?",
    ],
    "top_sellers": [
        "Quels sont mes {n} produits les plus vendus sur les {days} derniers jours ?",
        "Donne-moi le top {n} des ventes en unités sur {days} jours.",
        "Sur les {days} derniers jours, quels {n} articles se sont le plus vendus ?",
    ],
    "days_of_cover": [
        "Pendant combien de jours mon stock de {pid} va-t-il tenir ?",
        "Dans combien de jours je serai en rupture de {pid} ?",
        "Mon stock de {pid} couvre combien de jours de ventes ?",
    ],
    "at_risk": [
        "Combien de produits risquent la rupture dans les {t} prochains jours ? Cite les {n} plus urgents.",
        "Quels articles vont manquer d'ici {t} jours ? Donne le nombre total et les {n} plus urgents.",
        "Fais-moi la liste des {n} produits les plus proches de la rupture (moins de {t} jours), et dis-moi combien il y en a en tout.",
    ],
    "reorder": [
        "Combien d'unités de {pid} dois-je commander aujourd'hui ?",
        "Je passe commande chez le fournisseur : combien de {pid} je prends ?",
        "Combien de {pid} commander pour tenir {target} jours, sachant que la livraison prend {lead} jours ?",
    ],
    "explain": [
        "Pourquoi devrais-je commander du {pid} maintenant ? Explique-moi le calcul.",
        "Explique-moi simplement la quantité de {pid} à commander.",
        "D'où vient ta recommandation de commande pour {pid} ?",
    ],
}

COUNTS = {"stock": 7, "top_sellers": 7, "days_of_cover": 7, "at_risk": 6, "reorder": 7, "explain": 6}


def build() -> list[dict]:
    rng = random.Random(SEED)
    Session = make_session_factory()
    with Session() as s:
        from lumen.db import Product

        pids = sorted(p.id for p in s.query(Product))
        with_sales = [p for p in pids if run_tool(s, "days_of_cover", {"product_id": p})["days_of_cover"] is not None]
        needs_order = [
            p for p in with_sales if run_tool(s, "reorder_suggestion", {"product_id": p})["order_quantity"] > 0
        ]

    questions = []
    for qtype, count in COUNTS.items():
        for i in range(count):
            tpl = TEMPLATES[qtype][i % len(TEMPLATES[qtype])]
            if qtype == "stock":
                pid = rng.choice(pids)
                q, tool, args, need = tpl.format(pid=pid), "get_stock", {"product_id": pid}, {"numbers": ["on_hand"]}
            elif qtype == "top_sellers":
                n, days = rng.choice([3, 5]), rng.choice([7, 28])
                q, tool, args = tpl.format(n=n, days=days), "top_sellers", {"days": days, "n": n}
                need = {"numbers": ["items[].units_sold"], "ids": ["items[].product_id"]}
            elif qtype == "days_of_cover":
                pid = rng.choice(with_sales)
                q, tool, args = tpl.format(pid=pid), "days_of_cover", {"product_id": pid}
                need = {"numbers": ["days_of_cover"]}
            elif qtype == "at_risk":
                t, n = rng.choice([3, 5, 7, 10]), 3
                q, tool, args = tpl.format(t=t, n=n), "at_risk_products", {"threshold_days": t, "n": n}
                need = {"numbers": ["count"], "ids": ["items[].product_id"]}
            elif qtype == "reorder":
                pid = rng.choice(needs_order)
                if "{target}" in tpl:
                    target, lead = rng.choice([7, 10, 21]), rng.choice([2, 5])
                    q = tpl.format(pid=pid, target=target, lead=lead)
                    args = {"product_id": pid, "target_days": target, "lead_time_days": lead}
                else:
                    q, args = tpl.format(pid=pid), {"product_id": pid}
                tool, need = "reorder_suggestion", {"numbers": ["order_quantity"]}
            else:  # explain
                pid = rng.choice(needs_order)
                q, tool, args = tpl.format(pid=pid), "reorder_suggestion", {"product_id": pid}
                need = {"numbers": ["order_quantity", "forecast_units_per_day", "on_hand"]}
            questions.append({"type": qtype, "question": q, "gold_tool": tool, "gold_args": args, "required": need})

    for i, q in enumerate(questions):
        q["id"] = f"q{i + 1:02d}"
        q["split"] = "dev" if i % 2 == 0 else "test"
    return [
        {k: q[k] for k in ("id", "split", "type", "question", "gold_tool", "gold_args", "required")} for q in questions
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("eval/questions.yaml"))
    args = parser.parse_args()
    qs = build()
    args.out.write_text(yaml.safe_dump(qs, allow_unicode=True, sort_keys=False, width=200), encoding="utf-8")
    print(f"{len(qs)} questions -> {args.out}")


if __name__ == "__main__":
    main()
