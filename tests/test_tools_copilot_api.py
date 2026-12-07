import json

import pytest
from fastapi.testclient import TestClient

from eval.scoring import score
from lumen import api
from lumen.copilot import ABSTAIN, answer
from lumen.tools import ToolError, run_tool


def test_tools(Session):
    with Session() as s:
        assert run_tool(s, "get_stock", {"product_id": "foods_1_001"})["on_hand"] == 10
        cover = run_tool(s, "days_of_cover", {"product_id": "FOODS_1_001"})
        assert cover["forecast_units_per_day"] == pytest.approx(2.0)
        assert cover["days_of_cover"] == pytest.approx(5.0)
        assert run_tool(s, "days_of_cover", {"product_id": "HOUSEHOLD_1_003"})["days_of_cover"] is None
        top = run_tool(s, "top_sellers", {"days": 7, "n": 2})
        assert [i["product_id"] for i in top["items"]] == ["FOODS_1_001", "HOBBIES_1_002"]
        assert top["items"][0]["units_sold"] == 14
        risk = run_tool(s, "at_risk_products", {"threshold_days": 7})
        assert risk["count"] == 1 and risk["items"][0]["product_id"] == "FOODS_1_001"
        # 2/day * (14 + 3) - 10 = 24
        assert run_tool(s, "reorder_suggestion", {"product_id": "FOODS_1_001"})["order_quantity"] == 24
        with pytest.raises(ToolError):
            run_tool(s, "get_stock", {"product_id": "NOPE_1_1"})


def test_pipeline_routes_executes_and_writes(Session, scripted):
    chat = scripted(
        [
            '{"tool": "reorder_suggestion", "args": {"product_id": "FOODS_1_001"}}',
            "Commandez 24 unités de FOODS_1_001 : vous vendez 2 unités par jour, il faut couvrir 14 jours "
            "plus 3 jours de livraison et il en reste 10.",
        ]
    )
    with Session() as s:
        out = answer(s, "Combien de FOODS_1_001 commander ?", chat, "fake", "pipeline")
    assert out.tool == "reorder_suggestion" and out.valid_json and not out.abstained
    assert out.llm_calls == 2
    assert chat.calls[0]["json_mode"] is True


def test_invented_number_triggers_a_retry_then_abstention(Session, scripted):
    route = '{"tool": "get_stock", "args": {"product_id": "FOODS_1_001"}}'
    with Session() as s:
        fixed = scripted([route, "Il reste 12 unités.", "Il reste 10 unités."])
        out = answer(s, "Stock de FOODS_1_001 ?", fixed, "fake")
        assert out.answer == "Il reste 10 unités." and out.llm_calls == 3
        assert "12" in fixed.calls[2]["messages"][-1]["content"]

        stubborn = scripted([route, "Il reste 12 unités.", "Il reste 13 unités."])
        out = answer(s, "Stock de FOODS_1_001 ?", stubborn, "fake")
        assert out.abstained and out.answer == ABSTAIN and out.failure_type == "unsupported_number"


def test_invalid_json_is_retried_then_abstains(Session, scripted):
    with Session() as s:
        out = answer(s, "Stock ?", scripted(["pas du json", '{"tool": "unknown"}']), "fake")
    assert out.abstained and out.valid_json is False and out.failure_type == "invalid_json"


def test_baseline_gets_the_whole_table(Session, scripted):
    chat = scripted(["Il reste 10 unités de FOODS_1_001."])
    with Session() as s:
        out = answer(s, "Stock de FOODS_1_001 ?", chat, "fake", "baseline")
    system = chat.calls[0]["messages"][0]["content"]
    assert "FOODS_1_001 | Lait entier 1L | FOODS | 10 | 14 | 56 | 2.0" in system
    assert out.answer.startswith("Il reste 10")


def test_scoring(Session, scripted):
    q = {
        "question": "Combien de FOODS_1_001 commander ?",
        "gold_tool": "reorder_suggestion",
        "gold_args": {"product_id": "FOODS_1_001"},
        "required": {"numbers": ["order_quantity"]},
    }
    with Session() as s:
        gold = run_tool(s, q["gold_tool"], q["gold_args"])
        good = answer(
            s,
            q["question"],
            scripted(
                [
                    json.dumps({"tool": "reorder_suggestion", "args": {"product_id": "FOODS_1_001"}}),
                    "Commandez 24 unités.",
                ]
            ),
            "fake",
        )
        wrong_tool = answer(
            s,
            q["question"],
            scripted([json.dumps({"tool": "get_stock", "args": {"product_id": "FOODS_1_001"}}), "Il reste 10 unités."]),
            "fake",
        )
    assert score(q, gold, good)["numbers_correct"] is True
    bad = score(q, gold, wrong_tool)
    assert bad["numbers_correct"] is False and bad["failure_type"] == "wrong_tool"


def test_api(Session, scripted, monkeypatch):
    monkeypatch.setattr(api, "session_factory", lambda: Session)
    chat = scripted(['{"tool": "get_stock", "args": {"product_id": "FOODS_1_001"}}', "Il reste 10 unités."])
    api.app.dependency_overrides[api.get_chat] = lambda: chat
    client = TestClient(api.app)
    try:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.post("/tools/get_stock", json={"product_id": "FOODS_1_001"}).json()["on_hand"] == 10
        assert client.post("/tools/get_stock", json={"product_id": "X"}).status_code == 422
        r = client.post("/ask", json={"question": "Stock de FOODS_1_001 ?", "model": "fake"}).json()
        assert r["answer"] == "Il reste 10 unités." and r["tool"] == "get_stock"
        assert client.get("/eval/runs").json() == []
    finally:
        api.app.dependency_overrides.clear()


def test_a_failing_judge_does_not_crash_the_run(Session, scripted):
    from eval.run_eval import preflight, run_one

    q = {
        "id": "q01",
        "split": "test",
        "type": "stock",
        "question": "Stock de FOODS_1_001 ?",
        "gold_tool": "get_stock",
        "gold_args": {"product_id": "FOODS_1_001"},
        "required": {"numbers": ["on_hand"]},
    }
    chat = scripted(['{"tool": "get_stock", "args": {"product_id": "FOODS_1_001"}}', "Il reste 10 unités."])

    def broken(messages, **kwargs):
        raise RuntimeError("model_not_found")

    summary, rows = run_one(Session, [q], "fake", "pipeline", chat, "judge-model", broken)
    assert summary["numbers_correct"] == 1.0
    assert rows[0]["judge_acceptable"] is None and "model_not_found" in rows[0]["judge_reason"]
    assert preflight(["a", "b"], broken) == ["a: model_not_found", "b: model_not_found"]


def test_ranked_answers_accept_any_tied_product():
    from eval.scoring import _missing_ranked_ids

    gold = {"items": [{"product_id": "A_1_1", "days_of_cover": 0.0}, {"product_id": "B_1_1", "days_of_cover": 0.0}]}
    full = {
        "items": [
            {"product_id": "A_1_1", "days_of_cover": 0.0},
            {"product_id": "B_1_1", "days_of_cover": 0.0},
            {"product_id": "C_1_1", "days_of_cover": 0.0},
            {"product_id": "D_1_1", "days_of_cover": 1.5},
        ]
    }
    assert _missing_ranked_ids(gold, full, "days_of_cover", {"A_1_1", "C_1_1"}) == []
    assert _missing_ranked_ids(gold, full, "days_of_cover", {"A_1_1", "D_1_1"}) == ["B_1_1"]
    gold2 = {"items": [{"product_id": "D_1_1", "units_sold": 9}, {"product_id": "A_1_1", "units_sold": 5}]}
    full2 = {"items": gold2["items"] + [{"product_id": "C_1_1", "units_sold": 5}]}
    assert _missing_ranked_ids(gold2, full2, "units_sold", {"C_1_1"}) == ["D_1_1"]


def test_router_none_means_abstain_and_scores_as_a_correct_refusal(Session, scripted):
    q = {"id": "h", "question": "Quel a été mon chiffre d'affaires ?", "expect": "abstain"}
    with Session() as s:
        out = answer(s, q["question"], scripted(['{"tool": "none", "args": {}}']), "fake")
        assert out.abstained and out.failure_type == "no_tool" and out.llm_calls == 1
        assert score(q, {}, out)["numbers_correct"] is True
        invented = answer(s, q["question"], scripted(["Il a été de 12 000 euros."]), "fake", "baseline")
        assert score(q, {}, invented)["failure_type"] == "answered_instead_of_refusing"


def test_hard_questions_are_well_formed():
    import yaml

    from lumen.tools import TOOLS

    qs = yaml.safe_load(open("eval/questions_hard.yaml", encoding="utf-8"))
    assert len(qs) == 20 and len({q["id"] for q in qs}) == 20
    for q in qs:
        if q.get("expect") != "abstain":
            TOOLS[q["gold_tool"]][0].model_validate(q["gold_args"])


def test_products_are_found_by_name_or_misspelled_code_and_ambiguity_is_asked(Session, scripted):
    with Session() as s:
        assert run_tool(s, "get_stock", {"product_id": "lait entier"})["product_id"] == "FOODS_1_001"
        assert run_tool(s, "get_stock", {"product_id": "le ballon de foot"})["product_id"] == "HOBBIES_1_002"
        assert run_tool(s, "get_stock", {"product_id": "hobbies-1-002"})["on_hand"] == 40
        out = answer(
            s,
            "Il me reste combien de lait ?",
            scripted(['{"tool": "get_stock", "args": {"product_id": "lait"}}']),
            "fake",
        )
    assert out.abstained and out.failure_type == "ambiguous_product" and out.llm_calls == 1
    assert "Lait entier 1L" in out.answer and "Lait de toilette" in out.answer and "?" in out.answer


def test_product_resolution_on_the_real_catalog():
    from lumen.catalog import ALIASES, FOODS, HOBBIES, HOUSEHOLD
    from lumen.products import AmbiguousProduct, resolve

    names = FOODS + HOUSEHOLD + HOBBIES
    catalog = {f"P{i}": n for i, n in enumerate(names)}
    aliases = {pid: ALIASES[n] for pid, n in catalog.items() if n in ALIASES}

    def find(q):
        return catalog[resolve(q, catalog, aliases)]

    assert find("yaout fraise") == "Yaourt à la fraise x4"
    assert find("zit zitoun") == "Huile d'olive 1L"
    assert find("piles AAA") == "Piles AAA x4"
    assert find("eau 1,5") == "Eau minérale 1,5L"
    for vague in ("lait", "le thon", "couches", "pâtes", "lessive"):
        with pytest.raises(AmbiguousProduct):
            find(vague)


def test_saying_there_is_none_left_counts_as_zero(Session):
    from lumen.copilot import CopilotAnswer

    q = {
        "question": "Il me reste du ballon ?",
        "gold_tool": "get_stock",
        "gold_args": {"product_id": "HOBBIES_1_002"},
        "required": {"numbers": ["on_hand"]},
    }
    gold = {"on_hand": 0}
    for text in ("Vous n'avez plus de ballons en stock.", "Il en reste 0.", "Le ballon est en rupture."):
        assert score(q, gold, CopilotAnswer(answer=text, variant="baseline", model="m"))["numbers_correct"]
    assert not score(
        q, {"on_hand": 4}, CopilotAnswer(answer="Il n'y a plus de ballons.", variant="baseline", model="m")
    )["numbers_correct"]
