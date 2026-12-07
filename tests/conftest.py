"""Test fixtures: a tiny synthetic shop in SQLite and a scripted fake LLM.

The fake LLM only exists to exercise the code paths offline (CI has no
provider key). No result in results/ comes from it.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, timedelta

import pytest

from lumen.db import Product, Sale, StockLevel, make_session_factory
from lumen.llm import LLMResult

AS_OF = date(2016, 5, 22)


@pytest.fixture()
def Session(tmp_path):
    factory = make_session_factory(f"sqlite:///{tmp_path / 'test.db'}")
    with factory() as s:
        # A: sells 2 units every day, 10 in stock -> 5 days of cover
        # B: sells 1 unit every other day, 40 in stock
        # C: never sold, 3 in stock
        s.add_all(
            [
                Product(id="FOODS_1_001", category="FOODS", name="Lait entier 1L", price=2.5),
                Product(id="HOBBIES_1_002", category="HOBBIES", name="Ballon de football", price=9.99),
                Product(id="HOUSEHOLD_1_003", category="HOUSEHOLD", name="Lait de toilette", price=4.0),
            ]
        )
        for i in range(365):
            day = AS_OF - timedelta(days=i)
            s.add(Sale(product_id="FOODS_1_001", day=day, units=2))
            if i % 2 == 0:
                s.add(Sale(product_id="HOBBIES_1_002", day=day, units=1))
        s.add_all(
            [
                StockLevel(product_id="FOODS_1_001", on_hand=10, as_of=AS_OF),
                StockLevel(product_id="HOBBIES_1_002", on_hand=40, as_of=AS_OF),
                StockLevel(product_id="HOUSEHOLD_1_003", on_hand=3, as_of=AS_OF),
            ]
        )
        s.commit()
    return factory


class ScriptedChat:
    """Returns canned replies in order, or computes them with a function of the messages."""

    def __init__(self, replies: list[str | Callable[[list[dict]], str]]):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def __call__(self, messages, *, model, json_mode=False, metadata=None):
        self.calls.append({"messages": messages, "model": model, "json_mode": json_mode, "metadata": metadata})
        reply = self.replies.pop(0)
        text = reply(messages) if callable(reply) else reply
        return LLMResult(text=text, latency_s=0.01, cost_usd=0.0)


@pytest.fixture()
def scripted():
    return ScriptedChat
