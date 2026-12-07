"""Deterministic tools the copilot can call.

Every number the copilot shows to a shopkeeper comes from one of these
functions. They are fixed SQLAlchemy queries plus the demand forecast: the LLM
picks a tool and its arguments, it never writes SQL.
"""

from __future__ import annotations

import math
from datetime import timedelta
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from lumen.catalog import ALIASES
from lumen.db import Product, Sale, StockLevel
from lumen.forecast import forecast_rate
from lumen.products import AmbiguousProduct, ProductNotFound, resolve

HISTORY_DAYS = 365


class ToolError(ValueError):
    pass


class AmbiguousProductError(ToolError):
    """Several products fit the shopkeeper's words: the copilot must ask which one."""

    def __init__(self, query: str, candidates: list[tuple[str, str]]):
        self.query, self.candidates = query, candidates
        super().__init__(f"ambiguous product {query!r}: " + ", ".join(f"{n} ({p})" for p, n in candidates))


# ---------- argument schemas (shown to the LLM, validated with Pydantic) ----------


PRODUCT_DESC = "Product as the shopkeeper says it: its name (e.g. 'harissa', 'lait entier') or its code (FOODS_3_090)"


class GetStockArgs(BaseModel):
    product_id: str = Field(description=PRODUCT_DESC)


class TopSellersArgs(BaseModel):
    days: int = Field(7, ge=1, le=365, description="Look-back window in days")
    n: int = Field(5, ge=1, le=20, description="How many products to return")
    category: Literal["FOODS", "HOUSEHOLD", "HOBBIES"] | None = Field(None, description="Optional category")


class DaysOfCoverArgs(BaseModel):
    product_id: str = Field(description=PRODUCT_DESC)


class AtRiskArgs(BaseModel):
    threshold_days: float = Field(7, gt=0, le=60, description="Flag products with fewer days of stock than this")
    n: int = Field(10, ge=1, le=50)


class ReorderArgs(BaseModel):
    product_id: str = Field(description=PRODUCT_DESC)
    target_days: int = Field(14, ge=1, le=90, description="Days of sales the stock should cover after delivery")
    lead_time_days: int = Field(3, ge=0, le=30, description="Supplier delivery delay in days")


# ---------- helpers ----------


def _as_of(s: Session):
    as_of = s.scalar(select(func.max(StockLevel.as_of)))
    if as_of is None:
        raise ToolError("database is empty: run python -m lumen.seed")
    return as_of


def _product(s: Session, product_id: str) -> Product:
    """Find a product from its code or from the shopkeeper's words."""
    catalog = dict(s.execute(select(Product.id, Product.name)).all())
    aliases = {pid: ALIASES[name] for pid, name in catalog.items() if name in ALIASES}
    try:
        pid = resolve(product_id, catalog, aliases)
    except AmbiguousProduct as e:
        raise AmbiguousProductError(e.query, e.candidates) from e
    except ProductNotFound as e:
        raise ToolError(str(e)) from e
    return s.get(Product, pid)


def _names(s: Session) -> dict[str, str]:
    return dict(s.execute(select(Product.id, Product.name)).all())


def _history(s: Session, product_id: str) -> np.ndarray:
    as_of = _as_of(s)
    start = as_of - timedelta(days=HISTORY_DAYS - 1)
    y = np.zeros(HISTORY_DAYS)
    rows = s.execute(
        select(Sale.day, Sale.units).where(Sale.product_id == product_id, Sale.day >= start, Sale.day <= as_of)
    )
    for day, units in rows:
        y[(day - start).days] = units
    return y


def _rate(s: Session, product_id: str) -> float:
    return float(round(forecast_rate(_history(s, product_id)), 2))


def _cover(on_hand: int, rate: float) -> float | None:
    return None if rate <= 0 else float(round(on_hand / rate, 1))


# ---------- tools ----------


def get_stock(s: Session, args: GetStockArgs) -> dict[str, Any]:
    p = _product(s, args.product_id)
    return {
        "product_id": p.id,
        "name": p.name,
        "category": p.category,
        "on_hand": p.stock.on_hand,
        "unit_price_usd": round(p.price, 2),
        "as_of": str(p.stock.as_of),
    }


def top_sellers(s: Session, args: TopSellersArgs) -> dict[str, Any]:
    as_of = _as_of(s)
    start = as_of - timedelta(days=args.days - 1)
    q = (
        select(Sale.product_id, func.sum(Sale.units).label("units"))
        .join(Product)
        .where(Sale.day >= start, Sale.day <= as_of)
        .group_by(Sale.product_id)
        .order_by(func.sum(Sale.units).desc(), Sale.product_id)
        .limit(args.n)
    )
    if args.category:
        q = q.where(Product.category == args.category)
    names = _names(s)
    items = [{"product_id": pid, "name": names[pid], "units_sold": int(u)} for pid, u in s.execute(q)]
    return {"days": args.days, "category": args.category, "as_of": str(as_of), "items": items}


def days_of_cover(s: Session, args: DaysOfCoverArgs) -> dict[str, Any]:
    p = _product(s, args.product_id)
    rate = _rate(s, p.id)
    return {
        "product_id": p.id,
        "name": p.name,
        "on_hand": p.stock.on_hand,
        "forecast_units_per_day": rate,
        "days_of_cover": _cover(p.stock.on_hand, rate),
    }


def at_risk_products(s: Session, args: AtRiskArgs) -> dict[str, Any]:
    rows = []
    for p in s.scalars(select(Product).order_by(Product.id)):
        rate = _rate(s, p.id)
        cover = _cover(p.stock.on_hand, rate)
        if cover is not None and cover < args.threshold_days:
            rows.append({"product_id": p.id, "name": p.name, "on_hand": p.stock.on_hand, "days_of_cover": cover})
    rows.sort(key=lambda r: (r["days_of_cover"], r["product_id"]))
    return {"threshold_days": args.threshold_days, "count": len(rows), "items": rows[: args.n]}


def reorder_suggestion(s: Session, args: ReorderArgs) -> dict[str, Any]:
    p = _product(s, args.product_id)
    rate = _rate(s, p.id)
    needed = rate * (args.target_days + args.lead_time_days) - p.stock.on_hand
    return {
        "product_id": p.id,
        "name": p.name,
        "on_hand": p.stock.on_hand,
        "forecast_units_per_day": rate,
        "target_days": args.target_days,
        "lead_time_days": args.lead_time_days,
        "order_quantity": max(0, math.ceil(needed)),
    }


TOOLS: dict[str, tuple[type[BaseModel], Any, str]] = {
    "get_stock": (GetStockArgs, get_stock, "Current stock and price of one product."),
    "top_sellers": (TopSellersArgs, top_sellers, "Best-selling products by units over the last N days."),
    "days_of_cover": (DaysOfCoverArgs, days_of_cover, "How many days the current stock of one product will last."),
    "at_risk_products": (AtRiskArgs, at_risk_products, "Products that will run out within a number of days."),
    "reorder_suggestion": (ReorderArgs, reorder_suggestion, "How many units of one product to order now."),
}


def run_tool(s: Session, name: str, raw_args: dict[str, Any]) -> dict[str, Any]:
    if name not in TOOLS:
        raise ToolError(f"unknown tool {name!r}")
    schema, fn, _ = TOOLS[name]
    return fn(s, schema.model_validate(raw_args))


def _strip_titles(schema: Any) -> Any:
    if isinstance(schema, dict):
        return {k: _strip_titles(v) for k, v in schema.items() if k != "title"}
    if isinstance(schema, list):
        return [_strip_titles(v) for v in schema]
    return schema


def tool_catalog() -> list[dict[str, Any]]:
    """Tool descriptions and JSON schemas for the router prompt (titles dropped to save tokens)."""
    return [
        {"name": name, "description": desc, "parameters": _strip_titles(schema.model_json_schema())}
        for name, (schema, _, desc) in TOOLS.items()
    ]
