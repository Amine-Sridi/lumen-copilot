"""Database models (SQLAlchemy 2.0) and session helpers."""

from __future__ import annotations

import os
from datetime import date, datetime, timezone

from sqlalchemy import (
    JSON,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    sessionmaker,
)

DEFAULT_URL = "sqlite:///lumen.db"


class Base(DeclarativeBase):
    pass


class Product(Base):
    __tablename__ = "products"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    category: Mapped[str] = mapped_column(String(32), index=True)
    name: Mapped[str] = mapped_column(String(64), default="")
    price: Mapped[float] = mapped_column(Float)

    sales: Mapped[list[Sale]] = relationship(back_populates="product")
    stock: Mapped[StockLevel | None] = relationship(back_populates="product")


class Sale(Base):
    __tablename__ = "sales"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_id: Mapped[str] = mapped_column(ForeignKey("products.id"), index=True)
    day: Mapped[date] = mapped_column(Date, index=True)
    units: Mapped[int] = mapped_column(Integer)

    product: Mapped[Product] = relationship(back_populates="sales")


class StockLevel(Base):
    """Current on-hand stock per product (one row per product)."""

    __tablename__ = "stock_levels"

    product_id: Mapped[str] = mapped_column(ForeignKey("products.id"), primary_key=True)
    on_hand: Mapped[int] = mapped_column(Integer)
    as_of: Mapped[date] = mapped_column(Date)

    product: Mapped[Product] = relationship(back_populates="stock")


class EvalRun(Base):
    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))
    model: Mapped[str] = mapped_column(String(128))
    variant: Mapped[str] = mapped_column(String(32))
    split: Mapped[str] = mapped_column(String(16))
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)

    scores: Mapped[list[EvalScore]] = relationship(back_populates="run", cascade="all, delete-orphan")


class EvalScore(Base):
    __tablename__ = "eval_scores"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("eval_runs.id"), index=True)
    question_id: Mapped[str] = mapped_column(String(16))
    numbers_correct: Mapped[bool] = mapped_column()
    tool_correct: Mapped[bool | None] = mapped_column(nullable=True)
    valid_json: Mapped[bool | None] = mapped_column(nullable=True)
    abstained: Mapped[bool] = mapped_column(default=False)
    latency_s: Mapped[float] = mapped_column(Float)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    failure_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    answer: Mapped[str] = mapped_column(Text)

    run: Mapped[EvalRun] = relationship(back_populates="scores")


def database_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_URL)


def make_engine(url: str | None = None):
    return create_engine(url or database_url(), future=True)


def make_session_factory(url: str | None = None) -> sessionmaker[Session]:
    engine = make_engine(url)
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)
