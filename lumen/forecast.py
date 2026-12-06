"""Daily demand-rate forecasts for intermittent retail sales.

Each method returns one number per product: the expected units sold per day
over the next horizon. That rate is all the copilot needs (days of cover,
reorder quantity), so we forecast a flat rate instead of a daily path.

Methods: naive (last 7 days mean), moving average (last 28 days), Croston,
SBA (Syntetos-Boylan approximation) and TSB (Teunter-Syntetos-Babai).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

ALPHA = 0.1
BETA = 0.1


def naive7(y: np.ndarray) -> float:
    return float(y[-7:].mean())


def moving_average28(y: np.ndarray) -> float:
    return float(y[-28:].mean())


def _croston_parts(y: np.ndarray, alpha: float = ALPHA) -> tuple[float, float]:
    """Smoothed non-zero demand size z and inter-demand interval p."""
    nz = np.flatnonzero(y)
    if len(nz) == 0:
        return 0.0, 1.0
    z = float(y[nz[0]])
    p = float(nz[0] + 1)
    last = nz[0]
    for i in nz[1:]:
        z = alpha * y[i] + (1 - alpha) * z
        p = alpha * (i - last) + (1 - alpha) * p
        last = i
    return z, p


def croston(y: np.ndarray) -> float:
    z, p = _croston_parts(y)
    return z / p


def sba(y: np.ndarray) -> float:
    z, p = _croston_parts(y)
    return (1 - ALPHA / 2) * z / p


def tsb(y: np.ndarray, alpha: float = ALPHA, beta: float = BETA) -> float:
    """TSB updates the demand probability every day, so it decays after a run of zeros."""
    nz = np.flatnonzero(y)
    if len(nz) == 0:
        return 0.0
    prob = 1.0 / (nz[0] + 1)
    size = float(y[nz[0]])
    for t in range(nz[0] + 1, len(y)):
        occurred = y[t] > 0
        prob = beta * occurred + (1 - beta) * prob
        if occurred:
            size = alpha * y[t] + (1 - alpha) * size
    return prob * size


METHODS: dict[str, Callable[[np.ndarray], float]] = {
    "naive_7d": naive7,
    "moving_avg_28d": moving_average28,
    "croston": croston,
    "sba": sba,
    "tsb": tsb,
}

# Chosen from the backtest in results/forecast_backtest.md (lowest WAPE).
DEFAULT_METHOD = "tsb"


def forecast_rate(y: np.ndarray, method: str = DEFAULT_METHOD) -> float:
    return max(0.0, METHODS[method](np.asarray(y, dtype=float)))
