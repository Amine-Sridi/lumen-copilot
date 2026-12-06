import numpy as np
import pytest

from eval.kappa import cohen_kappa
from lumen.checker import extract_numbers, product_ids, unsupported_numbers
from lumen.forecast import croston, forecast_rate, moving_average28, sba, tsb


def test_constant_demand_gives_its_rate():
    y = np.full(100, 3.0)
    for fn in (croston, tsb, moving_average28):
        assert fn(y) == pytest.approx(3.0)
    assert sba(y) == pytest.approx(3.0 * 0.95)


def test_intermittent_demand_rate():
    y = np.zeros(100)
    y[::4] = 4  # 4 units every 4 days = 1 per day
    assert croston(y) == pytest.approx(1.0, rel=0.1)  # interval estimate still warming up
    assert tsb(y) == pytest.approx(1.0, rel=0.2)


def test_tsb_decays_after_demand_stops_but_croston_does_not():
    y = np.concatenate([np.full(60, 2.0), np.zeros(60)])
    assert tsb(y) < 0.05
    assert croston(y) == pytest.approx(2.0)


def test_no_sales_gives_zero():
    assert forecast_rate(np.zeros(30)) == 0.0


def test_extract_numbers_handles_french_formats_and_ignores_product_codes():
    text = "Il reste 1 234 unités de FOODS_3_090, soit 4,5 jours (taux 0.27)."
    assert extract_numbers(text) == [1234.0, 4.5, 0.27]
    assert product_ids(text) == {"FOODS_3_090"}


def test_unsupported_numbers_accepts_rounding_and_question_numbers():
    result = {"on_hand": 10, "days_of_cover": 4.7, "as_of": "2016-05-22"}
    assert unsupported_numbers("10 unités, environ 5 jours.", result) == []
    assert unsupported_numbers("Pour tenir 14 jours il faut 10 unités.", result, "tenir 14 jours ?") == []
    assert unsupported_numbers("Il reste 12 unités.", result) == [12.0]


def test_cohen_kappa():
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert cohen_kappa([1, 0, 1, 0], [1, 1, 0, 0]) == pytest.approx(0.0)
