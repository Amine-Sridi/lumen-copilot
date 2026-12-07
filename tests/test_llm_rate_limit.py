from types import SimpleNamespace

import litellm
import pytest

from lumen import llm


def test_retry_after_parsing():
    assert llm._retry_after_seconds("Please try again in 27.4725s. Need more") == pytest.approx(27.4725)
    assert llm._retry_after_seconds("try again in 1m2.5s") == pytest.approx(62.5)
    assert llm._retry_after_seconds("try again in 350ms") == pytest.approx(0.35)
    assert llm._retry_after_seconds("no hint") == 20.0
    assert llm._retry_after_seconds("try again in 1h2m3s") == pytest.approx(3723)
    assert llm._retry_after_seconds("try again in 14m") == pytest.approx(840)


def test_rate_limit_waits_then_succeeds(monkeypatch):
    calls, sleeps = [], []

    def fake_completion(**kwargs):
        calls.append(kwargs)
        if len(calls) < 3:
            raise litellm.RateLimitError("Please try again in 2s.", llm_provider="groq", model="m")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    r = llm.litellm_chat([{"role": "user", "content": "x"}], model="groq/openai/gpt-oss-20b")
    assert r.text == "ok" and len(calls) == 3 and sleeps == [3.0, 3.0]
    assert calls[0]["reasoning_effort"] == "low"


def test_daily_limit_stops_immediately(monkeypatch):
    def fake_completion(**kwargs):
        raise litellm.RateLimitError(
            "Rate limit reached on tokens per day (TPD): Limit 200000. Please try again in 1h2m.",
            llm_provider="groq",
            model="m",
        )

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(llm.time, "sleep", lambda s: pytest.fail("must not wait on a daily limit"))
    with pytest.raises(llm.DailyLimitReached, match="about 62 min"):
        llm.litellm_chat([{"role": "user", "content": "x"}], model="groq/openai/gpt-oss-20b")
