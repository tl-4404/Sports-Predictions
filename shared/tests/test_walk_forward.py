from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from shared.backtesting.runner import EvaluationRow, walk_forward
from shared.forecasting.engine import Forecast
from shared.forecasting.judge import Judgment
from shared.forecasting.matchup import Matchup, QualitativeContext


T = datetime(2026, 6, 10, tzinfo=timezone.utc)


def _row(event, cutoff, outcome, finalized):
    starts = cutoff + timedelta(hours=4)
    return EvaluationRow(
        Matchup("NBA", event, starts, cutoff - timedelta(hours=1), "A", "B"),
        QualitativeContext(), cutoff, cutoff - timedelta(minutes=1),
        Decimal(".50"), None, outcome, finalized, Decimal(".55"), starts - timedelta(minutes=1),
    )


def test_walk_forward_is_strict_about_finalization_cutoff_and_slate():
    early = _row("early", T, True, T + timedelta(hours=7))
    same_slate = _row("same-slate", T, False, T + timedelta(days=1))
    next_slate = _row("next-slate", T + timedelta(days=1), True, T + timedelta(days=1, hours=7))
    observed = []

    def fit(history):
        observed.append([row.matchup.event_id for row in history])
        return lambda _m, _context: Forecast(.60, .60, .60, .60, Judgment("KEEP", 0., "test", "stub"), "test")

    metrics = walk_forward([next_slate, same_slate, early], fit)
    assert observed == [[], ["early"]]
    assert metrics.forecasts == metrics.bets == metrics.closing_lines == 3
    assert metrics.average_clv == pytest.approx(.05)
    assert metrics.brier_score == pytest.approx((.4**2 + .6**2 + .4**2) / 3)
    assert metrics.log_loss > 0
    assert metrics.roi == pytest.approx(1 / 3)
    assert metrics.pnl_units == pytest.approx(.02)


def test_backtest_rejects_future_inputs_and_close():
    row = _row("a", T, True, T + timedelta(hours=7))
    with pytest.raises(ValueError, match="precede"):
        replace(row, quote_at=T)
    with pytest.raises(ValueError, match="closing probability"):
        replace(row, closing_observed_at=row.matchup.starts_at)
