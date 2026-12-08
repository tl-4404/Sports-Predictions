"""Chronological walk-forward evaluation of timestamped matchup slates."""
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from itertools import groupby
import math
from statistics import fmean
from typing import Callable

from shared.betting.scanner import price_opportunity
from shared.forecasting.engine import Forecast
from shared.forecasting.matchup import Matchup, QualitativeContext


@dataclass(frozen=True)
class EvaluationRow:
    matchup: Matchup
    context: QualitativeContext
    slate_at: datetime
    quote_at: datetime
    home_ask: Decimal | None
    away_ask: Decimal | None
    home_won: bool
    finalized_at: datetime
    closing_fair_home: Decimal | None = None
    closing_observed_at: datetime | None = None

    def __post_init__(self):
        timestamps = (self.slate_at, self.quote_at, self.finalized_at, self.closing_observed_at)
        if any(value is not None and value.utcoffset() is None for value in timestamps):
            raise ValueError("Timestamp offsets are required")
        if not (self.matchup.as_of < self.slate_at <= self.matchup.starts_at < self.finalized_at
                and self.quote_at < self.slate_at and type(self.home_won) is bool):
            raise ValueError("Forecast inputs and entry quotes must precede the slate and results must postdate play")
        if ((self.closing_fair_home is None) != (self.closing_observed_at is None)
                or (self.closing_observed_at is not None
                    and not self.quote_at <= self.closing_observed_at < self.matchup.starts_at)
                or (self.closing_fair_home is not None and not 0 <= self.closing_fair_home <= 1)):
            raise ValueError("A closing probability needs a pregame, post-entry timestamp")
        if any(ask is not None and not 0 < ask < 1 for ask in (self.home_ask, self.away_ask)):
            raise ValueError("Executable asks must be strictly between zero and one")


@dataclass(frozen=True)
class CompletedMatchup:
    matchup: Matchup
    home_won: bool
    finalized_at: datetime


@dataclass(frozen=True)
class BacktestMetrics:
    forecasts: int
    bets: int
    closing_lines: int
    brier_score: float
    log_loss: float
    roi: float | None
    average_clv: float | None
    pnl_units: float


def walk_forward(rows, fit: Callable, *, minimum_edge=Decimal(".03")):
    """Fit only on already-final results from earlier slates, then price held-out forecasts.

    fit(history) returns a callable accepting only a Matchup and QualitativeContext.
    An ungraded earlier game never enters history, even if its prediction was made.
    """
    ordered = sorted(rows, key=lambda row: row.slate_at)
    if not ordered:
        raise ValueError("A backtest needs at least one matchup")
    identities = {(row.matchup.sport, row.matchup.event_id) for row in ordered}
    if len(identities) != len(ordered):
        raise ValueError("Each matchup must appear once")

    finalized = sorted(ordered, key=lambda row: row.finalized_at)
    index = bets = 0
    pnl = total_risk = Decimal(0)
    brier, log_losses, clv, history = [], [], [], []
    for cutoff, slate in groupby(ordered, key=lambda row: row.slate_at):
        while index < len(finalized) and finalized[index].finalized_at < cutoff:
            row = finalized[index]
            history.append(CompletedMatchup(row.matchup, row.home_won, row.finalized_at))
            index += 1
        predict = fit(tuple(history))
        for row in slate:
            forecast: Forecast = predict(row.matchup, row.context)
            probability = forecast.judged_home
            if not 0 <= probability <= 1:
                raise ValueError("Forecaster returned an invalid probability")
            brier.append((probability - row.home_won) ** 2)
            p = probability if row.home_won else 1 - probability
            log_losses.append(-math.log(max(1e-15, p)))
            for home, ask in ((True, row.home_ask), (False, row.away_ask)):
                if ask is None:
                    continue
                opportunity = price_opportunity(forecast, home=home, market_ask=ask,
                                                minimum_edge=minimum_edge)
                stake = opportunity.kelly_fraction
                if not stake:
                    continue
                bets += 1
                total_risk += stake
                pnl += stake / ask - stake if row.home_won == home else -stake
                if row.closing_fair_home is not None:
                    fair = row.closing_fair_home if home else 1 - row.closing_fair_home
                    clv.append(fair - ask)
    return BacktestMetrics(len(ordered), bets, len(clv), fmean(brier), fmean(log_losses),
                           float(pnl / total_risk) if total_risk else None,
                           fmean(clv) if clv else None, float(pnl))
