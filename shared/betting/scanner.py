"""Compare a bounded model probability to an executable one-dollar contract ask."""
from dataclasses import dataclass
from decimal import Decimal

from shared.forecasting.engine import Forecast


@dataclass(frozen=True)
class Opportunity:
    model_prob: Decimal
    market_ask: Decimal
    edge: Decimal
    kelly_fraction: Decimal

    @property
    def is_positive_ev(self):
        return self.kelly_fraction > 0


def price_opportunity(forecast: Forecast, *, home: bool, market_ask: Decimal,
                      minimum_edge=Decimal(".03"), kelly_multiplier=Decimal(".25"),
                      kelly_cap=Decimal(".02")):
    if (not 0 < market_ask < 1 or not 0 <= minimum_edge < 1
            or not 0 <= kelly_multiplier <= 1 or not 0 <= kelly_cap <= 1):
        raise ValueError("Invalid quote or staking policy")
    probability = Decimal(str(forecast.judged_home))
    if not home:
        probability = 1 - probability
    edge = probability - market_ask
    stake = Decimal(0)
    if forecast.judge.decision != "PASS" and edge > 0 and edge >= minimum_edge:
        stake = min(kelly_cap, kelly_multiplier * edge / (1 - market_ask))
    return Opportunity(probability, market_ask, edge, stake)
