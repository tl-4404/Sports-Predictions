"""Run the quantitative forecast and market-blind judge on one matchup."""
from dataclasses import dataclass
from hashlib import sha256
import math
from typing import Callable

from shared.forecasting.judge import BoundedJudge, Judgment
from shared.forecasting.matchup import Matchup, QualitativeContext
from shared.forecasting.neural import WinModel


@dataclass(frozen=True)
class Forecast:
    neural_home: float
    simulated_home: float
    quantitative_home: float
    judged_home: float
    judge: Judgment
    model_version: str


class ForecastEngine:
    def __init__(self, simulators: dict[str, Callable], model: WinModel, judge: BoundedJudge):
        self.simulators, self.model, self.judge = simulators, model, judge

    def predict(self, matchup: Matchup, context=QualitativeContext(), *, n_sims=10000):
        seed = int.from_bytes(sha256(f"{matchup.sport}/{matchup.event_id}".encode()).digest()[:8])
        simulated = self.simulators[matchup.sport](matchup, n_sims=n_sims, seed=seed)
        neural = self.model.predict(matchup)
        if not all(math.isfinite(p) and 0 <= p <= 1 for p in (simulated, neural)):
            raise ValueError("Quantitative lanes must each return a probability")
        quantitative = .75 * simulated + .25 * neural
        judge = self.judge.audit(matchup, context, quantitative)
        judged = max(0., min(1., quantitative + judge.adjustment))
        return Forecast(neural, simulated, quantitative, judged, judge, f"dual-v1/{self.model.version}")
