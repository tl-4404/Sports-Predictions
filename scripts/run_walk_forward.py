"""Evaluate the market-blind model on pregame JSON Lines and time-stamped outcomes."""
import argparse
from collections import defaultdict
from dataclasses import asdict
from decimal import Decimal
import json

from scheduler import make_engine
from shared.backtesting.runner import EvaluationRow, walk_forward
from shared.forecasting.engine import ForecastEngine
from shared.forecasting.matchup import Matchup, QualitativeContext, TeamProfile, iso_datetime


def load_rows(path):
    with open(path, encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            game = dict(row.pop("matchup"))
            context = QualitativeContext(**{key: tuple(values)
                                          for key, values in row.pop("context", {}).items()})
            for field in ("as_of", "starts_at"):
                game[field] = iso_datetime(game[field])
            for field in ("home_profile", "away_profile"):
                game[field] = TeamProfile(**game.get(field, {}))
            for field in ("slate_at", "quote_at", "finalized_at", "closing_observed_at"):
                if row.get(field) is not None:
                    row[field] = iso_datetime(row[field])
            for field in ("home_ask", "away_ask", "closing_fair_home"):
                if row.get(field) is not None:
                    row[field] = Decimal(str(row[field]))
            yield EvaluationRow(Matchup(**game), context, **row)


class RecalibratedModel:
    version = "walk-forward-v1"

    def __init__(self, base, history):
        self.base = base
        self.residuals = defaultdict(list)
        for row in history:
            self.residuals[row.matchup.sport].append(row.home_won - base.predict(row.matchup))

    def predict(self, matchup):
        residuals = self.residuals[matchup.sport]
        # Shrink observed bias toward zero until the sport has enough graded games.
        correction = sum(residuals) / (len(residuals) + 100)
        return min(1.0, max(0.0, self.base.predict(matchup) + correction))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", help="Pregame matchup observations and results in JSON Lines")
    parser.add_argument("--sims", type=int, default=10000)
    args = parser.parse_args()
    base = make_engine(offline=True)

    def fit(history):
        forecast = ForecastEngine(base.simulators, RecalibratedModel(base.model, history), base.judge)
        return lambda matchup, context: forecast.predict(matchup, context, n_sims=args.sims)

    print(json.dumps(asdict(walk_forward(load_rows(args.events), fit)), indent=2))


if __name__ == "__main__":
    main()
