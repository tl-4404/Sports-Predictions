"""Price strikeouts, outs and earned runs from pregame Statcast feature rows."""
import argparse
from dataclasses import dataclass
import json

import numpy as np

from mlb.models.prediction.simulator import (
    build_matchup_probs, odds_ratio, prob_over, simulate_plate_appearances,
)


@dataclass(frozen=True)
class PitcherSamples:
    strikeouts: np.ndarray
    outs: np.ndarray
    earned_runs: np.ndarray
    pitches: np.ndarray

    def price(self, market, line):
        if not np.isfinite(line):
            raise ValueError("A finite prop line is required")
        samples = {"strikeouts": self.strikeouts, "outs": self.outs,
                   "earned_runs": self.earned_runs}[market]
        over, under, push = prob_over(samples, line)
        return {"over_given_action": over, "under_given_action": under, "push": push,
                "mean": float(samples.mean())}


def simulate_pitcher_props(features, n_sims=1000, *, seed=None):
    lineup, splits = features["lineup"], features["pitcher_splits"]
    if len(lineup) != 9 or len(splits) != 9:
        raise ValueError("Expected nine ordered lineup slots and matchup splits")
    temperature = features["temperature_f"]
    wind = features["wind_mph"] * np.cos(np.deg2rad(features["wind_angle_deg"]))
    weather = 1.0 if features["roof_closed"] else 1 + .003 * (temperature - 72) + .012 * wind
    hr_factor = np.clip(features["park_factor"] * weather, .60, 1.60)
    probabilities = []
    for batter, pitcher, whiff, chase in zip(
        lineup, splits, features["matchup_whiff"], features["matchup_chase"], strict=True,
    ):
        arsenal = np.clip(1 + 1.4 * (whiff - .24) + .6 * (chase - .29), .7, 1.3)
        k, bb, hit, out = build_matchup_probs(pitcher, [batter], k_arsenal=arsenal)[0]
        # Use K/BB/H and historical ISO/wOBA for the order's projected PA profile.
        contact_factor = np.clip(1 + (batter["woba"] - .315), .85, 1.15)
        adjusted_hit = float(np.clip(hit * contact_factor, 0, hit + .8 * out))
        hr = odds_ratio(pitcher["hr"], batter["hr"], .031) * hr_factor
        hr *= np.clip(1 + (batter["iso"] - .155), .8, 1.2)
        hr = min(hr, adjusted_hit * .75)
        probabilities.append((k, bb, adjusted_hit - hr, hr, 1 - k - bb - adjusted_hit))
    rest = max(0, 4 - features["rest_days"])
    fatigue = features["fatigue_decay"] + .025 * rest
    # Full recent workloads are correlated with both leash and cumulative fatigue.
    fatigue += .01 * max(0, features["recent_innings"] - 28)
    return PitcherSamples(*simulate_plate_appearances(
        probabilities, features["recent_pitch_counts"], fatigue=fatigue, n_sims=n_sims, seed=seed,
    ))


def main():
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", help="Pregame Statcast features Parquet")
    parser.add_argument("market", choices=["strikeouts", "outs", "earned_runs"])
    parser.add_argument("line", type=float)
    parser.add_argument("--sims", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    for batch in pq.ParquetFile(args.features).iter_batches(batch_size=128):
        for features in batch.to_pylist():
            samples = simulate_pitcher_props(features, args.sims, seed=args.seed)
            print(json.dumps({"game_pk": features["game_pk"], "pitcher": features["pitcher"],
                              **samples.price(args.market, args.line)}))


if __name__ == "__main__":
    main()
