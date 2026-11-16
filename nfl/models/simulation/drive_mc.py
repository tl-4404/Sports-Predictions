"""Vectorized NumPy drive state machine, with integer score support.

Empirical samples preserve the joint distribution of points and elapsed time.
Possession alternates, halftime resets to the other opening receiver, and an
unfinished final drive scores nothing. Regular-season overtime uses a ten-minute
clock and both opening possessions before sudden death (2025 onward).
"""
from dataclasses import dataclass
import math

import numpy as np


def _samples(value):
    array = np.asarray(value, dtype=float)
    if (array.ndim != 2 or array.shape[1] != 3 or not len(array)
            or not np.isfinite(array).all() or (array != np.floor(array)).any()
            or not np.isin(array[:, 0], [0, 2, 3, 6, 7, 8]).all()
            or not np.isin(array[:, 1], [0, 1, 2, 6, 7, 8]).all()
            or (array[:, 2] <= 0).any()):
        raise ValueError("Require nonempty integer [points_for, points_against, seconds] samples")
    return array.astype(np.int64)


def matchup_samples(metrics, offense, defense, *, prior_drives=50.0):
    """Mix offense and opponent's allowed drives, each shrunk toward the league."""
    if not math.isfinite(prior_drives) or prior_drives < 0:
        raise ValueError("prior_drives must be finite and nonnegative")
    league = _samples(metrics["league"])
    arrays, weights = [], []
    for team, side in ((offense, "offense"), (defense, "defense")):
        values = metrics.get("teams", {}).get(team, {}).get(side, [])
        if values:
            array = _samples(values)
            own_weight = len(array) / (len(array) + prior_drives)
            arrays.append(array)
            weights.append(np.full(len(array), 0.5 * own_weight / len(array)))
        else:
            own_weight = 0.0
        arrays.append(league)
        weights.append(np.full(len(league), 0.5 * (1 - own_weight) / len(league)))
    return np.concatenate(arrays), np.concatenate(weights)


@dataclass(frozen=True)
class SimulationResult:
    home_scores: np.ndarray
    away_scores: np.ndarray

    @property
    def margins(self):
        return self.home_scores - self.away_scores

    @property
    def totals(self):
        return self.home_scores + self.away_scores

    def probabilities(self, market, line=None):
        """Return unconditional win/loss/push masses for Home or Over."""
        if market == "h2h":
            values = self.margins
        elif market in ("spreads", "totals") and line is not None and math.isfinite(line):
            values = self.margins + line if market == "spreads" else self.totals - line
        else:
            raise ValueError("Require h2h, spreads with home handicap, or totals with total line")
        return {"win": float(np.mean(values > 0)), "loss": float(np.mean(values < 0)),
                "push": float(np.mean(values == 0))}


def simulate_game(home_samples, away_samples, *, home_weights=None, away_weights=None,
                  n_sims=20000, seed=None, half_seconds=1800, overtime_seconds=600):
    """Simulate a regular-season game with integer scores and a shared clock."""
    if isinstance(n_sims, bool) or not isinstance(n_sims, int) or n_sims <= 0:
        raise ValueError("n_sims must be a positive integer")
    if isinstance(half_seconds, bool) or not isinstance(half_seconds, int) or half_seconds <= 0:
        raise ValueError("half_seconds must be a positive integer")
    if isinstance(overtime_seconds, bool) or not isinstance(overtime_seconds, int) or overtime_seconds < 0:
        raise ValueError("overtime_seconds must be a nonnegative integer")
    samples = [_samples(home_samples), _samples(away_samples)]
    weights = []
    for array, value in zip(samples, (home_weights, away_weights)):
        if value is None:
            weights.append(None)
            continue
        p = np.asarray(value, dtype=float)
        if (p.shape != (len(array),) or not np.isfinite(p).all() or (p < 0).any()
                or not np.isclose(p.sum(), 1.0)):
            raise ValueError("Sample weights must be finite probabilities summing to one")
        weights.append(p / p.sum())
    rng = np.random.default_rng(seed)
    home = np.zeros(n_sims, dtype=np.int64)
    away = np.zeros(n_sims, dtype=np.int64)
    opening_receiver = rng.integers(0, 2, n_sims)
    for half in range(2):
        remaining = np.full(n_sims, half_seconds, dtype=np.int64)
        possession = opening_receiver.copy() if half == 0 else 1 - opening_receiver
        while np.any(remaining > 0):
            # Snapshot active possession before changing either side's state.
            active = remaining > 0
            for side in (0, 1):
                ids = np.flatnonzero(active & (possession == side))
                if not len(ids):
                    continue
                draws = samples[side][rng.choice(len(samples[side]), size=len(ids), p=weights[side])]
                complete = draws[:, 2] <= remaining[ids]
                scoring = ids[complete]
                offense, defense = (home, away) if side == 0 else (away, home)
                offense[scoring] += draws[complete, 0]
                defense[scoring] += draws[complete, 1]
                remaining[ids] = np.maximum(0, remaining[ids] - draws[:, 2])
            possession[active] = 1 - possession[active]
    remaining = np.where(home == away, overtime_seconds, 0).astype(np.int64)
    possession = rng.integers(0, 2, n_sims)
    drives = np.zeros(n_sims, dtype=np.int64)
    while np.any(remaining > 0):
        active = remaining > 0
        for side in (0, 1):
            ids = np.flatnonzero(active & (possession == side))
            if not len(ids):
                continue
            draws = samples[side][rng.choice(len(samples[side]), size=len(ids), p=weights[side])]
            complete = draws[:, 2] <= remaining[ids]
            scoring = ids[complete]
            offense, defense = (home, away) if side == 0 else (away, home)
            points_for = draws[complete, 0].copy()
            points_against = draws[complete, 1].copy()
            # A winning overtime TD ends the game before an unnecessary conversion.
            winning_td = ((drives[scoring] >= 1) & (points_for >= 6)
                          & (offense[scoring] + 6 > defense[scoring] + points_against))
            points_for[winning_td] = 6
            points_against[points_against >= 6] = 6
            offense[scoring] += points_for
            defense[scoring] += points_against
            remaining[ids] = np.maximum(0, remaining[ids] - draws[:, 2])
            drives[scoring] += 1
            defensive_finish = (drives[scoring] == 1) & (points_against > points_for)
            decided = (drives[scoring] >= 2) & (home[scoring] != away[scoring])
            remaining[scoring[defensive_finish | decided]] = 0
        possession[active] = 1 - possession[active]
    return SimulationResult(home, away)
