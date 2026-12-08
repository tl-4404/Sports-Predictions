"""Vectorized MLB moneyline score model with home walk-offs and extra innings."""
import numpy as np

from shared.forecasting.matchup import Matchup


def simulate_matchup(matchup: Matchup, n_sims=10000, *, seed=None):
    if matchup.sport != "MLB" or n_sims < 1:
        raise ValueError("Expected MLB matchup and at least one simulation")
    rng = np.random.default_rng(seed)
    h, a = matchup.home_profile, matchup.away_profile
    home_rate = (4.55 / 9) * h.offense * a.defense
    away_rate = (4.35 / 9) * a.offense * h.defense
    home = rng.poisson(8 * home_rate, n_sims)
    away = rng.poisson(8 * away_rate, n_sims)
    active = np.arange(n_sims)
    inning = 9
    while active.size:
        extra_runner = .36 if inning > 9 else 0
        away[active] += rng.poisson(away_rate + extra_runner, active.size)
        bottom = active[home[active] <= away[active]]
        runs = rng.poisson(home_rate + extra_runner, bottom.size)
        home[bottom] += np.minimum(runs, away[bottom] - home[bottom] + 1)
        active = active[home[active] == away[active]]
        inning += 1
    return home, away
