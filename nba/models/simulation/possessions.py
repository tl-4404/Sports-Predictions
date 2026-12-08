"""Possession-by-possession NBA Monte Carlo, vectorized over games."""
from dataclasses import dataclass
import numpy as np

from shared.forecasting.matchup import Matchup


@dataclass(frozen=True)
class GameState:
    seconds: float = 48 * 60
    home_score: int = 0
    away_score: int = 0
    home_ball: bool | None = None


@dataclass(frozen=True)
class ScoreSamples:
    home_score: np.ndarray
    away_score: np.ndarray
    overtimes: np.ndarray
    intentional_fouls: np.ndarray
    turnovers: np.ndarray
    offensive_rebounds: np.ndarray

    @property
    def home_win_probability(self):
        return float(np.mean(self.home_score > self.away_score))


def simulate_matchup(matchup: Matchup, n_sims=10000, *, seed=None, state=GameState()):
    if (matchup.sport != "NBA" or n_sims < 1 or not 0 <= state.seconds <= 48 * 60
            or min(state.home_score, state.away_score) < 0):
        raise ValueError("Expected NBA matchup, at least one simulation, and a valid game state")
    rng = np.random.default_rng(seed)
    home = np.full(n_sims, state.home_score, dtype=np.int32)
    away = np.full(n_sims, state.away_score, dtype=np.int32)
    clock = np.full(n_sims, state.seconds, dtype=float)
    ball = (rng.random(n_sims) < .5 if state.home_ball is None
            else np.full(n_sims, state.home_ball, dtype=bool))
    ots, fouls, turnovers, rebounds = (np.zeros(n_sims, dtype=np.int32) for _ in range(4))
    h, a = matchup.home_profile, matchup.away_profile
    efficiency = (np.sqrt(h.offense * a.defense) * 1.015,
                  np.sqrt(a.offense * h.defense))
    pace = (h.pace + a.pace) / 2

    while True:
        tied_at_buzzer = (clock <= 0) & (home == away)
        clock[tied_at_buzzer] = 300
        ots[tied_at_buzzer] += 1
        ball[tied_at_buzzer] = rng.random(tied_at_buzzer.sum()) < .5
        active = np.flatnonzero(clock > 0)
        if not active.size:
            break

        offense_home = ball[active]
        remaining = clock[active]
        margin = np.where(offense_home, 1, -1) * (home[active] - away[active])
        draw = rng.random((8, active.size))
        quick = (remaining <= 35) & (margin < 0)
        intentional = (remaining <= 32) & (margin > 0) & (margin <= 8) & (draw[0] < .82)
        # A normal possession takes 6–24 seconds. Short clock entries permit
        # a buzzer attempt but remove putback time after a miss.
        duration = np.clip((6 + 18 * draw[1]) / pace, 4, 24)
        duration = np.where(quick, 3 + 6 * draw[1], duration)
        duration = np.where(intentional, 1 + 2 * draw[1], duration)
        efficiency_now = np.where(offense_home, *efficiency)
        turnover = (draw[2] < .13) & ~intentional
        three = draw[3] < np.where(quick & (margin <= -3), .72, .40)
        shot = (draw[4] < np.clip(np.where(three, .36, .54) * efficiency_now, .17, .82))
        shot &= ~turnover & ~intentional
        offensive_board = (~shot & ~turnover & ~intentional
                           & (remaining > duration) & (draw[5] < .24))
        free_throws = (draw[6] < .78).astype(int) + (draw[7] < .78)
        points = np.where(intentional, free_throws, np.where(shot, 2 + three, 0))
        home[active] += np.where(offense_home, points, 0)
        away[active] += np.where(offense_home, 0, points)
        # On an offensive board keep the ball and simulate the new attempt.
        ball[active] = np.where(offensive_board, offense_home, ~offense_home)
        clock[active] -= duration
        fouls[active] += intentional
        turnovers[active] += turnover
        rebounds[active] += offensive_board

    return ScoreSamples(home, away, ots, fouls, turnovers, rebounds)
