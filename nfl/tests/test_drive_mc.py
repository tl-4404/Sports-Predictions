"""Discrete support, game clock transitions and push semantics."""
import numpy as np
import pytest

from nfl.models.prediction.daily import blend_probabilities
from nfl.models.simulation.drive_mc import SimulationResult, matchup_samples, simulate_game


def test_reproducible_integer_scores_and_global_rng_isolation():
    samples = [[0, 0, 90], [3, 0, 180], [7, 0, 250], [0, 2, 120], [0, 7, 30]]
    np.random.seed(19)
    before = np.random.get_state()
    first = simulate_game(samples, samples, n_sims=2000, seed=83)
    second = simulate_game(samples, samples, n_sims=2000, seed=83)
    np.testing.assert_array_equal(first.home_scores, second.home_scores)
    np.testing.assert_array_equal(first.away_scores, second.away_scores)
    np.testing.assert_array_equal(before[1], np.random.get_state()[1])
    assert first.home_scores.dtype.kind in "iu"
    assert (first.home_scores >= 0).all() and (first.away_scores >= 0).all()


def test_halftime_reset_and_unfinished_drive():
    result = simulate_game([[7, 0, 1000]], [[7, 0, 1000]], n_sims=100, seed=1)
    assert (result.home_scores == 7).all() and (result.away_scores == 7).all()
    unfinished = simulate_game([[8, 0, 1801]], [[8, 0, 1801]], n_sims=100, seed=1)
    assert (unfinished.totals == 0).all()
    complete = simulate_game([[8, 0, 1800]], [[8, 0, 1800]], n_sims=100, seed=1)
    assert (complete.home_scores == 8).all() and (complete.away_scores == 8).all()


def test_defensive_scores_go_to_other_team():
    result = simulate_game([[0, 2, 1800]], [[0, 7, 1800]], n_sims=100, seed=1)
    assert (result.home_scores == 7).all() and (result.away_scores == 2).all()


def test_overtime_both_opening_possessions_and_clock_expiry():
    # Both teams score seven each regulation half. OT gets one TD each, then a
    # winning third-possession TD without a PAT: 20-14 or 14-20.
    result = simulate_game([[7, 0, 200]], [[7, 0, 200]], half_seconds=200, n_sims=500, seed=7)
    assert (np.abs(result.margins) == 6).all()
    assert (result.totals == 34).all()
    regulation = simulate_game([[7, 0, 200]], [[7, 0, 200]], half_seconds=200,
                               overtime_seconds=0, n_sims=500, seed=7)
    assert (regulation.margins == 0).all() and (regulation.totals == 14).all()


def test_overtime_defensive_score_ends_first_possession():
    result = simulate_game([[0, 2, 200]], [[0, 2, 200]], half_seconds=200, n_sims=500, seed=7)
    assert (np.abs(result.margins) == 2).all() and (result.totals == 6).all()


def test_key_number_mass_without_gaussian_smoothing():
    # Controlled two-drive game: exact atoms at 3 and 7, no mass at 2/6/8.
    samples = [[0, 0, 1800], [3, 0, 1800], [7, 0, 1800]]
    result = simulate_game(samples, samples, n_sims=100000, seed=81)
    for number in (3, 7):
        assert abs(np.mean(result.margins == number) - 1 / 9) < 0.005
    assert not np.isin(result.margins, [2, 6, 8]).any()


def test_spread_sign_totals_ties_and_pushes():
    result = SimulationResult(np.array([24, 20, 17]), np.array([21, 20, 24]))
    assert result.probabilities("spreads", -3) == {"win": 0, "loss": 2 / 3, "push": 1 / 3}
    assert result.probabilities("spreads", 7) == {"win": 2 / 3, "loss": 0, "push": 1 / 3}
    assert result.probabilities("totals", 41) == {"win": 1 / 3, "loss": 1 / 3, "push": 1 / 3}
    assert result.probabilities("h2h") == {"win": 1 / 3, "loss": 1 / 3, "push": 1 / 3}
    assert result.probabilities("totals", 41.5)["push"] == 0


def test_key_number_peaks_survive_a_full_game_of_drives():
    samples = [[0, 0, 150]] * 10 + [[3, 0, 180]] * 3 + [[7, 0, 210]] * 4
    result = simulate_game(samples, samples, n_sims=100000, seed=31)
    mass = {n: np.mean(result.margins == n) for n in (2, 3, 4, 6, 7, 8)}
    assert mass[3] > max(mass[2], mass[4])
    assert mass[7] > max(mass[6], mass[8])


def test_blending_preserves_push_and_handles_all_push():
    masses = {"win": 0.4, "loss": 0.4, "push": 0.2}
    assert blend_probabilities(masses, 0.75, market_weight=1) == {
        "conditional_win": 0.75, "win": pytest.approx(0.6), "loss": 0.2, "push": 0.2}
    assert blend_probabilities(masses, 0.75, market_weight=0)["win"] == 0.4
    assert blend_probabilities({"win": 0, "loss": 0, "push": 1}, 0.6) == {
        "conditional_win": 0.6, "win": 0, "loss": 0, "push": 1}


def test_matchup_shrinkage_and_unknown_team_fallback():
    metrics = {"league": [[0, 0, 200]], "teams": {
        "BUF": {"offense": [[7, 0, 200]]}, "NYJ": {"defense": [[3, 0, 200]]}}}
    samples, weights = matchup_samples(metrics, "BUF", "NYJ", prior_drives=1)
    assert weights.sum() == 1 and np.dot(samples[:, 0], weights) == 2.5
    samples, weights = matchup_samples(metrics, "UNKNOWN", "UNKNOWN")
    assert np.dot(samples[:, 0], weights) == 0


@pytest.mark.parametrize("samples", [[], [[7, 0, 0]], [[7, 0, -1]], [[float("nan"), 0, 3]],
                                     [[7.1, 0, 5]], [[9, 0, 3]], [[1, 0, 3]], [[0, 0]]])
def test_bad_samples_fail(samples):
    with pytest.raises(ValueError):
        simulate_game(samples, [[0, 0, 2]], n_sims=10)


@pytest.mark.parametrize("kwargs", [{"n_sims": 0}, {"n_sims": True}, {"half_seconds": 0},
                                    {"home_weights": [float("nan")]}, {"home_weights": [0.5]}])
def test_bad_simulation_parameters_fail(kwargs):
    with pytest.raises(ValueError):
        simulate_game([[0, 0, 200]], [[0, 0, 200]], **kwargs)
