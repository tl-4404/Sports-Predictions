"""Plate-appearance-level Monte Carlo simulator for starting pitcher props.

The Bat-X-style core: instead of regressing to a point estimate, simulate the
game one plate appearance at a time and read P(over line) straight off the
resulting distribution of strikeouts and outs.

Per PA, the outcome is one of: K, WALK (incl. HBP), HIT, OUT_IN_PLAY.
Each per-PA probability blends the pitcher's rate with the batter's rate via
the standard odds-ratio (log5) method against the league baseline, then the
K probability is scaled by park and umpire factors.

The starter leaves via a stochastic hook model centered on recent workload.
Pitcher-created traffic raises the removal hazard; efficient performance lowers
it. Defensive errors consume pitches without being charged as poor pitcher
performance. Pitches per PA are sampled per outcome, while team fielding
artifacts drive double-play and error probabilities.

Hits other than home runs advance existing runners one base. Earned runs
exclude error-created runners and use a virtual third out to end eligibility.
The inning model does not simulate the bullpen or score after the hook.
"""
import os

import numpy as np

MODEL_VERSION = "mc_pa_v2_artifacts_hook"
LEAGUE = {"k": 0.223, "bb": 0.085, "hit": 0.212}

# mean pitches per PA by outcome (Statcast-era averages)
PITCHES_PER_PA = np.array([4.8, 5.5, 3.5, 3.5, 3.6])  # K, BB, H, HR, out
PITCH_SD = 1.4          # per-PA noise
DP_PROB = 0.11          # P(double play | ball in play out, runner on 1st, <2 outs)
MAX_OUTS = 27
MAX_PITCHES = 125
DEFAULT_GROUND_RATE = 0.43
DEFAULT_ERROR_RATE = 0.015
GROUND_RATE_SAMPLE = 100
TEAM_DP_SAMPLE = 50
TEAM_ERROR_SAMPLE = 500
THIRD_TIME_PENALTY = float(os.getenv("MLB_TTO_PENALTY", "0.05"))


def odds_ratio(p_pitcher, p_batter, p_league):
    """log5 / odds-ratio blend of pitcher and batter event rates."""
    # math logic bounds
    p_pitcher = min(max(p_pitcher, 1e-4), 1 - 1e-4)
    p_batter = min(max(p_batter, 1e-4), 1 - 1e-4)
    p_league = min(max(p_league, 1e-4), 1 - 1e-4)
    num = (p_pitcher * p_batter) / p_league
    den = num + ((1 - p_pitcher) * (1 - p_batter)) / (1 - p_league)
    return num / den


def build_matchup_probs(pitcher, lineup, k_park=1.0, k_ump=1.0, k_form=1.0,
                        k_arsenal=1.0):
    """Per-batter outcome probabilities for the 9 lineup slots.

    pitcher: {"k":, "bb":, "hit":} per-PA rates
    lineup:  list of 9 dicts {"k":, "bb":, "hit":} (batter vs pitcher hand)
    k_park/k_ump/k_form: multiplicative K-odds scalers (park, home-plate
        umpire, and pitcher recent form/velocity). Returns array (9, 4):
        columns K, WALK, HIT, OUT.
    """
    probs = np.zeros((len(lineup), 4))
    for i, batter in enumerate(lineup):
        p_k = odds_ratio(pitcher["k"], batter["k"], LEAGUE["k"])
        # park + ump + form scale K odds, not raw prob (keeps it in [0,1])
        odds_k = p_k / (1 - p_k) * k_park * k_ump * k_form * k_arsenal
        p_k = odds_k / (1 + odds_k)
        p_bb = odds_ratio(pitcher["bb"], batter["bb"], LEAGUE["bb"])
        p_hit = odds_ratio(pitcher["hit"], batter["hit"], LEAGUE["hit"])
        # normalize non-K mass so the 4 outcomes sum to 1
        rem = 1.0 - p_k
        other = p_bb + p_hit
        if other >= rem:  # degenerate: squeeze proportionally, keep some outs
            scale = (rem * 0.9) / other
            p_bb, p_hit = p_bb * scale, p_hit * scale
        p_out = 1.0 - p_k - p_bb - p_hit
        probs[i] = (p_k, p_bb, p_hit, p_out)
    return probs


def sample_pitch_limit(recent_pitch_counts, rng):
    """Backward-compatible name: draw a workload center, not a hard limit."""
    if recent_pitch_counts:
        mean = float(np.mean(recent_pitch_counts))
        sd = max(float(np.std(recent_pitch_counts)), 6.0)
    else:
        mean, sd = 88.0, 10.0
    return float(np.clip(rng.normal(mean, sd), 55.0, 118.0))


def hook_probability(pitches, workload_center, batters_faced,
                     pitcher_reaches, inning_pitcher_reaches,
                     expected_reach_rate, third_time=False,
                     inning_end=False):
    """Probability the manager removes the starter at this decision point.

    Hits and walks increment pitcher_reaches; defensive errors do not. This
    lets errors extend the inning through pitches without being treated as
    pitcher-created poor performance.
    """
    workload_pressure = (pitches - workload_center) / 7.0
    performance = .25 * (pitcher_reaches - batters_faced * expected_reach_rate)
    inning_trouble = .8 * np.maximum(inning_pitcher_reaches - 2, 0)
    score = workload_pressure + performance + inning_trouble + .35 * np.asarray(third_time)
    logistic = 1 / (1 + np.exp(-np.clip(score, -20, 20)))
    eligible = (pitches >= workload_center) | ((pitches >= 45) & (inning_pitcher_reaches >= 3))
    probability = np.where(np.asarray(inning_end) & (pitches >= 40), logistic,
                           np.where(eligible, .2 * logistic, 0.))
    return probability.item() if probability.ndim == 0 else probability


def _credible_rate(rate, sample, prior, threshold):
    if rate is None or sample <= 0:
        return prior
    weight = min(sample / float(threshold), 1.0)
    return weight * rate + (1.0 - weight) * prior


def defense_rates(context=None):
    """Resolve credibility-weighted DP and error rates from stored artifacts."""
    context = context or {}
    league_ground = context.get("league_ground_rate") or DEFAULT_GROUND_RATE
    league_dp = context.get("league_dp_rate")
    league_error = context.get("league_error_rate") or DEFAULT_ERROR_RATE
    ground = _credible_rate(
        context.get("pitcher_ground_rate"), context.get("pitcher_bip", 0),
        league_ground, GROUND_RATE_SAMPLE,
    )
    team_dp = _credible_rate(
        context.get("team_dp_rate"), context.get("team_dp_opportunities", 0),
        league_dp, TEAM_DP_SAMPLE,
    ) if league_dp is not None else None
    error = _credible_rate(
        context.get("team_error_rate"), context.get("team_bip", 0),
        league_error, TEAM_ERROR_SAMPLE,
    )
    ground_factor = ground / league_ground if league_ground else 1.0
    dp_factor = team_dp / league_dp if team_dp is not None and league_dp else 1.0
    return {
        "dp": float(np.clip(DP_PROB * ground_factor * dp_factor, 0.02, 0.30)),
        "error": float(np.clip(error, 0.0, 0.08)),
    }


def third_time_probs(base_probs, penalty=THIRD_TIME_PENALTY):
    """Fixed third-time-through penalty: less K, more BB/hit probability."""
    if penalty <= 0:
        return base_probs
    weights = np.array([1.0 - penalty, 1.0 + penalty,
                        1.0 + penalty, 1.0], dtype=float)
    adjusted = np.asarray(base_probs, dtype=float) * weights
    return adjusted / adjusted.sum()


def simulate_plate_appearances(probs, recent_pitch_counts=None, *, defense_context=None,
                               third_time_penalty=THIRD_TIME_PENALTY, fatigue=0.,
                               n_sims=1000, seed=None):
    """Run independent starter states across a batch, returning K, outs, ER and pitches."""
    probs = np.asarray(probs, dtype=float)
    if (probs.ndim != 2 or probs.shape[0] == 0 or probs.shape[1] != 5 or n_sims < 1
            or not np.isfinite(probs).all() or (probs < 0).any()
            or not np.allclose(probs.sum(axis=1), 1) or not np.isfinite(third_time_penalty) or third_time_penalty >= 1
            or not np.isfinite(fatigue) or fatigue < 0):
        raise ValueError("Expected a complete lineup with valid PA probabilities and workload policy")
    rng = np.random.default_rng(seed)
    n_batters = probs.shape[0]
    cdf = probs.cumsum(axis=1)
    third_time_penalty = max(0., third_time_penalty)
    later_probs = probs * [1 - third_time_penalty, 1 + third_time_penalty,
                           1 + third_time_penalty, 1 + third_time_penalty, 1]
    later_cdf = (later_probs / later_probs.sum(axis=1, keepdims=True)).cumsum(axis=1)
    defense = defense_rates(defense_context)

    history = np.asarray([] if recent_pitch_counts is None else recent_pitch_counts, dtype=float)
    if not np.isfinite(history).all() or (history < 0).any():
        raise ValueError("Expected finite, nonnegative pitch counts")
    mean, sd = (float(history.mean()), max(float(history.std()), 6)) if history.size else (88., 10.)
    centers = np.clip(rng.normal(mean - min(18 * fatigue, 15), sd, n_sims), 55, 118)
    pitches = np.zeros(n_sims)
    ks, outs, earned, virtual_outs, traffic, inning_traffic = (
        np.zeros(n_sims, dtype=int) for _ in range(6)
    )
    # Three base-occupancy bit masks, and a parallel mask for earned runners.
    bases = np.zeros(n_sims, dtype=np.int8)
    clean_bases = np.zeros(n_sims, dtype=np.int8)
    expected_traffic = probs[:, 1:4].sum(axis=1).mean()
    active = np.arange(n_sims)
    for faced in range(1, MAX_PITCHES + 1):
        if not active.size:
            break
        third_time = faced > 2 * n_batters
        row = (later_cdf if third_time else cdf)[(faced - 1) % n_batters, :4]
        draw = rng.random((4, active.size))
        outcome = (draw[0, :, None] >= row).sum(axis=1)
        pitches[active] += np.maximum(1, rng.normal(PITCHES_PER_PA[outcome], PITCH_SD))
        strikeout, walk, hit, homer, in_play = (outcome == col for col in range(5))
        error = in_play & (draw[1] < defense["error"])
        occupied = bases[active]
        clean = clean_bases[active]
        double = (in_play & ~error & ((occupied & 1) != 0) & (outs[active] % 3 < 2)
                  & (draw[2] < defense["dp"]))
        actual_outs = (strikeout | (in_play & ~error)).astype(int) + double
        virtual_outs[active] += actual_outs + error
        ks[active] += strikeout
        outs[active] += actual_outs

        forced = walk | error
        second = forced & ((occupied & 1) != 0)
        third = second & ((occupied & 2) != 0)
        score_walk = third & ((clean & 4) != 0)
        score_hit = hit & ((clean & 4) != 0)
        score_homer = homer * (1 + ((clean & 1) != 0).astype(int)
                               + ((clean & 2) != 0) + ((clean & 4) != 0))
        eligible_runs = (virtual_outs[active] < 3) & ~error
        earned[active] += eligible_runs * (score_walk.astype(int) + score_hit + score_homer)

        forced_bases = occupied | 1 | (second.astype(int) << 1) | (third.astype(int) << 2)
        forced_clean = (np.where(third, (clean & 2) << 1, clean & 4)
                        | np.where(second, (clean & 1) << 1, clean & 2) | walk)
        bases[active] = np.where(homer, 0, np.where(hit, ((occupied << 1) | 1) & 7,
                                 np.where(forced, forced_bases, np.where(double, occupied & 6, occupied))))
        clean_bases[active] = np.where(homer, 0, np.where(hit, ((clean << 1) | 1) & 7,
                                       np.where(forced, forced_clean, np.where(double, clean & 6, clean))))

        reached = walk | hit | homer
        traffic[active] += reached
        inning_traffic[active] += reached
        inning_end = (outs[active] % 3 == 0) & (actual_outs > 0)
        hook = hook_probability(pitches[active], centers[active], faced, traffic[active],
                                inning_traffic[active], expected_traffic, third_time, inning_end)
        ended = active[inning_end]
        bases[ended] = clean_bases[ended] = inning_traffic[ended] = virtual_outs[ended] = 0
        active = active[(outs[active] < MAX_OUTS) & (pitches[active] < MAX_PITCHES) & (draw[3] >= hook)]
    return ks, outs, earned, pitches


def simulate_starter(pitcher, lineup, recent_pitch_counts=None,
                     k_park=1.0, k_ump=1.0, k_form=1.0, k_arsenal=1.0,
                     defense_context=None, third_time_penalty=THIRD_TIME_PENALTY,
                     n_sims=10000, seed=None):
    """Compatibility interface returning strikeouts and outs."""
    base = build_matchup_probs(pitcher, lineup, k_park, k_ump, k_form, k_arsenal)
    hr = base[:, 2] * (.031 / LEAGUE["hit"])
    probs = np.column_stack((base[:, :2], base[:, 2] - hr, hr, base[:, 3]))
    ks, outs, _, _ = simulate_plate_appearances(
        probs, recent_pitch_counts, defense_context=defense_context,
        third_time_penalty=third_time_penalty, n_sims=n_sims, seed=seed,
    )
    return ks, outs


def prob_over(samples, line):
    """P(over) with pushes excluded (standard grading for .0 lines).

    Returns (p_over, p_under, p_push).
    """
    samples = np.asarray(samples)
    over = float(np.mean(samples > line))
    under = float(np.mean(samples < line))
    push = max(0.0, 1.0 - over - under)
    if over + under > 0:  # condition on no-push, matches how books grade
        return over / (over + under), under / (over + under), push
    return 0.5, 0.5, push


def summarize(samples):
    samples = np.asarray(samples)
    return {
        "mean": float(samples.mean()),
        "p10": float(np.percentile(samples, 10)),
        "p50": float(np.percentile(samples, 50)),
        "p90": float(np.percentile(samples, 90)),
    }


if __name__ == "__main__":
    # smoke test: league-average pitcher vs league-average lineup
    avg_pitcher = dict(LEAGUE)
    avg_lineup = [dict(LEAGUE) for _ in range(9)]
    ks, outs = simulate_starter(avg_pitcher, avg_lineup,
                                recent_pitch_counts=[92, 88, 95, 90, 85],
                                n_sims=20000, seed=42)
    print("Ks  :", summarize(ks))
    print("Outs:", summarize(outs))
    for line in (4.5, 5.5, 6.5):
        po, pu, push = prob_over(ks, line)
        print(f"P(K > {line}) = {po:.3f}")
    for line in (15.5, 16.5, 17.5):
        po, pu, push = prob_over(outs, line)
        print(f"P(outs > {line}) = {po:.3f}")
