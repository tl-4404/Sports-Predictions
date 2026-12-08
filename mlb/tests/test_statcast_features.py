import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mlb.data_fetching.statcast_features import build_statcast_features
from mlb.models.prediction.pitcher_props import simulate_pitcher_props
from mlb.models.prediction.simulator import simulate_plate_appearances


def _pitch(day, number, **changes):
    return {"game_date": day, "game_pk": number, "pitcher": 55, "batter": 1,
            "p_throws": "R", "stand": "L", "pitch_type": "FF", "description": "swinging_strike",
            "zone": 13, "events": "strikeout", "woba_value": 0., "woba_denom": 1.,
            "at_bat_number": 1, "pitch_number": 1, **changes}


def test_columnar_pipeline_projects_only_from_earlier_dates(tmp_path):
    source = tmp_path / "statcast.parquet"
    # The later target game appears in the first row group to exercise reordering.
    pq.write_table(pa.Table.from_pylist([
        _pitch("2026-06-08", 8, events="home_run", woba_value=2., unused="ignored"),
        _pitch("2026-06-03", 3, unused="ignored"),
        _pitch("2026-06-03", 3, at_bat_number=2, batter=2, stand="R", pitch_type="SL",
               events="walk", woba_value=.7, description="ball", unused="ignored"),
    ]), source, row_group_size=1)
    target = {
        "game_date": "2026-06-08", "game_pk": 8, "pitcher": 55, "pitcher_hand": "R",
        "observed_at": "2026-06-08T14:00:00Z", "starts_at": "2026-06-08T18:00:00Z",
        "lineup": [{"id": i, "hand": "L" if i == 1 else "R"} for i in range(1, 10)],
        "lineup_confirmed": True, "environment": {
            "park_factor": 1.13, "temperature_f": 88, "wind_mph": 12,
            "wind_angle_deg": 45, "roof_closed": False,
        },
    }
    slate = tmp_path / "slate.jsonl"
    slate.write_text(json.dumps(target) + "\n")
    output = tmp_path / "features.parquet"
    assert build_statcast_features([source], slate, output, batch_size=1) == 1
    row, = pq.read_table(output).to_pylist()
    assert row["recent_pitch_counts"] == [2]
    assert row["recent_innings"] == pytest.approx(1 / 3)
    assert row["rest_days"] == 4 and row["fatigue_decay"] > 0
    assert row["lineup"][0]["k"] > row["lineup"][1]["k"]
    assert row["lineup"][0]["iso"] < .155  # target game's HR was excluded
    assert row["pitcher_splits"][1]["bb"] > row["pitcher_splits"][0]["bb"]
    assert row["matchup_whiff"][0] > .24 and row["matchup_chase"][0] > .29
    assert row["pitch_mix"] == [{"pitch_type": "FF", "share": .5}, {"pitch_type": "SL", "share": .5}]
    assert row["park_factor"] == 1.13 and row["wind_angle_deg"] == 45
    draws = simulate_pitcher_props(row, seed=7)
    assert draws.strikeouts.shape == draws.earned_runs.shape == (1000,)
    assert np.all(draws.strikeouts <= draws.outs) and np.all(draws.outs <= 27)
    assert np.any(draws.earned_runs > 0) and np.all(draws.pitches >= draws.outs)
    for market, line in (("strikeouts", 5.5), ("outs", 16.5), ("earned_runs", 2.5)):
        price = draws.price(market, line)
        assert price["push"] == 0
        assert price["over_given_action"] + price["under_given_action"] == pytest.approx(1)


def test_earned_run_state_transition_and_manager_hook():
    _, outs, earned, pitches = simulate_plate_appearances(
        [[0, 1, 0, 0, 0]] * 3 + [[0, 0, 0, 1, 0]],
        n_sims=1000, seed=2,
    )
    assert np.all(outs == 0) and np.all(earned >= 4)
    assert np.all(earned % 4 == 0) and np.all(pitches >= 4)
