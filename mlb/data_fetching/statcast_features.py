"""Build pregame pitcher features from pitch-level Parquet and timestamped slate context."""
import argparse
from collections import defaultdict, deque
from datetime import date
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from shared.forecasting.matchup import iso_datetime


PITCH_COLUMNS = (
    "game_date", "game_pk", "pitcher", "batter", "p_throws", "stand",
    "pitch_type", "description", "zone", "events", "woba_value", "woba_denom",
    "at_bat_number", "pitch_number",
)
WHIFF = {"swinging_strike", "swinging_strike_blocked", "missed_bunt"}
SWING = WHIFF | {"foul", "foul_tip", "foul_bunt", "hit_into_play"}
WALKS = {"walk", "intent_walk", "hit_by_pitch"}
HITS = {"single", "double", "triple", "home_run"}
OUTS = {"field_out", "force_out", "fielders_choice_out", "strikeout", "sac_fly", "sac_bunt"}
DOUBLE_PLAYS = {"double_play", "grounded_into_double_play", "strikeout_double_play",
                "sac_fly_double_play", "sac_bunt_double_play"}
EXTRA_BASES = {"double": 1, "triple": 2, "home_run": 3}
RATE_FIELDS = ("k", "bb", "hit", "hr", "iso", "woba")
PRIORS = np.array([.223, .085, .212, .031, .155, .315])

RATES = pa.struct([(key, pa.float64()) for key in RATE_FIELDS])
FEATURE_SCHEMA = pa.schema([
    ("game_date", pa.string()), ("game_pk", pa.int64()), ("pitcher", pa.int64()),
    ("observed_at", pa.string()), ("starts_at", pa.string()),
    ("recent_pitch_counts", pa.list_(pa.int64())), ("recent_innings", pa.float64()),
    ("rest_days", pa.int64()), ("fatigue_decay", pa.float64()),
    ("lineup_confirmed", pa.bool_()), ("lineup", pa.list_(RATES)),
    ("pitcher_splits", pa.list_(RATES)), ("opposing_hands", pa.list_(pa.string())),
    ("park_factor", pa.float64()), ("temperature_f", pa.float64()),
    ("wind_mph", pa.float64()), ("wind_angle_deg", pa.float64()), ("roof_closed", pa.bool_()),
    ("pitch_mix", pa.list_(pa.struct([("pitch_type", pa.string()), ("share", pa.float64())]))),
    ("matchup_whiff", pa.list_(pa.float64())), ("matchup_chase", pa.list_(pa.float64())),
])


def _rates(values):
    pa_count, ab, k, bb, hit, hr, extra, woba, woba_denom = values
    # Smooth sparse platoon splits toward sample-independent league priors.
    numerator = np.array([k, bb, hit, hr, extra, woba])
    denominator = np.array([pa_count, pa_count, pa_count, pa_count, ab, woba_denom])
    return dict(zip(RATE_FIELDS, ((numerator + 60 * PRIORS) / (denominator + 60)).tolist()))


def _counters():
    return defaultdict(lambda: np.zeros(9))


class _History:
    def __init__(self):
        self.work = defaultdict(lambda: deque(maxlen=5))
        self.pitcher = _counters()
        self.batter = _counters()
        self.mix = defaultdict(lambda: defaultdict(int))
        self.discipline = defaultdict(lambda: np.zeros(4))

    def ingest(self, frame, game_date):
        frame = frame.drop_duplicates(["game_pk", "at_bat_number", "pitch_number"])
        event = frame["events"].fillna("")
        strikeout = event.isin({"strikeout", "strikeout_double_play"})
        outs = (event.isin(OUTS).astype(int) + event.isin(DOUBLE_PLAYS).astype(int) * 2
                + (event == "triple_play").astype(int) * 3)
        workload = frame.assign(outs=outs).groupby(["game_pk", "pitcher"], sort=True)["outs"]
        for (_, pitcher), (count, recorded_outs) in workload.agg(["size", "sum"]).iterrows():
            self.work[pitcher].append((game_date, int(count), int(recorded_outs)))

        pa_rows = frame.assign(
            pa=1, ab=~event.isin(WALKS | {"sac_fly", "sac_bunt", "catcher_interf"}),
            k=strikeout, bb=event.isin(WALKS), hit=event.isin(HITS),
            hr=event.eq("home_run"), extra=event.map(EXTRA_BASES).fillna(0),
            woba=frame["woba_value"].fillna(0), denominator=frame["woba_denom"].fillna(0),
        ).loc[event.ne("")]
        stats = ["pa", "ab", "k", "bb", "hit", "hr", "extra", "woba", "denominator"]
        for fields, counts in ((["pitcher", "stand"], self.pitcher),
                               (["batter", "p_throws"], self.batter)):
            grouped = pa_rows.groupby(fields, observed=True, sort=False)[stats].sum()
            for key, row in zip(grouped.index, grouped.to_numpy(dtype=float)):
                counts[key] += row

        pitches = frame.loc[frame["pitch_type"].notna()]
        for key, count in pitches.groupby(["pitcher", "pitch_type"], sort=False).size().items():
            self.mix[key[0]][key[1]] += count
        swing = pitches["description"].isin(SWING)
        outside = pitches["zone"].ge(11) & pitches["zone"].le(14)
        discipline = pitches.assign(whiff=pitches["description"].isin(WHIFF),
                                    swing=swing, chase=swing & outside, outside=outside)
        grouped = discipline.groupby(
            ["batter", "p_throws", "pitch_type"], observed=True, sort=False
        )[["whiff", "swing", "chase", "outside"]].sum()
        for key, row in zip(grouped.index, grouped.to_numpy(dtype=float)):
            self.discipline[key] += row

    def make_features(self, slate):
        pitcher = slate["pitcher"]
        hand = slate["pitcher_hand"]
        lineup = slate["lineup"]
        game_date = date.fromisoformat(slate["game_date"])
        starts_at = iso_datetime(slate["starts_at"])
        observed_at = iso_datetime(slate["observed_at"])
        if observed_at >= starts_at or len(lineup) != 9 or hand not in ("L", "R"):
            raise ValueError("A pregame observation, pitcher hand, and nine ordered lineup slots are required")
        work = self.work.get(pitcher, ())
        rest = max(0, (game_date - work[-1][0]).days - 1) if work else 4
        fatigue = sum(pitches * math.exp(-(game_date - played).days / 4)
                      for played, pitches, _ in work) / 100
        types = self.mix.get(pitcher, {})
        total = sum(types.values())
        mix = [(kind, count / total) for kind, count in sorted(types.items())]
        bats, splits, hands, whiff, chase = [], [], [], [], []
        no_counts = np.zeros(9)
        no_discipline = np.zeros(4)
        for batter in lineup:
            batter_id, stand = batter["id"], batter["hand"]
            if stand == "S":
                stand = "L" if hand == "R" else "R"
            if stand not in ("L", "R"):
                raise ValueError("Lineup hand must be L, R, or S")
            bats.append(_rates(self.batter.get((batter_id, hand), no_counts)))
            splits.append(_rates(self.pitcher.get((pitcher, stand), no_counts)))
            hands.append(stand)
            whiff_rate, chase_rate = (0., 0.) if mix else (.24, .29)
            for kind, share in mix:
                misses, swings, chases, outside = self.discipline.get((batter_id, hand, kind), no_discipline)
                whiff_rate += share * (misses + 24 * .24) / (swings + 24)
                chase_rate += share * (chases + 24 * .29) / (outside + 24)
            whiff.append(whiff_rate)
            chase.append(chase_rate)

        environment = slate["environment"]
        return {
            "game_date": str(game_date), "game_pk": slate["game_pk"], "pitcher": pitcher,
            "observed_at": observed_at.isoformat(), "starts_at": starts_at.isoformat(),
            "recent_pitch_counts": [pitches for _, pitches, _ in work],
            "recent_innings": sum(outs for _, _, outs in work) / 3,
            "rest_days": rest, "fatigue_decay": fatigue,
            "lineup_confirmed": slate["lineup_confirmed"], "lineup": bats,
            "pitcher_splits": splits, "opposing_hands": hands,
            "park_factor": environment["park_factor"], "temperature_f": environment["temperature_f"],
            "wind_mph": environment["wind_mph"], "wind_angle_deg": environment["wind_angle_deg"],
            "roof_closed": environment["roof_closed"],
            "pitch_mix": [{"pitch_type": kind, "share": share} for kind, share in mix],
            "matchup_whiff": whiff, "matchup_chase": chase,
        }


def build_statcast_features(pitch_files, slate_file, output, *, batch_size=100000):
    """Read column-projected batches and write one pregame row per slate starter.

    Input rows may be out of order. Disk partitions bound working memory by
    the larger of one input batch and one baseball date. Only aggregate
    counters and the five latest appearances per pitcher survive across dates.
    """
    output = Path(output)
    pitch_files = tuple(Path(path) for path in pitch_files)
    if not pitch_files or batch_size < 1 or any(output.resolve() == Path(path).resolve()
                                                for path in (*pitch_files, slate_file)):
        raise ValueError("Provide pitch files, a separate destination, and a positive batch size")
    slate_by_date = defaultdict(list)
    seen = set()
    with open(slate_file, encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            day = date.fromisoformat(row["game_date"])
            key = day, row["game_pk"], row["pitcher"]
            if key in seen:
                raise ValueError("Multiple feature contexts for the same starter and game")
            seen.add(key)
            local_observation = iso_datetime(row["observed_at"]).astimezone(ZoneInfo("America/New_York"))
            slate_by_date[min(day, local_observation.date())].append(row)

    with TemporaryDirectory(prefix="statcast-", dir=output.parent) as temporary:
        temp = Path(temporary)
        parts = defaultdict(list)
        for path in pitch_files:
            source = pq.ParquetFile(path)
            missing = set(PITCH_COLUMNS) - set(source.schema_arrow.names)
            if missing:
                raise ValueError(f"{path} missing Statcast columns {sorted(missing)}")
            for batch in source.iter_batches(batch_size=batch_size, columns=PITCH_COLUMNS):
                frame = batch.to_pandas()
                days = pd.to_datetime(frame["game_date"], errors="raise").dt.date
                if days.isna().any():
                    raise ValueError("Statcast game_date cannot be missing")
                for day, rows in frame.groupby(days, sort=False):
                    part = temp / f"{day}-{len(parts[day])}.parquet"
                    pq.write_table(pa.Table.from_pandas(rows, preserve_index=False), part)
                    parts[day].append(part)

        staged = temp / "features.parquet"
        hist = _History()
        with pq.ParquetWriter(staged, FEATURE_SCHEMA) as writer:
            for day in sorted(set(parts) | set(slate_by_date)):
                features = [hist.make_features(row) for row in slate_by_date[day]]
                if features:
                    writer.write_table(pa.Table.from_pylist(features, schema=FEATURE_SCHEMA))
                if parts[day]:
                    frame = pq.read_table(parts[day]).to_pandas()
                    hist.ingest(frame, day)
        staged.replace(output)
    return len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slate", required=True, help="Pregame starter context in JSON Lines")
    parser.add_argument("--output", required=True, help="Output Parquet")
    parser.add_argument("pitches", nargs="+", help="Pitch-level Statcast Parquet paths")
    args = parser.parse_args()
    print(f"Wrote {build_statcast_features(args.pitches, args.slate, args.output)} starter feature rows")


if __name__ == "__main__":
    main()
