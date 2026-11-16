"""Cache nflverse PBP and empirical (offense points, defense points, seconds) drives.

Only completed games strictly before the cutoff's UTC calendar date are used.
Scoreboard deltas retain missed PATs, conversions, safeties and return touchdowns.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd

from nfl.paths import CACHE_DIR

COLUMNS = ["game_id", "fixed_drive", "play_id", "qtr", "posteam", "defteam",
           "home_team", "total_home_score", "total_away_score", "post_home_score",
           "post_away_score", "drive_time_of_possession"]


def _frame(value):
    return value.copy() if isinstance(value, pd.DataFrame) else value.to_pandas()


def extract_drives(pbp):
    """One sample per regulation drive; include conversion plays before differencing."""
    missing = set(COLUMNS) - set(pbp.columns)
    if missing:
        raise ValueError(f"PBP is missing columns: {sorted(missing)}")
    rows = []
    frame = pbp.loc[pbp.qtr.between(1, 4)].sort_values(["game_id", "play_id"])
    for (game_id, drive_id), group in frame.groupby(["game_id", "fixed_drive"]):
        possession = group.dropna(subset=["posteam", "defteam"])
        if possession.empty:
            continue
        first, last = possession.iloc[0], group.iloc[-1]
        clock = group.drive_time_of_possession.dropna()
        if clock.empty:
            continue
        minutes, seconds = str(clock.iloc[-1]).split(":")
        duration = max(1, int(minutes) * 60 + int(seconds))
        home_delta = float(last.post_home_score) - float(group.iloc[0].total_home_score)
        away_delta = float(last.post_away_score) - float(group.iloc[0].total_away_score)
        points_for, points_against = ((home_delta, away_delta) if first.posteam == first.home_team
                                      else (away_delta, home_delta))
        if (not pd.notna(points_for) or not pd.notna(points_against)
                or points_for not in (0, 2, 3, 6, 7, 8)
                or points_against not in (0, 1, 2, 6, 7, 8)):
            raise ValueError(f"Invalid scoreboard delta for {game_id} drive {drive_id}")
        rows.append({"game_id": str(game_id), "drive": int(drive_id),
                     "offense": str(first.posteam), "defense": str(first.defteam),
                     "points_for": int(points_for), "points_against": int(points_against),
                     "seconds": duration})
    if not rows:
        raise ValueError("No usable completed regulation drives")
    return pd.DataFrame(rows)


def build_cache(seasons, *, as_of=None, cache_dir=CACHE_DIR, provider=None):
    """Explicit ingestion seam; inject an nflreadpy-compatible provider in tests."""
    as_of = datetime.now(timezone.utc) if as_of is None else as_of
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise ValueError("as_of must be timezone-aware")
    if provider is None:
        import nflreadpy as provider
    schedules = _frame(provider.load_schedules(seasons=seasons))
    days = pd.to_datetime(schedules.gameday).dt.date
    completed = schedules.loc[schedules.result.notna() & (days < as_of.astimezone(timezone.utc).date())]
    if completed.empty:
        raise ValueError("No completed games before cutoff")
    raw = provider.load_pbp(seasons=seasons)
    # Select before converting the Polars frame to avoid copying hundreds of unused columns.
    pbp = _frame(raw[COLUMNS] if isinstance(raw, pd.DataFrame) else raw.select(COLUMNS))
    pbp = pbp.loc[pbp.game_id.isin(completed.game_id)]
    drives = extract_drives(pbp)
    teams = _frame(provider.load_teams())
    names = dict(zip(teams.team_name, teams.team_abbr))

    def samples(frame):
        return frame[["points_for", "points_against", "seconds"]].astype(int).values.tolist()

    metrics = {
        "schema_version": 1, "seasons": list(seasons), "cutoff": as_of.isoformat(),
        "training_through": str(pd.to_datetime(completed.gameday).max().date()),
        "built_at": datetime.now(timezone.utc).isoformat(), "team_names": names,
        "league": samples(drives), "teams": {},
    }
    for team in sorted(set(drives.offense) | set(drives.defense)):
        metrics["teams"][team] = {"offense": samples(drives.loc[drives.offense == team]),
                                   "defense": samples(drives.loc[drives.defense == team])}
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    pbp.to_parquet(cache_dir / "pbp.parquet", index=False)
    drives.to_parquet(cache_dir / "drives.parquet", index=False)
    # Publish JSON last; readers never see a partially written model input.
    pending = cache_dir / "drive_metrics.json.tmp"
    pending.write_text(json.dumps(metrics, allow_nan=False, sort_keys=True))
    pending.replace(cache_dir / "drive_metrics.json")
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seasons", nargs="+", type=int, required=True)
    parser.add_argument("--as-of", type=datetime.fromisoformat)
    args = parser.parse_args(argv)
    metrics = build_cache(args.seasons, as_of=args.as_of)
    print(f"Cached {len(metrics['league'])} drives through {metrics['training_through']}")


if __name__ == "__main__":
    main()
