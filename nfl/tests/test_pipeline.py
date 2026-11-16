"""Mocked network integration through extraction, simulation and real ledger SQL."""
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import os
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from nfl.data_fetching.odds import normalize_to_frames, paired_markets
from nfl.data_fetching.pbp_builder import build_cache
from nfl.models.prediction import daily
from nfl.paths import CACHE_DIR

NOW = datetime(2026, 9, 13, 15, tzinfo=timezone.utc)


def provider_fixture():
    rows = []
    for pid, drive, offense, h0, a0, h1, a1 in [
        (1, 1, "BUF", 0, 0, 6, 0), (2, 1, "BUF", 6, 0, 7, 0),
        (3, 2, "NYJ", 7, 0, 7, 3), (4, 3, "BUF", 7, 3, 7, 3),
        (5, 4, "NYJ", 7, 3, 14, 3),  # defensive return TD
    ]:
        rows.append({"game_id": "historical", "fixed_drive": drive, "play_id": pid,
                     "qtr": 1, "posteam": offense, "defteam": "NYJ" if offense == "BUF" else "BUF",
                     "home_team": "BUF", "total_home_score": h0, "total_away_score": a0,
                     "post_home_score": h1, "post_away_score": a1, "drive_time_of_possession": "03:00"})
    rows += [{**rows[0], "game_id": key} for key in ("same-day", "unplayed")]
    return SimpleNamespace(
        load_pbp=Mock(return_value=pd.DataFrame(rows)),
        load_schedules=Mock(return_value=pd.DataFrame([
            {"game_id": "historical", "gameday": "2026-09-12", "result": 11},
            {"game_id": "same-day", "gameday": "2026-09-13", "result": 7},
            {"game_id": "unplayed", "gameday": "2026-09-11", "result": None}])),
        load_teams=Mock(return_value=pd.DataFrame([
            {"team_name": "Buffalo Bills", "team_abbr": "BUF"},
            {"team_name": "New York Jets", "team_abbr": "NYJ"}]))
    )


def odds_fixture():
    markets = [
        {"key": "h2h", "outcomes": [{"name": "Buffalo Bills", "price": -150},
                                       {"name": "New York Jets", "price": 130}]},
        {"key": "spreads", "outcomes": [{"name": "Buffalo Bills", "price": -110, "point": -3},
                                           {"name": "New York Jets", "price": -110, "point": 3}]},
        {"key": "totals", "outcomes": [{"name": "Over", "price": -110, "point": 41},
                                          {"name": "Under", "price": -110, "point": 41}]}]
    return [{"id": "game-1", "sport_key": "americanfootball_nfl",
             "commence_time": "2026-09-13T20:00:00Z", "home_team": "Buffalo Bills",
             "away_team": "New York Jets", "bookmakers": [
                 {"key": book, "last_update": NOW.isoformat(), "markets": deepcopy(markets)}
                 for book in ("draftkings", "fanduel")]}]


class RecordingConnection:
    """Transaction double using actual SQL builders and psycopg Jsonb serialization."""
    def __init__(self, fail=False):
        self.statements, self.fail = [], fail
        self.commits = self.rollbacks = 0

    @contextmanager
    def transaction(self):
        before = len(self.statements)
        try:
            yield
        except Exception:
            del self.statements[before:]
            self.rollbacks += 1
            raise
        else:
            self.commits += 1

    def execute(self, sql, params=None):
        if self.fail and "INSERT INTO quant_ledger.predictions" in sql:
            raise RuntimeError("injected database failure")
        self.statements.append((sql, params))


@pytest.fixture
def metrics(tmp_path):
    return build_cache([2026], provider=provider_fixture(), as_of=NOW, cache_dir=tmp_path)


def test_mocked_http_through_append_only_postgres(metrics):
    conn, response = RecordingConnection(), Mock(status_code=200)
    response.json.return_value = odds_fixture()
    with patch("shared.data_fetching.sportsbooks.requests.get", return_value=response) as get:
        with patch.dict("os.environ", {"ODDS_API_KEY": "offline-test-key"}):
            result = daily.run_daily(NOW.date(), metrics=metrics, conn=conn, now=NOW, n_sims=1000, seed=19)
    assert get.call_args.args[0].endswith("/sports/americanfootball_nfl/odds")
    assert get.call_args.kwargs["params"]["markets"] == "h2h,spreads,totals"
    assert len(result["predictions"]) == 6 and result["run_id"] and conn.commits == 1
    for table, count in (("events", 1), ("prices", 12), ("predictions", 6)):
        assert sum(f"INSERT INTO quant_ledger.{table}" in sql for sql, _ in conn.statements) == count
    for sql, params in conn.statements:
        assert "DELETE" not in sql and "UPDATE" not in sql
        if "INSERT INTO quant_ledger.predictions" in sql:
            assert params[4] == "model" and params[15] is False
            assert params[8].obj["probability_basis"] == "conditional_non_push"
    for row in result["predictions"]:
        assert row["market_books"] == ["draftkings", "fanduel"]
        assert sum(row["blended"][k] for k in ("win", "loss", "push")) == pytest.approx(1)
    json.dumps(result, allow_nan=False)


def test_database_failure_rolls_back_whole_run(metrics):
    conn = RecordingConnection(fail=True)
    with pytest.raises(RuntimeError, match="injected"):
        daily.run_daily(NOW.date(), metrics=metrics, events=odds_fixture(), conn=conn, now=NOW, n_sims=100)
    assert not conn.statements and conn.rollbacks == 1


def test_dry_run_never_connects_and_is_reproducible(metrics):
    kwargs = dict(metrics=metrics, events=odds_fixture(), now=NOW, n_sims=1000, seed=99, dry_run=True)
    with patch.object(daily.ledger, "connect", side_effect=AssertionError("unexpected database")):
        first = daily.run_daily(NOW.date(), **kwargs)
        assert first == daily.run_daily(NOW.date(), **kwargs)
    assert first["run_id"] is None and first["predictions"]


def test_cache_preserves_pat_defensive_points_and_excludes_leakage(tmp_path):
    metrics = build_cache([2026], provider=provider_fixture(), as_of=NOW, cache_dir=tmp_path)
    assert len(metrics["league"]) == 4
    assert metrics["league"][0] == [7, 0, 180] and metrics["league"][-1] == [0, 7, 180]
    assert metrics["training_through"] == "2026-09-12"
    assert json.loads((tmp_path / "drive_metrics.json").read_text()) == metrics
    assert set(pd.read_parquet(tmp_path / "pbp.parquet").game_id) == {"historical"}
    assert len(pd.read_parquet(tmp_path / "drives.parquet")) == 4


def test_normalize_all_books_and_spread_signs():
    events, prices = normalize_to_frames(odds_fixture(), observed_at=NOW)
    assert len(events) == 1 and len(prices) == 12
    spreads = prices.loc[prices.market == "spreads"]
    assert set(spreads.loc[spreads.outcome == "Buffalo Bills", "line"]) == {-3}
    assert set(spreads.loc[spreads.outcome == "New York Jets", "line"]) == {3}
    empty_events, empty_prices = normalize_to_frames([], observed_at=NOW)
    assert empty_events.empty and empty_prices.empty and "odds_american" in empty_prices.columns


def test_single_book_and_different_lines_do_not_form_consensus(metrics):
    events = odds_fixture()
    for outcome, point in zip(events[0]["bookmakers"][1]["markets"][1]["outcomes"], (-3.5, 3.5)):
        outcome["point"] = point
    kwargs = dict(metrics=metrics, events=events, now=NOW, dry_run=True, n_sims=100)
    assert {r["market"] for r in daily.run_daily(NOW.date(), **kwargs)["predictions"]} == {"h2h", "totals"}
    events[0]["bookmakers"] = events[0]["bookmakers"][:1]
    assert daily.run_daily(NOW.date(), **kwargs)["predictions"] == []


@pytest.mark.parametrize("mutation", ["stale", "future", "started", "three-way", "mismatched-line", "nan-odds"])
def test_unusable_quotes_are_rejected(mutation):
    events = odds_fixture()
    if mutation == "started":
        events[0]["commence_time"] = NOW.isoformat()
    for book in events[0]["bookmakers"]:
        if mutation in ("stale", "future"):
            book["last_update"] = (NOW + timedelta(seconds=-121 if mutation == "stale" else 1)).isoformat()
        for market in book["markets"]:
            if mutation == "three-way":
                market["outcomes"].append({"name": "Draw", "price": 1000})
            if mutation == "mismatched-line":
                if market["key"] == "h2h":
                    market["outcomes"].pop()
                else:
                    market["outcomes"][1]["point"] = 99
            if mutation == "nan-odds":
                market["outcomes"][0]["price"] = float("nan")
    assert paired_markets(events, observed_at=NOW) == []


def test_target_day_metrics_rejected_before_network(metrics):
    metrics["training_through"] = NOW.date().isoformat()
    with patch.object(daily, "fetch_nfl_odds", side_effect=AssertionError("network")):
        with pytest.raises(ValueError, match="target-day"):
            daily.run_daily(NOW.date(), metrics=metrics, now=NOW, dry_run=True)


def test_no_games_does_not_open_database(metrics):
    with patch.object(daily.ledger, "connect", side_effect=AssertionError("database")):
        assert daily.run_daily(NOW.date(), metrics=metrics, events=[], now=NOW)["predictions"] == []


def test_cli_writes_reviewable_json_without_database(metrics, tmp_path):
    metrics_path, output = tmp_path / "metrics.json", tmp_path / "predictions.json"
    metrics_path.write_text(json.dumps(metrics))
    with patch.object(daily, "fetch_nfl_odds", return_value=[]), patch.object(daily.ledger, "connect") as connect:
        daily.main(["--date", "2026-09-13", "--metrics", str(metrics_path),
                    "--dry-run", "--output", str(output)])
    connect.assert_not_called()
    assert json.loads(output.read_text())["predictions"] == []


def test_paths_are_cwd_independent(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert CACHE_DIR.name == "cache" and CACHE_DIR.parent.parent.name == "nfl"


def test_nflreadpy_polars_boundary(tmp_path):
    pl = pytest.importorskip("polars")
    provider = provider_fixture()
    for name in ("load_pbp", "load_schedules", "load_teams"):
        getattr(provider, name).return_value = pl.from_pandas(getattr(provider, name).return_value)
    # Exercise the lazy import as well as Polars select/to_pandas conversion.
    with patch.dict("sys.modules", {"nflreadpy": provider}):
        metrics = build_cache([2026], as_of=NOW, cache_dir=tmp_path)
    assert len(metrics["league"]) == 4
    provider.load_pbp.assert_called_once_with(seasons=[2026])


@pytest.mark.skipif(not os.getenv("NFL_TEST_DATABASE_URL"), reason="requires isolated PostgreSQL")
def test_real_postgres_schema_and_immutability(metrics):
    import psycopg
    with daily.ledger.connect(os.environ["NFL_TEST_DATABASE_URL"]) as conn:
        state = conn.execute("SELECT to_regnamespace('quant_ledger') AS current, "
                             "to_regnamespace('nba_ledger') AS legacy").fetchone()
        if state["current"] or state["legacy"]:
            pytest.skip("Requires an empty isolated database; never uses an existing ledger")
        with conn.transaction(force_rollback=True):
            daily.ledger.initialize(conn)
            now = datetime.now(timezone.utc)
            start = now + timedelta(hours=1)
            events = odds_fixture()
            events[0]["commence_time"] = start.isoformat()
            for book in events[0]["bookmakers"]:
                book["last_update"] = now.isoformat()
            result = daily.run_daily(start.astimezone(daily.ZoneInfo("America/New_York")).date(),
                metrics=metrics, events=events, conn=conn, now=now, n_sims=100)
            assert len(result["predictions"]) == 6
            assert conn.execute("SELECT count(*) AS n FROM quant_ledger.predictions").fetchone()["n"] == 6
            assert conn.execute("SELECT count(*) AS n FROM quant_ledger.prices").fetchone()["n"] == 12
            with pytest.raises(psycopg.Error, match="append-only"):
                with conn.transaction():
                    conn.execute("UPDATE quant_ledger.predictions SET abstain = true")
            assert not conn.execute("SELECT bool_or(paper_bet) AS bets FROM quant_ledger.predictions").fetchone()["bets"]
