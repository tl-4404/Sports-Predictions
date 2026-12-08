"""OMS tests. Set SHADOW_TEST_DATABASE_URL to a disposable PostgreSQL database.

The PostgreSQL login must be able to create roles and schemas. The tests refuse
a database with existing application schemas and roll back all changes.
"""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import os
import sqlite3
from uuid import UUID, uuid4

import psycopg
from psycopg.rows import dict_row, tuple_row
import pytest

from scripts.migrate_sqlite_to_pg import migrate, read_source
from shared.ledger.db import ClosingSnapshot, LedgerRepository, OrderIntent, Settlement, initialize
from shared.paths import PROJECT_ROOT


@pytest.fixture
def database():
    url = os.getenv("SHADOW_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set SHADOW_TEST_DATABASE_URL to run PostgreSQL integration tests")
    with psycopg.connect(url, autocommit=True, row_factory=dict_row) as conn:
        with conn.transaction(force_rollback=True):
            conn.execute("SELECT pg_advisory_xact_lock(734920261)")
            existing = conn.execute(
                "SELECT nspname FROM pg_namespace WHERE nspname IN ('quant_ledger', 'app_web', 'nba_ledger')"
            ).fetchone()
            if existing:
                pytest.fail("SHADOW_TEST_DATABASE_URL must point to an empty test database")
            yield conn


@pytest.fixture
def ledger(database):
    initialize(database)
    return LedgerRepository(database)


@pytest.fixture
def intent():
    return OrderIntent(sport="NBA", event_id="game-1", market_type="ML",
                       selection="Home", model_fair_prob=Decimal("0.57"),
                       market_prior_prob=Decimal("0.53"), target_price=Decimal("0.50"),
                       order_type="MAKER", risk_units=Decimal("1.00"), model_version="test-v1")


@pytest.mark.parametrize("statement", [
    "UPDATE quant_ledger.order_intents SET target_price = 0.49",
    "DELETE FROM quant_ledger.order_intents",
    "UPDATE quant_ledger.order_events SET reason = 'changed'",
    "DELETE FROM quant_ledger.order_events",
    "TRUNCATE quant_ledger.order_events",
])
def test_ledger_rejects_mutation(ledger, intent, statement):
    intent_id = ledger.log_order_intent(intent)
    ledger.log_order_event(intent_id, "RESTING")
    with pytest.raises(psycopg.errors.RaiseException, match="quant_ledger is strictly append-only"):
        with ledger.conn.transaction():
            ledger.conn.execute(statement)


@pytest.mark.parametrize("status, price", [("EXPIRED", Decimal("0.49")), ("FILLED", None)])
def test_fill_price_requires_filled_status(ledger, intent, status, price):
    intent_id = ledger.log_order_intent(intent)
    with pytest.raises(psycopg.errors.CheckViolation) as error:
        with ledger.conn.transaction():
            ledger.log_order_event(intent_id, status, price)
    assert error.value.diag.constraint_name == "order_event_fill_price_matches_status"


def test_shadow_report_compares_fill_and_latest_matching_market(ledger, intent):
    expired = ledger.log_order_intent(intent)
    winner = ledger.log_order_intent(intent)
    for intent_id in (expired, winner):
        ledger.log_order_event(intent_id, "RESTING", reason="maker_posted")
    ledger.log_order_event(expired, "EXPIRED", reason="tipoff_expired")
    fill_id = ledger.log_order_event(winner, "FILLED", Decimal("0.49"), reason="maker_crossed")
    market = dict(sport=intent.sport, event_id=intent.event_id, market_type=intent.market_type,
                  selection=intent.selection)
    ledger.log_closing_snapshot(ClosingSnapshot(**market, sharp_closing_fair_prob=Decimal("0.51")))
    ledger.log_closing_snapshot(ClosingSnapshot(**market, sharp_closing_fair_prob=Decimal("0.54")))
    ledger.log_closing_snapshot(ClosingSnapshot(**market, line_value=Decimal("-3"),
                                                sharp_closing_fair_prob=Decimal("0.70")))
    ledger.log_settlement(Settlement(**market, outcome="LOSS"))
    ledger.log_settlement(Settlement(**market, outcome="WIN"))
    ledger.log_settlement(Settlement(**market, line_value=Decimal("-3"), outcome="VOID"))

    rows = {row["intent_id"]: row for row in ledger.conn.execute(
        "SELECT * FROM quant_ledger.shadow_performance_report"
    )}
    assert len(rows) == 2
    assert rows[expired]["order_status"] == "EXPIRED"
    assert rows[expired]["clv_delta"] is None
    assert rows[expired]["exact_pnl_units"] == Decimal("0.00")
    assert rows[winner]["order_event_id"] == fill_id
    assert rows[winner]["target_price"] == Decimal("0.50")
    assert rows[winner]["clv_delta"] == Decimal("0.05")
    assert round(rows[winner]["exact_pnl_units"], 4) == Decimal("1.0408")


@pytest.mark.parametrize("outcome, pnl", [(None, None), ("LOSS", "-1.00"), ("PUSH", "0"), ("VOID", "0"),
                                         ("WIN", "0.97")])
def test_filled_pnl_branches(ledger, intent, outcome, pnl):
    order_id = ledger.log_order_intent(intent)
    ledger.log_order_event(order_id, "FILLED", Decimal("0.50"), taker_fee_paid=Decimal("0.03"))
    if outcome:
        ledger.log_settlement(Settlement(sport="NBA", event_id="game-1",
                                         market_type="ML", selection="Home", outcome=outcome))
    result = ledger.conn.execute("SELECT exact_pnl_units FROM quant_ledger.shadow_performance_report").fetchone()
    assert result["exact_pnl_units"] == (Decimal(pnl) if pnl is not None else None)


def test_resting_query_filters_after_selecting_latest_status(ledger, intent):
    nba_order = ledger.log_order_intent(intent)
    nfl_order = ledger.log_order_intent(replace(intent, sport="NFL"))
    ledger.log_order_intent(intent)  # No lifecycle event yet.
    closed = ledger.log_order_intent(intent)
    for intent_id in (nba_order, nfl_order, closed):
        ledger.log_order_event(intent_id, "RESTING", reason="maker_posted")
    ledger.log_order_event(closed, "CANCELLED")
    assert {row.intent_id for row in ledger.get_open_resting_intents()} == {nba_order, nfl_order}
    [row] = ledger.get_open_resting_intents("NBA")
    assert row.intent_id == nba_order and row.intent == intent
    assert row.event_ts >= row.created_at and row.reason == "maker_posted"


def test_schema_reinstall_and_trading_role_permissions(ledger, intent):
    initialize(ledger.conn)
    with ledger.conn.transaction(force_rollback=True):
        ledger.conn.execute("SET LOCAL ROLE trading_bot_role")
        order_id = ledger.log_order_intent(intent)
        ledger.log_order_event(order_id, "RESTING")
        assert ledger.get_open_resting_intents()[0].intent_id == order_id
        assert ledger.conn.execute("SELECT count(*) AS n FROM quant_ledger.shadow_performance_report").fetchone()["n"] == 1
        for query in ("UPDATE quant_ledger.order_intents SET target_price = 0.4",
                      "DELETE FROM quant_ledger.order_events", "TRUNCATE quant_ledger.settlements",
                      "SELECT * FROM app_web.users"):
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                with ledger.conn.transaction():
                    ledger.conn.execute(query)


@pytest.fixture
def sqlite_source(tmp_path):
    path = tmp_path / "sportsaid.db"
    with sqlite3.connect(path) as conn:
        conn.executescript("""
            CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT, password_hash TEXT, created_at TEXT);
            CREATE TABLE support_tickets (id INTEGER PRIMARY KEY, user_email TEXT, subject TEXT,
                category TEXT, message TEXT, created_at TEXT, status TEXT);
            CREATE TABLE saved_picks (id INTEGER PRIMARY KEY, user_id INTEGER, game_id INTEGER,
                league TEXT, market TEXT, selection TEXT, odds_american INTEGER,
                stake_cents INTEGER, notes TEXT, created_at TEXT);
            INSERT INTO users VALUES (42, 'user@example.test', 'stored-hash', '2026-11-15T20:30:00');
            INSERT INTO support_tickets VALUES (3, 'user@example.test', 'Subject', 'Help',
                'Example', '2026-11-15T16:30:00-04:00', 'open');
            INSERT INTO saved_picks VALUES (7, 42, 300, 'NBA', 'ML', 'Home', -110,
                125, NULL, '2026-11-15T20:30:00Z');
        """)
    return path


def test_source_is_read_only_and_requires_existing_file(sqlite_source):
    before = sqlite_source.read_bytes()
    assert read_source(sqlite_source)["users"][0]["id"] == 42
    assert sqlite_source.read_bytes() == before
    missing = sqlite_source.with_name("missing.db")
    with pytest.raises(FileNotFoundError):
        read_source(missing)
    assert not missing.exists()


def test_import_orphan_is_rejected_before_postgres_access(sqlite_source):
    with sqlite3.connect(sqlite_source) as conn:
        conn.execute("UPDATE saved_picks SET user_id = 999")
    with pytest.raises(ValueError, match="orphan user_id"):
        migrate(None, sqlite_source)


def test_web_import_preserves_ids_and_mutable_changes(ledger, sqlite_source):
    with ledger.conn.cursor(row_factory=tuple_row) as cursor:
        cursor.execute("SELECT count(*) FROM app_web.users")
        assert cursor.fetchone() == (0,)
    # The importer supports a default psycopg connection and a test connection
    # with a dict row factory.
    assert migrate(ledger.conn, sqlite_source, dry_run=True) == {
        "users": 1, "support_tickets": 1, "saved_picks": 1,
    }
    assert ledger.conn.execute("SELECT * FROM app_web.users").fetchone() is None
    assert migrate(ledger.conn, sqlite_source, batch_size=1) == {
        "users": 1, "support_tickets": 1, "saved_picks": 1,
    }
    user = ledger.conn.execute("SELECT * FROM app_web.users").fetchone()
    assert isinstance(user["id"], UUID)
    assert user["legacy_sqlite_id"] == 42
    assert user["created_at"] == datetime(2026, 11, 15, 20, 30, tzinfo=timezone.utc)
    assert ledger.conn.execute("SELECT user_id FROM app_web.saved_picks").fetchone()["user_id"] == user["id"]
    ledger.conn.execute("UPDATE app_web.support_tickets SET status = 'closed'")
    assert migrate(ledger.conn, sqlite_source) == {"users": 0, "support_tickets": 0, "saved_picks": 0}
    assert ledger.conn.execute("SELECT id FROM app_web.users").fetchone()["id"] == user["id"]
    assert ledger.conn.execute("SELECT status FROM app_web.support_tickets").fetchone()["status"] == "closed"
    ledger.conn.execute("DELETE FROM app_web.users")
    assert ledger.conn.execute("SELECT * FROM app_web.saved_picks").fetchone() is None


def test_upgrade_preserves_legacy_settlements_and_web_ids(database, sqlite_source):
    from nba.ledger import db as legacy

    database.execute("CREATE SCHEMA nba_ledger")
    database.execute("""CREATE TABLE nba_ledger.migrations
        (version integer PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT clock_timestamp())""")
    database.execute("INSERT INTO nba_ledger.migrations (version) VALUES (1)")
    database.execute((PROJECT_ROOT / "nba/tests/fixtures/ledger_v1.sql").read_text())
    legacy.initialize(database)
    run_id = legacy.start_run(database, "grade", {})
    observed_at = database.execute("SELECT clock_timestamp() AS observed_at").fetchone()["observed_at"]
    packet = {
        "event_id": "legacy-game", "market_slug": "original", "observed_at": observed_at,
        "scheduled_start": observed_at + timedelta(hours=1), "pregame": True,
        "long_team": "Home", "short_team": "Away", "long_price": Decimal("0.49"),
        "short_price": Decimal("0.52"), "long_shares": None, "short_shares": None,
        "raw_event": {}, "raw_market": {}, "raw_book": {},
    }
    snapshot_id = legacy.save_snapshot(database, run_id, packet)
    legacy.save_prediction(database, run_id=run_id, snapshot_id=snapshot_id, packet=packet,
                           forecast={"long_win_probability": Decimal("0.55"), "abstain": False},
                           inputs={}, raw_response={}, source="model", model="test", version="v1")
    assert legacy.save_settlement(database, run_id, "original", {"slug": "original", "settlement": 1})
    user_id = uuid4()
    database.execute("""INSERT INTO quant_ledger.users (id, legacy_sqlite_id, email, password_hash)
        VALUES (%s, 42, 'user@example.test', 'stored-hash')""", (user_id,))

    initialize(database)
    assert database.execute("SELECT id FROM app_web.users").fetchone()["id"] == user_id
    assert migrate(database, sqlite_source)["users"] == 0
    assert database.execute("SELECT user_id FROM app_web.saved_picks").fetchone()["user_id"] == user_id
    assert not legacy.save_settlement(database, run_id, "original", {"slug": "original", "settlement": 1})
    assert legacy.report(database)[0]["result"] == "long_win"
    assert legacy.save_settlement(database, run_id, "original", {"slug": "original", "settlement": 0})
    assert legacy.tracked_markets(database, unsettled_only=True) == []
    assert legacy.report(database)[0]["result"] == "short_win"
    assert database.execute("SELECT count(*) AS n FROM quant_ledger.legacy_settlements").fetchone()["n"] == 2
    assert database.execute("SELECT count(*) AS n FROM quant_ledger.settlements").fetchone()["n"] == 0


def test_legacy_initializer_can_run_after_oms(ledger):
    from nba.ledger import db as legacy

    legacy.initialize(ledger.conn)
    assert legacy.report(ledger.conn) == []
    assert ledger.conn.execute("SELECT to_regclass('quant_ledger.users') AS old_users").fetchone()["old_users"] is None
    with pytest.raises(psycopg.errors.RaiseException, match="strictly append-only"):
        with ledger.conn.transaction():
            ledger.conn.execute("DELETE FROM quant_ledger.migrations")


def test_five_table_import_routes_web_rows_after_oms(ledger, sqlite_source):
    from migrate_db import build_batches, read_source as read_legacy, write_batches
    from nba.ledger import db as legacy

    legacy.initialize(ledger.conn)
    with sqlite3.connect(sqlite_source) as conn:
        conn.executescript("""
            CREATE TABLE events (event_id TEXT, league TEXT, commence_time TEXT, home TEXT, away TEXT);
            CREATE TABLE prices (event_id TEXT, book TEXT, market TEXT, outcome TEXT,
                                 line REAL, odds_american INTEGER, as_of TEXT);
            INSERT INTO events VALUES ('external', 'NBA', '2026-11-15T20:30:00Z', 'Home', 'Away');
            INSERT INTO prices VALUES ('external', 'example', 'h2h', 'Home', NULL, -110,
                                       '2026-11-15T20:00:00Z');
        """)
    write_batches(ledger.conn, build_batches(read_legacy(sqlite_source), assume_naive_utc=True))
    assert ledger.conn.execute("SELECT legacy_sqlite_id FROM app_web.users").fetchone()["legacy_sqlite_id"] == 42
    assert ledger.conn.execute("""SELECT e.source_event_id FROM quant_ledger.prices p
        JOIN quant_ledger.events e USING (event_id)""").fetchone()["source_event_id"] == "external"
