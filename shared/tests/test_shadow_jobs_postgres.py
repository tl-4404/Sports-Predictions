from datetime import datetime, timedelta, timezone
from decimal import Decimal

import psycopg
import pytest

from scheduler import make_engine, morning_baseline_capture, post_slate_clv_audit
from scripts.seed_demo import DemoFeed
from shared.ledger.db import initialize
from shared.ledger.shadow import ShadowRepository
from shared.tests.test_ledger_schema import database  # pytest fixture


def test_scheduled_jobs_idempotent_and_pre_tip_clv(database):
    initialize(database)
    repo, feed, engine = ShadowRepository(database), DemoFeed(), make_engine(offline=True)
    audit_at = datetime.now(timezone.utc)
    morning = audit_at - timedelta(days=1)
    slate_end = morning + timedelta(hours=16)

    assert morning_baseline_capture(repo, feed, engine, "demo", morning, slate_end, n_sims=500)["forecast_rows"] == 4
    assert morning_baseline_capture(repo, feed, engine, "demo", morning, slate_end, n_sims=500)["forecast_rows"] == 0
    pending = repo.pending("demo", audit_at)
    assert len(pending) == 2
    assert repo.append_close(pending[0], Decimal(".99"), pending[0]["starts_at"], ("bad",)) is False

    assert post_slate_clv_audit(repo, feed, "demo", audit_at) == {
        "closing_snapshots": 2, "settlements": 2, "errors": 0,
    }
    assert not repo.pending("demo", audit_at)
    assert post_slate_clv_audit(repo, feed, "demo", audit_at) == {
        "closing_snapshots": 0, "settlements": 0, "errors": 0,
    }
    by_sport = {row["sport"]: row for row in database.execute("SELECT * FROM quant_ledger.clv_audit_report")}
    assert by_sport["NBA"]["clv_delta"] == Decimal(".07")
    assert by_sport["MLB"]["clv_delta"] == Decimal("-.03")
    assert by_sport["NBA"]["pnl_units"].quantize(Decimal(".000001")) == Decimal(".016364")
    assert by_sport["MLB"]["pnl_units"] == Decimal("-.02")

    # The view itself must guard the cutoff even when an alternate writer bypasses the repository.
    database.execute("""
        INSERT INTO quant_ledger.closing_snapshots
        (snapshot_id, sport, event_id, market_type, selection, sharp_closing_fair_prob, source_observed_at)
        SELECT gen_random_uuid(), 'NBA', forecast_id::text, 'MONEYLINE', selection, .99, starts_at
        FROM quant_ledger.clv_audit_report WHERE sport = 'NBA'
    """)
    assert database.execute("""
        SELECT clv_delta FROM quant_ledger.clv_audit_report WHERE sport = 'NBA'
    """).fetchone()["clv_delta"] == Decimal(".07")

    for table, column in (("shadow_forecasts", "selection"), ("closing_snapshots", "selection"),
                          ("settlements", "selection"), ("order_intents", "selection"),
                          ("order_events", "reason")):
        for statement in (f"DELETE FROM quant_ledger.{table}",
                          f"UPDATE quant_ledger.{table} SET {column} = 'tampered'"):
            with pytest.raises(psycopg.errors.RaiseException, match="append-only"), database.transaction():
                database.execute(statement)
