"""PostgreSQL-backed dashboard and API routes for the shadow ledger."""
from decimal import Decimal
from uuid import UUID

from flask import Blueprint, current_app, g, jsonify, render_template
import psycopg
from psycopg.rows import dict_row

from shared.ledger.db import connect


blueprint = Blueprint("shadow", __name__)


def database_url():
    return current_app.config.get("DATABASE_URL")


def get_pg():
    if "postgres" not in g:
        g.postgres = connect(database_url())
        g.postgres.row_factory = dict_row
    return g.postgres


def _mode():
    return current_app.config["SHADOW_MODE"]


def _json_row(row):
    return {
        key: float(val) if isinstance(val, Decimal)
        else str(val) if isinstance(val, UUID)
        else val.isoformat() if hasattr(val, "isoformat")
        else val
        for key, val in row.items()
    }


class ShadowReader:
    def __init__(self, conn, mode):
        self.conn, self.mode = conn, mode

    def healthy(self):
        return self.conn.execute("""
            SELECT to_regclass('quant_ledger.clv_audit_report') IS NOT NULL AS ready
        """).fetchone()["ready"]

    def opportunities(self):
        rows = self.conn.execute("""
            SELECT forecast_id, sport, provider_event_id AS event_id, venue_slug, selection,
                   starts_at, observed_at, baseline_observed_at, market_ask,
                   fair_prob AS shin_fair, base_prob AS quantitative_probability,
                   model_prob AS judged_probability, model_prob - market_ask AS edge,
                   kelly_fraction, judge_status, details
            FROM quant_ledger.shadow_forecasts
            WHERE mode = %s AND starts_at > clock_timestamp() AND intent_id IS NOT NULL
            ORDER BY edge DESC, observed_at DESC, forecast_id
            LIMIT 200
        """, (self.mode,)).fetchall()
        return [_json_row(row) for row in rows]

    def audit(self):
        with self.conn.transaction():
            self.conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            metrics = self.conn.execute("""
                SELECT count(*) AS picks,
                       count(pnl_units) AS settled,
                       count(clv_delta) AS with_closing_line,
                       avg(clv_delta) AS average_clv, coalesce(sum(clv_delta), 0) AS cumulative_clv,
                       count(*) FILTER (WHERE outcome = 'WIN')::numeric
                         / nullif(count(*) FILTER (WHERE outcome IN ('WIN', 'LOSS')), 0) AS hit_rate,
                       coalesce(sum(pnl_units), 0) AS pnl_units
                FROM quant_ledger.clv_audit_report WHERE mode = %s
            """, (self.mode,)).fetchone()
            picks = self.conn.execute("""
                SELECT forecast_id, sport, selection, starts_at, observed_at, entry_price, entry_fair,
                       closing_fair, closing_observed_at, closing_books, clv_delta, outcome, settled_at,
                       contract_payout, pnl_units, risk_units, judge_status
                FROM quant_ledger.clv_audit_report WHERE mode = %s
                ORDER BY starts_at DESC, forecast_id
                LIMIT 200
            """, (self.mode,)).fetchall()
        return {"metrics": _json_row(metrics), "picks": [_json_row(row) for row in picks]}


@blueprint.get("/api/health")
def health():
    try:
        ready = ShadowReader(get_pg(), _mode()).healthy() if database_url() else False
    except (psycopg.Error, RuntimeError):
        ready = False
    return jsonify(status="ok" if ready else "unavailable", database="postgresql", mode=_mode()), 200 if ready else 503


@blueprint.get("/api/opportunities")
def opportunities():
    if not database_url():
        return jsonify(error="PostgreSQL unavailable"), 503
    return jsonify(mode=_mode(), opportunities=ShadowReader(get_pg(), _mode()).opportunities())


@blueprint.get("/api/clv-audit")
def clv_audit():
    if not database_url():
        return jsonify(error="PostgreSQL unavailable"), 503
    return jsonify(mode=_mode(), **ShadowReader(get_pg(), _mode()).audit())


@blueprint.errorhandler(psycopg.Error)
def database_error(_error):
    return jsonify(error="PostgreSQL unavailable"), 503


def dashboard():
    try:
        reader = ShadowReader(get_pg(), _mode())
        return render_template("shadow.html", mode=_mode(), opportunities=reader.opportunities(),
                               audit=reader.audit())
    except psycopg.Error:
        return render_template("shadow.html", mode=_mode(), unavailable=True), 503


def close_pg(_error):
    conn = g.pop("postgres", None)
    if conn is not None:
        conn.close()
