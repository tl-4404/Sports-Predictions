"""PostgreSQL access to the shadow OMS. The caller controls transaction boundaries."""
from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Decimal
import os
from typing import Literal
from uuid import UUID, uuid4

from dotenv import load_dotenv
import psycopg
from psycopg.rows import dict_row

from shared.paths import PROJECT_ROOT

Sport = Literal["NBA", "MLB", "NFL", "TENNIS"]
OrderType = Literal["MAKER", "TAKER"]
OrderStatus = Literal["RESTING", "FILLED", "CANCELLED", "EXPIRED"]
Outcome = Literal["WIN", "LOSS", "PUSH", "VOID"]
SCHEMA_PATH = PROJECT_ROOT / "shared" / "ledger" / "schema.sql"


@dataclass(frozen=True, kw_only=True)
class MarketKey:
    sport: Sport
    event_id: str
    market_type: str
    selection: str
    line_value: Decimal | None = None


@dataclass(frozen=True, kw_only=True)
class OrderIntent(MarketKey):
    model_fair_prob: Decimal
    market_prior_prob: Decimal
    target_price: Decimal
    order_type: OrderType
    risk_units: Decimal
    model_version: str
    book_best_bid: Decimal | None = None
    book_best_ask: Decimal | None = None
    book_ask_liquidity_usd: Decimal | None = None
    process_notes: str | None = None


@dataclass(frozen=True, kw_only=True)
class ClosingSnapshot(MarketKey):
    sharp_closing_fair_prob: Decimal
    polymarket_closing_mid: Decimal | None = None


@dataclass(frozen=True, kw_only=True)
class Settlement(MarketKey):
    outcome: Outcome


@dataclass(frozen=True)
class RestingIntent:
    intent_id: UUID
    intent: OrderIntent
    created_at: datetime
    event_ts: datetime
    reason: str | None


def connect(url: str | None = None) -> psycopg.Connection:
    load_dotenv(PROJECT_ROOT / ".env")
    url = url or os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("Set DATABASE_URL to a PostgreSQL connection string")
    return psycopg.connect(url, autocommit=True, connect_timeout=10, options="-c timezone=UTC")


def initialize(conn: psycopg.Connection) -> None:
    """Install or upgrade the schema atomically using a migration administrator."""
    with conn.transaction():
        conn.execute(SCHEMA_PATH.read_text(encoding="utf-8"))


class LedgerRepository:
    """Append trade intents, lifecycle events, closing observations and results."""

    def __init__(self, conn: psycopg.Connection):
        self.conn = conn

    def log_order_intent(self, intent: OrderIntent) -> UUID:
        intent_id = uuid4()
        self.conn.execute(
            """INSERT INTO quant_ledger.order_intents
               (intent_id, sport, event_id, market_type, selection, line_value,
                model_fair_prob, market_prior_prob, target_price, order_type, risk_units,
                book_best_bid, book_best_ask, book_ask_liquidity_usd, model_version, process_notes)
               VALUES (%(intent_id)s, %(sport)s, %(event_id)s, %(market_type)s, %(selection)s,
                       %(line_value)s, %(model_fair_prob)s, %(market_prior_prob)s,
                       %(target_price)s, %(order_type)s, %(risk_units)s, %(book_best_bid)s,
                       %(book_best_ask)s, %(book_ask_liquidity_usd)s, %(model_version)s, %(process_notes)s)""",
            {"intent_id": intent_id, **asdict(intent)},
        )
        return intent_id

    def log_order_event(
        self, intent_id: UUID, order_status: OrderStatus, fill_price: Decimal | None = None, *,
        fill_size_usd: Decimal | None = None, taker_fee_paid: Decimal | None = Decimal("0"),
        reason: str | None = None,
    ) -> UUID:
        """Append a status observation. The fee uses the same units as risk_units."""
        event_id = uuid4()
        self.conn.execute(
            """INSERT INTO quant_ledger.order_events
               (event_id, intent_id, order_status, fill_price, fill_size_usd, taker_fee_paid, reason)
               VALUES (%s, %s, %s, %s, %s, %s, %s)""",
            (event_id, intent_id, order_status, fill_price, fill_size_usd, taker_fee_paid, reason),
        )
        return event_id

    def log_closing_snapshot(self, snapshot: ClosingSnapshot) -> UUID:
        snapshot_id = uuid4()
        self.conn.execute(
            """INSERT INTO quant_ledger.closing_snapshots
               (snapshot_id, sport, event_id, market_type, selection, line_value,
                sharp_closing_fair_prob, polymarket_closing_mid)
               VALUES (%(snapshot_id)s, %(sport)s, %(event_id)s, %(market_type)s, %(selection)s,
                       %(line_value)s, %(sharp_closing_fair_prob)s, %(polymarket_closing_mid)s)""",
            {"snapshot_id": snapshot_id, **asdict(snapshot)},
        )
        return snapshot_id

    def log_settlement(self, settlement: Settlement) -> UUID:
        settlement_id = uuid4()
        self.conn.execute(
            """INSERT INTO quant_ledger.settlements
               (settlement_id, sport, event_id, market_type, selection, line_value, outcome)
               VALUES (%(settlement_id)s, %(sport)s, %(event_id)s, %(market_type)s,
                       %(selection)s, %(line_value)s, %(outcome)s)""",
            {"settlement_id": settlement_id, **asdict(settlement)},
        )
        return settlement_id

    def get_open_resting_intents(self, sport: Sport | None = None) -> list[RestingIntent]:
        with self.conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """SELECT i.*, e.event_ts, e.reason
                   FROM quant_ledger.order_intents i
                   JOIN LATERAL (
                       SELECT order_status, event_ts, reason
                       FROM quant_ledger.order_events
                       WHERE intent_id = i.intent_id
                       ORDER BY event_ts DESC, event_id DESC
                       LIMIT 1
                   ) e ON e.order_status = 'RESTING'
                   WHERE (%(sport)s::text IS NULL OR i.sport = %(sport)s)
                   ORDER BY i.created_at, i.intent_id""",
                {"sport": sport},
            )
            result = []
            for row in cursor:
                intent_id = row.pop("intent_id")
                created_at = row.pop("created_at")
                event_ts = row.pop("event_ts")
                reason = row.pop("reason")
                result.append(RestingIntent(intent_id, OrderIntent(**row), created_at, event_ts, reason))
        return result
