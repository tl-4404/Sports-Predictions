"""Append and read automated shadow forecasts using the existing OMS."""
from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Decimal
from uuid import NAMESPACE_URL, uuid5

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from shared.betting.scanner import price_opportunity
from shared.forecasting.engine import Forecast
from shared.forecasting.matchup import Matchup, QualitativeContext
from shared.ledger.db import LedgerRepository, OrderIntent


def _identity(*parts):
    return uuid5(NAMESPACE_URL, repr(("sportsaid-shadow-v1", *parts)))


@dataclass(frozen=True)
class EntryQuote:
    venue_slug: str
    venue_long: bool
    home: bool
    ask: Decimal
    fair_home: Decimal
    observed_at: datetime
    baseline_observed_at: datetime
    bookmakers: tuple[str, ...]
    source_quotes: tuple[tuple[str, str, str, str], ...] = ()


class ShadowRepository:
    def __init__(self, conn):
        self.conn = conn
        self.ledger = LedgerRepository(conn)

    def _rows(self, sql, values=()):
        with self.conn.cursor(row_factory=dict_row) as cursor:
            return cursor.execute(sql, values).fetchall()

    @staticmethod
    def _forecast_id(mode, matchup, quote):
        selection = matchup.home if quote.home else matchup.away
        return _identity(mode, matchup.sport, matchup.event_id, quote.venue_slug, selection)

    def has_quotes(self, mode, matchup, quotes):
        ids = {self._forecast_id(mode, matchup, quote) for quote in quotes}
        recorded = self._rows("""
            SELECT forecast_id FROM quant_ledger.shadow_forecasts WHERE forecast_id = ANY(%s)
        """, (list(ids),))
        return len(recorded) == len(ids)

    def record(self, mode, matchup: Matchup, context: QualitativeContext,
               forecast: Forecast, quotes: list[EntryQuote], *, minimum_edge=Decimal(".03")):
        """Atomically record both audited sides and simulated fills for approved sides."""
        inserted = 0
        with self.conn.transaction():
            for quote in sorted(quotes, key=lambda item: (item.venue_slug, item.venue_long)):
                selection = matchup.home if quote.home else matchup.away
                forecast_id = self._forecast_id(mode, matchup, quote)
                # Serialize retries for the same immutable observation before creating its intent.
                # A stable lock order is established by the two venue sides.
                self.conn.execute("SELECT pg_advisory_xact_lock(%s)", (
                    int.from_bytes(forecast_id.bytes[:8], "big", signed=True),
                ))
                if self.conn.execute("""SELECT 1 FROM quant_ledger.shadow_forecasts
                                      WHERE forecast_id = %s""", (forecast_id,)).fetchone():
                    continue
                if not matchup.as_of <= quote.observed_at < matchup.starts_at:
                    raise ValueError("An executable quote must postdate the matchup inputs and precede start")
                if mode == "live" and self._rows(
                    "SELECT clock_timestamp() >= %s AS started", (matchup.starts_at,)
                )[0]["started"]:
                    continue
                opportunity = price_opportunity(
                    forecast, home=quote.home, market_ask=quote.ask, minimum_edge=minimum_edge,
                )
                fair = quote.fair_home if quote.home else 1 - quote.fair_home
                intent_id = None
                if opportunity.is_positive_ev:
                    intent_id = self.ledger.log_order_intent(OrderIntent(
                        sport=matchup.sport, event_id=str(forecast_id), market_type="MONEYLINE",
                        selection=selection, model_fair_prob=opportunity.model_prob,
                        market_prior_prob=fair, target_price=quote.ask, order_type="TAKER",
                        risk_units=opportunity.kelly_fraction, model_version=forecast.model_version,
                        book_best_ask=quote.ask, process_notes="Hypothetical fill at captured ask",
                    ))
                    self.ledger.log_order_event(intent_id, "FILLED", quote.ask, reason="SHADOW_AT_ASK")

                detail = Jsonb({
                    "home": matchup.home, "away": matchup.away, "home_selection": quote.home,
                    "model_version": forecast.model_version, "sharp_books": quote.bookmakers,
                    "sharp_source_quotes": [
                        {"book": book, "observed_at": observed, "home_odds": home, "away_odds": away}
                        for book, observed, home, away in quote.source_quotes
                    ],
                    "neural_home": forecast.neural_home, "simulated_home": forecast.simulated_home,
                    "quantitative_home": forecast.quantitative_home, "judged_home": forecast.judged_home,
                    "judge": asdict(forecast.judge), "context": asdict(context),
                    "features_as_of": matchup.as_of.isoformat(),
                    "home_profile": asdict(matchup.home_profile),
                    "away_profile": asdict(matchup.away_profile),
                })
                self.conn.execute("""
                    INSERT INTO quant_ledger.shadow_forecasts
                        (forecast_id, intent_id, mode, sport, provider_event_id, venue_slug, venue_long,
                         selection, starts_at, observed_at, baseline_observed_at, market_ask, fair_prob,
                         base_prob, model_prob, kelly_fraction, judge_status, details)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """, (forecast_id, intent_id, mode, matchup.sport, matchup.event_id, quote.venue_slug,
                          quote.venue_long, selection, matchup.starts_at, quote.observed_at,
                          quote.baseline_observed_at, quote.ask, fair,
                          Decimal(str(forecast.quantitative_home)) if quote.home
                          else 1 - Decimal(str(forecast.quantitative_home)), opportunity.model_prob,
                          opportunity.kelly_fraction, forecast.judge.decision, detail))
                inserted += 1
        return inserted

    def pending(self, mode, now):
        return self._rows("""
            SELECT a.forecast_id, a.sport, a.provider_event_id, a.venue_slug, a.selection,
                   a.starts_at, a.observed_at, f.venue_long, f.details, a.closing_fair, a.outcome
            FROM quant_ledger.clv_audit_report a
            JOIN quant_ledger.shadow_forecasts f USING (forecast_id)
            WHERE a.mode = %s AND a.starts_at <= %s AND (a.closing_fair IS NULL OR a.outcome IS NULL)
            ORDER BY a.starts_at, a.forecast_id
        """, (mode, now))

    def append_close(self, row, fair, observed_at, bookmakers):
        if not row["observed_at"] <= observed_at < row["starts_at"]:
            return False
        result = self.conn.execute("""
            INSERT INTO quant_ledger.closing_snapshots
                (snapshot_id, sport, event_id, market_type, selection, sharp_closing_fair_prob,
                 source_observed_at, source_books)
            VALUES (%s, %s, %s, 'MONEYLINE', %s, %s, %s, %s)
            ON CONFLICT (snapshot_id) DO NOTHING
        """, (_identity(str(row["forecast_id"]), "close", observed_at.isoformat(), str(fair)),
              row["sport"], str(row["forecast_id"]), row["selection"], fair, observed_at,
              list(bookmakers)))
        return bool(result.rowcount)

    def append_settlement(self, row, payout):
        outcome = "WIN" if payout == 1 else "LOSS" if payout == 0 else "VOID"
        result = self.conn.execute("""
            INSERT INTO quant_ledger.settlements
                (settlement_id, sport, event_id, market_type, selection, outcome, contract_payout)
            VALUES (%s, %s, %s, 'MONEYLINE', %s, %s, %s)
            ON CONFLICT (settlement_id) DO NOTHING
        """, (_identity(str(row["forecast_id"]), "settlement", str(payout)), row["sport"],
              str(row["forecast_id"]), row["selection"], outcome, payout))
        return bool(result.rowcount)

    def completed_jobs(self, mode, slate_date):
        return {row["job"] for row in self._rows("""
            SELECT job FROM quant_ledger.scheduled_job_runs WHERE mode = %s AND slate_date = %s
        """, (mode, slate_date))}

    def complete_job(self, mode, slate_date, job):
        self.conn.execute("""
            INSERT INTO quant_ledger.scheduled_job_runs (mode, slate_date, job)
            VALUES (%s, %s, %s) ON CONFLICT DO NOTHING
        """, (mode, slate_date, job))
