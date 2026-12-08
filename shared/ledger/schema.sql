-- Apply in one transaction, for example with psql --single-transaction.
-- If nba_ledger still exists, run python -m nba.forward init-db first.
-- Installing permissions requires a role administrator on the first run.
SELECT pg_advisory_xact_lock(734920261);

CREATE SCHEMA IF NOT EXISTS quant_ledger;
CREATE SCHEMA IF NOT EXISTS app_web;

DO $$
DECLARE
    web_table text;
BEGIN
    IF to_regnamespace('nba_ledger') IS NOT NULL THEN
        RAISE EXCEPTION 'Upgrade nba_ledger first with python -m nba.forward init-db';
    END IF;

    -- The old report follows the renamed relation by its OID, preserving history.
    IF EXISTS (
        SELECT FROM pg_attribute
        WHERE attrelid = to_regclass('quant_ledger.settlements')
          AND attname = 'market_slug' AND NOT attisdropped
    ) THEN
        ALTER TABLE quant_ledger.settlements RENAME TO legacy_settlements;
    END IF;

    FOREACH web_table IN ARRAY ARRAY['users', 'support_tickets', 'saved_picks'] LOOP
        IF to_regclass(format('quant_ledger.%I', web_table)) IS NOT NULL THEN
            IF to_regclass(format('app_web.%I', web_table)) IS NOT NULL THEN
                RAISE EXCEPTION 'Both schemas contain %; reconcile web data before installing OMS', web_table;
            END IF;
            EXECUTE format('ALTER TABLE quant_ledger.%I SET SCHEMA app_web', web_table);
        END IF;
    END LOOP;
END;
$$;

CREATE TABLE IF NOT EXISTS quant_ledger.order_intents (
    intent_id uuid PRIMARY KEY,
    sport text NOT NULL CHECK (sport IN ('NBA', 'MLB', 'NFL', 'TENNIS')),
    event_id text NOT NULL,
    market_type text NOT NULL,
    selection text NOT NULL,
    line_value numeric,
    model_fair_prob numeric NOT NULL CHECK (model_fair_prob BETWEEN 0 AND 1),
    market_prior_prob numeric NOT NULL CHECK (market_prior_prob BETWEEN 0 AND 1),
    target_price numeric NOT NULL CHECK (target_price > 0 AND target_price < 1),
    order_type text NOT NULL CHECK (order_type IN ('MAKER', 'TAKER')),
    risk_units numeric NOT NULL CHECK (risk_units > 0 AND risk_units < 'Infinity'::numeric),
    book_best_bid numeric,
    book_best_ask numeric,
    book_ask_liquidity_usd numeric,
    model_version text NOT NULL,
    process_notes text,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE TABLE IF NOT EXISTS quant_ledger.order_events (
    event_id uuid PRIMARY KEY,
    intent_id uuid NOT NULL REFERENCES quant_ledger.order_intents(intent_id),
    order_status text NOT NULL CHECK (order_status IN ('RESTING', 'FILLED', 'CANCELLED', 'EXPIRED')),
    fill_price numeric CHECK (fill_price > 0 AND fill_price < 1),
    fill_size_usd numeric,
    taker_fee_paid numeric DEFAULT 0.0,
    reason text,
    event_ts timestamptz NOT NULL DEFAULT clock_timestamp(),
    CONSTRAINT order_event_fill_price_matches_status CHECK (
        (order_status = 'FILLED' AND fill_price IS NOT NULL)
        OR (order_status <> 'FILLED' AND fill_price IS NULL)
    )
);
CREATE INDEX IF NOT EXISTS order_events_latest_idx
    ON quant_ledger.order_events (intent_id, event_ts DESC, event_id DESC);

CREATE TABLE IF NOT EXISTS quant_ledger.closing_snapshots (
    snapshot_id uuid PRIMARY KEY,
    sport text NOT NULL,
    event_id text NOT NULL,
    market_type text NOT NULL,
    selection text NOT NULL,
    line_value numeric,
    sharp_closing_fair_prob numeric NOT NULL CHECK (sharp_closing_fair_prob BETWEEN 0 AND 1),
    polymarket_closing_mid numeric,
    captured_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX IF NOT EXISTS closing_snapshots_latest_idx ON quant_ledger.closing_snapshots
    (sport, event_id, market_type, selection, line_value, captured_at DESC, snapshot_id DESC);

CREATE TABLE IF NOT EXISTS quant_ledger.settlements (
    settlement_id uuid PRIMARY KEY,
    sport text NOT NULL,
    event_id text NOT NULL,
    market_type text NOT NULL,
    selection text NOT NULL,
    line_value numeric,
    outcome text NOT NULL CHECK (outcome IN ('WIN', 'LOSS', 'PUSH', 'VOID')),
    settled_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX IF NOT EXISTS settlements_latest_idx ON quant_ledger.settlements
    (sport, event_id, market_type, selection, line_value, settled_at DESC, settlement_id DESC);

-- Existing OMS deployments had a one-cent lower bound on exchange prices.
ALTER TABLE quant_ledger.order_intents DROP CONSTRAINT IF EXISTS order_intents_target_price_check;
ALTER TABLE quant_ledger.order_intents ADD CONSTRAINT order_intents_target_price_check
    CHECK (target_price > 0 AND target_price < 1);
ALTER TABLE quant_ledger.order_events DROP CONSTRAINT IF EXISTS order_events_fill_price_check;
ALTER TABLE quant_ledger.order_events ADD CONSTRAINT order_events_fill_price_check
    CHECK (fill_price > 0 AND fill_price < 1);

ALTER TABLE quant_ledger.closing_snapshots ADD COLUMN IF NOT EXISTS source_observed_at timestamptz;
ALTER TABLE quant_ledger.closing_snapshots ADD COLUMN IF NOT EXISTS source_books text[];
ALTER TABLE quant_ledger.settlements ADD COLUMN IF NOT EXISTS contract_payout numeric
    CHECK (contract_payout BETWEEN 0 AND 1);

CREATE TABLE IF NOT EXISTS quant_ledger.shadow_forecasts (
    forecast_id uuid PRIMARY KEY,
    intent_id uuid UNIQUE REFERENCES quant_ledger.order_intents(intent_id),
    mode text NOT NULL CHECK (mode IN ('live', 'demo')),
    sport text NOT NULL CHECK (sport IN ('NBA', 'MLB')),
    provider_event_id text NOT NULL,
    venue_slug text NOT NULL,
    venue_long boolean NOT NULL,
    selection text NOT NULL,
    starts_at timestamptz NOT NULL,
    observed_at timestamptz NOT NULL CHECK (observed_at < starts_at),
    baseline_observed_at timestamptz NOT NULL CHECK (baseline_observed_at <= observed_at),
    market_ask numeric NOT NULL CHECK (market_ask > 0 AND market_ask < 1),
    fair_prob numeric NOT NULL CHECK (fair_prob BETWEEN 0 AND 1),
    base_prob numeric NOT NULL CHECK (base_prob BETWEEN 0 AND 1),
    model_prob numeric NOT NULL CHECK (model_prob BETWEEN 0 AND 1),
    kelly_fraction numeric NOT NULL CHECK (kelly_fraction BETWEEN 0 AND 1),
    judge_status text NOT NULL CHECK (judge_status IN ('KEEP', 'ADJUST', 'PASS')),
    details jsonb NOT NULL,
    recorded_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    CHECK (mode <> 'live' OR recorded_at < starts_at),
    CHECK ((judge_status <> 'PASS') OR (intent_id IS NULL AND kelly_fraction = 0)),
    CHECK ((intent_id IS NOT NULL) = (kelly_fraction > 0))
);
CREATE INDEX IF NOT EXISTS shadow_forecasts_board_idx
    ON quant_ledger.shadow_forecasts (mode, starts_at, observed_at DESC);

CREATE TABLE IF NOT EXISTS quant_ledger.scheduled_job_runs (
    job text NOT NULL,
    mode text NOT NULL,
    slate_date date NOT NULL,
    completed_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (job, mode, slate_date)
);

CREATE TABLE IF NOT EXISTS app_web.users (
    id uuid PRIMARY KEY,
    legacy_sqlite_id bigint UNIQUE,
    email text NOT NULL UNIQUE,
    password_hash text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE TABLE IF NOT EXISTS app_web.support_tickets (
    id uuid PRIMARY KEY,
    legacy_sqlite_id bigint UNIQUE,
    user_email text NOT NULL,
    subject text NOT NULL,
    category text NOT NULL,
    message text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    status text NOT NULL DEFAULT 'open'
);

CREATE TABLE IF NOT EXISTS app_web.saved_picks (
    id uuid PRIMARY KEY,
    legacy_sqlite_id bigint UNIQUE,
    user_id uuid NOT NULL REFERENCES app_web.users(id) ON DELETE CASCADE,
    game_id bigint,
    league text,
    market text NOT NULL,
    selection text NOT NULL,
    odds_american integer,
    stake_cents bigint DEFAULT 0,
    notes text,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX IF NOT EXISTS idx_saved_picks_user ON app_web.saved_picks (user_id);

CREATE OR REPLACE FUNCTION quant_ledger.reject_mutation() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'quant_ledger is strictly append-only';
END;
$$;

DO $$
DECLARE
    ledger_table regclass;
BEGIN
    FOR ledger_table IN
        SELECT oid::regclass FROM pg_class
        WHERE relnamespace = 'quant_ledger'::regnamespace AND relkind IN ('r', 'p')
    LOOP
        EXECUTE format('CREATE OR REPLACE TRIGGER immutable_rows BEFORE UPDATE OR DELETE ON %s '
                       'FOR EACH ROW EXECUTE FUNCTION quant_ledger.reject_mutation()', ledger_table);
        EXECUTE format('CREATE OR REPLACE TRIGGER immutable_table BEFORE TRUNCATE ON %s '
                       'FOR EACH STATEMENT EXECUTE FUNCTION quant_ledger.reject_mutation()', ledger_table);
    END LOOP;
END;
$$;

CREATE OR REPLACE VIEW quant_ledger.shadow_performance_report AS
WITH latest_events AS (
    SELECT DISTINCT ON (intent_id) intent_id, event_id, order_status, fill_price,
        fill_size_usd, taker_fee_paid, reason, event_ts
    FROM quant_ledger.order_events
    ORDER BY intent_id, event_ts DESC, event_id DESC
)
SELECT i.*, e.event_id AS order_event_id, e.order_status, e.fill_price,
    e.fill_size_usd, e.taker_fee_paid, e.reason, e.event_ts,
    c.sharp_closing_fair_prob, c.polymarket_closing_mid, c.captured_at,
    s.outcome, s.settled_at,
    CASE WHEN e.order_status = 'FILLED' THEN c.sharp_closing_fair_prob - e.fill_price END AS clv_delta,
    CASE
        WHEN e.order_status <> 'FILLED' OR s.outcome IN ('PUSH', 'VOID') THEN 0.00
        WHEN e.order_status = 'FILLED' AND s.outcome = 'WIN'
            THEN i.risk_units * ((1.0 - e.fill_price) / e.fill_price) - COALESCE(e.taker_fee_paid, 0.0)
        WHEN e.order_status = 'FILLED' AND s.outcome = 'LOSS' THEN -i.risk_units
        ELSE NULL
    END AS exact_pnl_units
FROM quant_ledger.order_intents i
LEFT JOIN latest_events e USING (intent_id)
LEFT JOIN LATERAL (
    SELECT sharp_closing_fair_prob, polymarket_closing_mid, captured_at
    FROM quant_ledger.closing_snapshots c
    WHERE c.sport = i.sport AND c.event_id = i.event_id AND c.market_type = i.market_type
      AND c.selection = i.selection AND c.line_value IS NOT DISTINCT FROM i.line_value
    ORDER BY c.captured_at DESC, c.snapshot_id DESC
    LIMIT 1
) c ON true
LEFT JOIN LATERAL (
    SELECT outcome, settled_at
    FROM quant_ledger.settlements s
    WHERE s.sport = i.sport AND s.event_id = i.event_id AND s.market_type = i.market_type
      AND s.selection = i.selection AND s.line_value IS NOT DISTINCT FROM i.line_value
    ORDER BY s.settled_at DESC, s.settlement_id DESC
    LIMIT 1
) s ON true;

CREATE OR REPLACE VIEW quant_ledger.clv_audit_report AS
SELECT f.forecast_id, i.intent_id, f.mode, f.sport, f.provider_event_id, f.venue_slug,
       f.selection, f.starts_at, f.observed_at, f.market_ask AS entry_price, f.model_prob,
       f.fair_prob AS entry_fair, f.kelly_fraction, f.judge_status, i.risk_units,
       c.sharp_closing_fair_prob AS closing_fair, c.source_observed_at AS closing_observed_at,
       c.source_books AS closing_books, s.outcome, s.settled_at, s.contract_payout,
       c.sharp_closing_fair_prob - f.market_ask AS clv_delta,
       CASE WHEN s.contract_payout IS NOT NULL
            THEN (i.risk_units * s.contract_payout / f.market_ask) - i.risk_units
       END AS pnl_units
FROM quant_ledger.shadow_forecasts f
JOIN quant_ledger.order_intents i ON i.intent_id = f.intent_id
LEFT JOIN LATERAL (
    SELECT c.sharp_closing_fair_prob, c.source_observed_at, c.source_books
    FROM quant_ledger.closing_snapshots c
    WHERE (c.sport, c.event_id, c.market_type, c.selection) =
          (i.sport, i.event_id, i.market_type, i.selection)
      AND c.line_value IS NOT DISTINCT FROM i.line_value
      AND c.source_observed_at >= f.observed_at AND c.source_observed_at < f.starts_at
    ORDER BY c.source_observed_at DESC, c.captured_at DESC, c.snapshot_id DESC
    LIMIT 1
) c ON true
LEFT JOIN LATERAL (
    SELECT s.outcome, s.settled_at, s.contract_payout
    FROM quant_ledger.settlements s
    WHERE (s.sport, s.event_id, s.market_type, s.selection) =
          (i.sport, i.event_id, i.market_type, i.selection)
      AND s.line_value IS NOT DISTINCT FROM i.line_value
      AND s.contract_payout IS NOT NULL AND s.settled_at >= f.starts_at
    ORDER BY s.settled_at DESC, s.settlement_id DESC
    LIMIT 1
) s ON true;

DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'trading_bot_role') THEN
        CREATE ROLE trading_bot_role NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS;
    ELSIF EXISTS (
        SELECT FROM pg_roles WHERE rolname = 'trading_bot_role' AND
            (rolsuper OR rolcreatedb OR rolcreaterole OR rolreplication OR rolbypassrls)
    ) THEN
        RAISE EXCEPTION 'trading_bot_role already exists with elevated privileges';
    END IF;
END;
$$;
GRANT USAGE ON SCHEMA quant_ledger TO trading_bot_role;
REVOKE CREATE ON SCHEMA quant_ledger FROM PUBLIC, trading_bot_role;
REVOKE ALL ON ALL TABLES IN SCHEMA quant_ledger FROM trading_bot_role;
REVOKE UPDATE, DELETE, TRUNCATE ON ALL TABLES IN SCHEMA quant_ledger FROM PUBLIC;
GRANT SELECT, INSERT ON ALL TABLES IN SCHEMA quant_ledger TO trading_bot_role;
REVOKE ALL ON SCHEMA app_web FROM PUBLIC, trading_bot_role;
REVOKE ALL ON ALL TABLES IN SCHEMA app_web FROM PUBLIC, trading_bot_role;
