# SportsAid

SportsAid records paper forecasts for NBA and MLB full-game moneylines. It compares
the model to executable Polymarket US prices and uses sharp sportsbook prices as
an independent benchmark. The MLB Statcast pipeline also prices starter strikeouts,
outs recorded, and earned runs.

## Run the dashboard

```bash
docker compose up --build
```

Open [SportsAid](http://localhost:5000/). Compose starts PostgreSQL, Flask under
Gunicorn, and the scheduler. The default mode seeds deterministic NBA and MLB
fixtures, including upcoming opportunities and settled picks. Demo mode runs
without external API calls. To rerun the seed manually:

```bash
docker compose exec scheduler python -m scripts.seed_demo
```

| Endpoint | Result |
| --- | --- |
| `GET /api/health` | PostgreSQL readiness and active mode |
| `GET /api/opportunities` | Upcoming shadow picks, entry asks, Shin consensus, both forecasting lanes, edge, and Kelly fraction |
| `GET /api/clv-audit` | Cumulative and average CLV, hit rate, paper PnL, and up to 200 recent picks |

### Live paper capture

Set `SHADOW_MODE=live`, `ODDS_API_KEY`, and `SECRET_KEY` in `.env` before starting
Compose. Historical closes require a paid Odds API plan. Set `SHADOW_SHARP_BOOKS`
to choose the independent books. The default uses Pinnacle and Circa when their
quotes are available and fresh. [The Odds API v4 documentation](https://the-odds-api.com/liveapi/guides/v4/index.html)

The daemon runs `morning_baseline_capture` at 10:00 a.m. ET and
`post_slate_clv_audit` at 5:00 a.m. ET. It catches up on the current day's jobs
after restart and retries incomplete runs. Run either job explicitly with
`docker compose exec scheduler python -m scheduler morning_baseline_capture`
or `docker compose exec scheduler python -m scheduler post_slate_clv_audit`.
`deployment/crontab` provides the same timetable for a Cronie deployment.

- **Entry.** The scanner matches identical teams and nearby start times across
  providers. It takes the YES ask or `1 − YES bid` for NO. Sharp consensus is
  the mean of per-book Shin estimates. The math module also provides multiplicative
  and power devigging. For −450/+350, Shin assigns the longshot about 20.20%,
  compared with 21.36% under multiplicative normalization. This is the direction of
  the favorite–longshot correction. Accuracy is evaluated on held-out results.
- **Forecast.** The default ensemble weights simulation at 75% and the neural model
  at 25%. The NBA simulation advances possessions, rebounds, turnovers, clock,
  endgame fouls, and five-minute overtimes across 10,000 games. The MLB moneyline
  simulation advances innings and extra innings. The JSON neural export runs with
  NumPy and matches the included PyTorch fixture. The supplied weights are a
  deterministic fixture. Fit and export production weights from point-in-time
  features with `shared.forecasting.neural.train`. Use `SHADOW_MODEL_EXPORT` for a
  NumPy export or `SHADOW_TORCH_CHECKPOINT` in a runtime that has PyTorch installed.
- **Context and judge.** `SHADOW_MATCHUP_PROFILES` accepts a JSON file keyed by
  sportsbook event ID, available inside the scheduler container. A value can
  supply an offset-bearing `as_of` timestamp, `home_profile` and `away_profile`
  with league-relative `offense`, `defense`, and `pace`, and a `context` object
  with lists for `injuries`, `role_changes`, `weather`, and `lineup_news`.
  Include pregame observations available at that timestamp. Missing profiles use
  league-neutral team inputs. Both lanes receive the same matchup. The judge
  receives the model probability and qualitative context. Market data stays in
  the scanner. The judge can keep the probability, adjust the home probability
  by at most four percentage points, or veto with `PASS`. Set
  `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` to use a provider. With neither key,
  the deterministic judge returns `KEEP`.
- **Ledger and audit.** A 3-point minimum gross edge and quarter Kelly capped at
  2% of bankroll determine paper risk. A shadow fill assumes execution at the
  captured ask. Fees, slippage and market depth are outside the paper PnL model.
  The settlement job reads the venue payout and requests a sharp snapshot
  immediately before the recorded start. CLV is `closing_fair − entry_price`.
  A historical response at or after the start, or before the entry quote, cannot
  contribute to CLV. Missing closes and pending settlements appear as missing
  values. PostgreSQL protects intents, order events, forecasts, closes and
  settlements with mutation-rejection triggers. The audit view calculates PnL
  from the official contract payout, including fractional settlements.

For a non-Compose PostgreSQL installation, set `DATABASE_URL` and run
`python -m scheduler init-db` as a migration administrator. Existing PostgreSQL
installs can rerun that command to add the shadow schema. See the legacy upgrade
steps in [PostgreSQL migration notes](docs/POSTGRES_MIGRATION.md) for older
`nba_ledger` deployments. The preexisting standalone NBA/MLB report scripts
support their local SQLite workflows.

## Build and price MLB pitcher features

```bash
python -m mlb.data_fetching.statcast_features --slate slate.jsonl --output features.parquet pitches.parquet
python -m mlb.models.prediction.pitcher_props features.parquet strikeouts 6.5
```

Use `outs` or `earned_runs` for the other markets. The pricing command defaults
to 1,000 simulations per starter and reports over and under conditional on action,
plus the push probability. The simulator advances plate appearances, count-based
starter hooks, baserunners, and an earned-run approximation using virtual outs.
Non-home-run hits advance existing runners one base.

The feature builder reads the columns listed in `PITCH_COLUMNS` in 100,000-row
Arrow batches by default. It spills date partitions to temporary Parquet and
aggregates one baseball date at a time, so memory follows the largest batch or
date plus compact per-player histories. Features use earlier dates and five
recent appearances. Historical inputs should be point-in-time extracts available
when the slate was observed. Each line of `slate.jsonl` supplies `game_date`,
`game_pk`, `pitcher`, `pitcher_hand`, offset-bearing `observed_at` and
`starts_at`, `lineup_confirmed`, and an ordered nine-item `lineup` of
`{"id": 123, "hand": "R"}` objects. The `environment` object supplies
`park_factor`, `temperature_f`, `wind_mph`, `wind_angle_deg` (0° means blowing
out to center), and `roof_closed`. Features include recent pitch counts, rest,
innings and fatigue, lineup K/BB/ISO/wOBA projections, handedness, pitch mix,
and pitch-weighted whiff and chase rates.

## Walk-forward evaluation

```bash
python -m scripts.run_walk_forward events.jsonl --sims 10000
```

Each input row contains a `matchup` object with `sport`, `event_id`, `home`,
`away`, `as_of`, `starts_at`, and optional team profiles. Include `slate_at`,
`quote_at`, `home_ask`, `away_ask` (one can be null), `home_won`, and
`finalized_at`. Optional fields are `context`, `closing_fair_home`, and
`closing_observed_at`. The runner groups by slate timestamp and refits the
calibration using outcomes finalized strictly before the slate. Brier score and
log-loss use every matchup. ROI uses the resulting paper stakes. Average CLV
uses picks with an eligible close.

## Offline verification

```bash
make install-dev
make test
```

The runner isolates suites and blocks external HTTP and LLM calls. The PyTorch
round trip runs when PyTorch is installed. To exercise PostgreSQL triggers, CLV
arithmetic, and the existing migration and NFL integration tests, point the tests
at an empty disposable database whose login can create schemas and roles. For
example, start a temporary local test server:

```bash
docker run --rm -d --name sportsaid-test-postgres \
  -e POSTGRES_PASSWORD=test_only -e POSTGRES_DB=sportsaid_test \
  -p 127.0.0.1:55432:5432 postgres:17
```

After it is ready:

```bash
export SHADOW_TEST_DATABASE_URL=postgresql://postgres:test_only@127.0.0.1:55432/sportsaid_test
export MIGRATION_TEST_DATABASE_URL="$SHADOW_TEST_DATABASE_URL"
export NFL_TEST_DATABASE_URL="$SHADOW_TEST_DATABASE_URL"
make test
docker stop sportsaid-test-postgres
```
