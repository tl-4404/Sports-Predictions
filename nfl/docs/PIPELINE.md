# NFL drive baseline

NFL owns its providers, simulator, artifacts and offline tests. Artifact locations
come from `nfl.paths`; `data/cache`, `data/fixtures` and `data/outputs` follow the
NBA/MLB layout. This baseline uses vectorized NumPy without a Numba dependency.

```bash
.venv/bin/pip install -r nfl/requirements.txt -r requirements-dev.txt
python -m nfl.data_fetching.pbp_builder --seasons 2025 2026
python -m nfl.models.prediction.daily --date 2026-11-16 --dry-run
python -m nba.forward init-db  # Once, if quant_ledger is not initialized
python -m nfl.models.prediction.daily --date 2026-11-16
make test-nfl
```

The builder explicitly loads PBP, schedules and team metadata using
[nflreadpy](https://nflreadpy.nflverse.com/api/load_functions/). It caches PBP and
one row per regulation drive as Parquet, plus `drive_metrics.json`. Only completed
games strictly before the cutoff's UTC calendar date enter the sample. Predictions
reject caches trained through the prediction date or with a cutoff in the future.
`--as-of` accepts a timezone-aware ISO timestamp for historical cache construction.

Drive samples retain joint offensive points, defensive points and possession
duration, including conversions, safeties and return touchdowns. The simulator
mixes offense and opponent defensive samples, each with 50 league-prior drives.
Unknown teams use league samples after resolving full names using cached nflverse
metadata. Missing name mappings fail explicitly. Each simulated game has an
alternating possession state, a shared clock and opposite halftime receivers.
Unfinished drives do not score. Seeded output retains discrete integer margins.
Tied games receive a ten-minute overtime period, with both opening possessions
before sudden death, subject to clock expiry and an opening defensive score.
Winning overtime touchdowns omit an unnecessary conversion. This follows the
[NFL's 2025 overtime change](https://operations.nfl.com/rules-officiating/featured-rules).

The odds adapter uses `shared.data_fetching.sportsbooks.OddsAPIClient` and
`ODDS_API_KEY`, requesting NFL `h2h,spreads,totals`. Each book must supply a complete
two-way quote, matching lines and a provider timestamp no older than 120 seconds.
Started games, three-way markets, invalid prices and mismatched lines are skipped.
Daily dates use America/New_York. At least two distinct books at the same line are
required for a forecast. Each book's pair is de-vigged using shared betting math;
the equally weighted consensus is blended 50/50 with simulation by default
(`--market-weight` changes the market weight). There is no line interpolation.

For spreads the line is the home handicap: home -3 wins when home margin >3.
For totals, Over wins when total score exceeds the line. Simulation returns
unconditional win/loss/push masses. Blending occurs conditional on a non-push
result and preserves push mass. Expected profit includes refunded pushes.

`DATABASE_URL` supplies PostgreSQL, with the existing `NBA_DATABASE_URL` legacy
fallback. The league-neutral persistence functions currently live in
`nba.ledger.db`; NFL reuses those functions without importing an NBA predictor.
Schema initialization remains an explicit operator command. Each daily write is
one transaction appending a run, UUID event/price observations, book/line-specific
snapshots and `source='model'` predictions. Run events retain all empirical inputs
and sample weights for reproducibility. Provider timestamps remain intact.
Existing schema freshness and append-only triggers continue to apply.

The ledger's binary probability column contains **conditional non-push**
probabilities. Inputs and raw responses explicitly record this basis and the
unconditional win/loss/push masses. These sportsbook forecasts must not be graded
using the existing Polymarket settlement/reporting workflow; sportsbook grading
and push-aware performance reporting are future work. Unknown fees and displayed
size prevent paper bets. No wagers are placed.

This is an uncalibrated **regular-season** baseline. Final ties count as pushes,
including two-way moneyline ties. Postseason overtime, field position,
game-script decisions, injuries, weather,
home advantage and explicit kickoff/onside-kick transitions are not modeled.
Key-number tests establish discrete support, not real-market calibration.
`--dry-run` still fetches live odds but never connects to PostgreSQL. JSON output
defaults to `nfl/data/outputs/predictions_YYYY-MM-DD.json`.

Tests mock network calls and exercise the actual shared HTTP adapter, extraction,
simulation, blending and SQL construction with a transactional connection double.
They do not require credentials or a running PostgreSQL server.
To also check real schema constraints and mutation triggers, set
`NFL_TEST_DATABASE_URL` to a dedicated, empty PostgreSQL database and run
`python -m pytest nfl/tests/test_pipeline.py -k real_postgres`. That test refuses
existing ledger schemas and rolls back its entire schema/data transaction.
