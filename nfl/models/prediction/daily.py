"""Blend de-vigged consensus priors and drive simulations, then append to quant_ledger.

The existing ledger repository lives under nba.ledger for historical reasons.
No schema migration, NBA model import, live connection or I/O occurs on import.
"""
import argparse
from collections import defaultdict
from datetime import date, datetime, timezone
from decimal import Decimal
import json
import math
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import numpy as np

from nba.ledger import db as ledger
from nba.ledger.domain import content_hash
from nfl.data_fetching.odds import fetch_nfl_odds, paired_markets, timestamp
from nfl.models.simulation.drive_mc import matchup_samples, simulate_game
from nfl.paths import CACHE_DIR, OUTPUT_DIR
from shared.betting.math import american_to_decimal, american_to_prob

VERSION = "nfl_drive_mc_v1"


def blend_probabilities(masses, market_prior, *, market_weight=0.5):
    """Blend conditional non-push probabilities; preserve unconditional push mass."""
    values = [masses[k] for k in ("win", "loss", "push")]
    if (not all(math.isfinite(x) and 0 <= x <= 1 for x in values)
            or not math.isclose(sum(values), 1, abs_tol=1e-9)
            or not math.isfinite(market_prior) or not 0 <= market_prior <= 1
            or not math.isfinite(market_weight) or not 0 <= market_weight <= 1):
        raise ValueError("Invalid probability masses or blend weight")
    decisive = masses["win"] + masses["loss"]
    conditional = masses["win"] / decisive if decisive else market_prior
    blended = market_weight * market_prior + (1 - market_weight) * conditional
    return {"conditional_win": blended, "win": blended * decisive,
            "loss": (1 - blended) * decisive, "push": masses["push"]}


def _append_quotes(conn, run_id, pairs):
    events = {}
    for pair in pairs:
        if pair["event_id"] not in events:
            event_id = events[pair["event_id"]] = uuid4()
            event = pair["event"]
            conn.execute("""INSERT INTO quant_ledger.events
                (event_id,source_event_id,league,commence_time,home,away)
                VALUES (%s,%s,'NFL',%s,%s,%s)""",
                (event_id, pair["event_id"], pair["scheduled_start"], event["home_team"], event["away_team"]))
        for i, (side, odds) in enumerate(zip((pair["first"], pair["second"]), pair["odds"])):
            line = pair["line"]
            if pair["market"] == "spreads" and i == 1:
                line = -line
            conn.execute("""INSERT INTO quant_ledger.prices
                (id,event_id,book,market,outcome,line,odds_american,as_of)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""",
                (uuid4(), events[pair["event_id"]], pair["book"], pair["market"], side,
                 line, odds, pair["observed_at"]))
    ledger.log_event(conn, run_id, "nfl_quotes", {"events": len(events), "paired_markets": len(pairs)})


def _persist(conn, predictions, pairs, config, game_inputs):
    # Reuse the existing transaction-aware PostgreSQL persistence seam.
    with conn.transaction():
        run_id = ledger.start_run(conn, "odds", config, source="nfl_daily", version=VERSION)
        _append_quotes(conn, run_id, pairs)
        ledger.log_event(conn, run_id, "nfl_drive_inputs", game_inputs)
        for row in predictions:
            pair = row["pair"]
            slug = "nfl:" + content_hash([pair["event_id"], pair["book"], pair["market"], pair["line"]])
            packet = {"event_id": pair["event_id"], "market_slug": slug,
                      "scheduled_start": pair["scheduled_start"], "observed_at": pair["observed_at"],
                      "pregame": True, "long_team": pair["first"], "short_team": pair["second"],
                      "long_price": Decimal(str(american_to_prob(pair["odds"][0]))),
                      "short_price": Decimal(str(american_to_prob(pair["odds"][1]))),
                      "long_shares": None, "short_shares": None, "raw_event": pair["event"],
                      "raw_market": pair["raw_market"], "raw_book": pair["raw_book"]}
            snapshot_id = ledger.save_snapshot(conn, run_id, packet)
            output = {k: v for k, v in row.items() if k != "pair"}
            ledger.save_prediction(conn, run_id=run_id, snapshot_id=snapshot_id, packet=packet,
                forecast={"long_win_probability": row["blended"]["conditional_win"],
                          "abstain": row["blended"]["push"] == 1},
                inputs={"config": config, "event_id": pair["event_id"], "market": pair["market"],
                        "line": pair["line"], "market_prior": row["market_prior"],
                        "market_books": row["market_books"], "probability_basis": "conditional_non_push",
                        "push_probability": row["blended"]["push"]}, raw_response=output,
                source="model", model="nfl_drive_mc", version=VERSION)
        ledger.log_event(conn, run_id, "nfl_completed", {"predictions": len(predictions)})
    return str(run_id)


def run_daily(target_date, *, metrics, events=None, client=None, conn=None, dry_run=False,
              n_sims=20000, seed=0, market_weight=0.5, prior_drives=50.0, now=None):
    """Inject odds/connection for offline integration; daily dates use America/New_York."""
    now = timestamp(now or datetime.now(timezone.utc))
    if isinstance(n_sims, bool) or not isinstance(n_sims, int) or n_sims <= 0:
        raise ValueError("n_sims must be a positive integer")
    if not math.isfinite(market_weight) or not 0 <= market_weight <= 1:
        raise ValueError("market_weight must be between zero and one")
    if not math.isfinite(prior_drives) or prior_drives < 0:
        raise ValueError("prior_drives must be finite and nonnegative")
    if (metrics.get("schema_version") != 1
            or date.fromisoformat(metrics["training_through"]) >= target_date
            or timestamp(metrics["cutoff"]) > now):
        raise ValueError("Metrics schema/cutoff is invalid or includes target-day/future games")
    events = fetch_nfl_odds(client) if events is None else events
    pairs = [p for p in paired_markets(events, observed_at=now)
             if p["scheduled_start"].astimezone(ZoneInfo("America/New_York")).date() == target_date]
    grouped = defaultdict(list)
    for pair in pairs:
        grouped[(pair["event_id"], pair["market"], pair["line"])].append(pair)
    simulations, game_inputs, predictions = {}, {}, []
    # Derive a stable, distinct per-game seed without relying on Python's salted hash.
    for (event_id, market, line), quotes in sorted(grouped.items(), key=lambda item: str(item[0])):
        if len({q["book"] for q in quotes}) < 2:
            continue
        if event_id not in simulations:
            event = quotes[0]["event"]
            names = metrics["team_names"]
            try:
                home, away = names[event["home_team"]], names[event["away_team"]]
            except KeyError as exc:
                raise ValueError(f"Missing nflverse team mapping: {exc}") from exc
            hs, hw = matchup_samples(metrics, home, away, prior_drives=prior_drives)
            aws, aw = matchup_samples(metrics, away, home, prior_drives=prior_drives)
            game_seed = int(content_hash([seed, event_id])[:16], 16)
            simulations[event_id] = simulate_game(hs, aws, home_weights=hw, away_weights=aw,
                                                  n_sims=n_sims, seed=game_seed)
            game_inputs[event_id] = {"seed": game_seed, "home": home, "away": away,
                                     "home_samples": hs.tolist(), "home_weights": hw.tolist(),
                                     "away_samples": aws.tolist(), "away_weights": aw.tolist()}
        simulation = simulations[event_id]
        masses = simulation.probabilities(market, line)
        prior = sum(q["fair_probability"] for q in quotes) / len(quotes)
        blended = blend_probabilities(masses, prior, market_weight=market_weight)
        for pair in quotes:
            # Expected profit per unit staked includes the zero-profit push outcome.
            ev = blended["win"] * (american_to_decimal(pair["odds"][0]) - 1) - blended["loss"]
            predictions.append({"event_id": event_id, "market": market, "line": line,
                                "book": pair["book"], "selection": pair["first"],
                                "market_prior": prior, "market_books": sorted(q["book"] for q in quotes),
                                "simulation": masses, "blended": blended, "expected_profit": ev,
                                "home_mean": float(np.mean(simulation.home_scores)),
                                "away_mean": float(np.mean(simulation.away_scores)), "pair": pair})
    config = {"league": "NFL", "date": target_date.isoformat(), "n_sims": n_sims, "seed": seed,
              "market_weight": market_weight, "prior_drives": prior_drives,
              "metrics_sha256": content_hash(metrics), "training_through": metrics["training_through"],
              "overtime": "regular_season_2025_onward", "probability_basis": "conditional_non_push"}
    run_id = None
    if not dry_run and pairs:
        if conn is None:
            with ledger.connect() as connection:
                run_id = _persist(connection, predictions, pairs, config, game_inputs)
        else:
            run_id = _persist(conn, predictions, pairs, config, game_inputs)
    return {"run_id": run_id, "config": config,
            "predictions": [{k: v for k, v in row.items() if k != "pair"} for row in predictions]}


def main(argv=None):
    from dotenv import load_dotenv
    from shared.paths import PROJECT_ROOT
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", type=date.fromisoformat,
                        default=datetime.now(ZoneInfo("America/New_York")).date())
    parser.add_argument("--metrics", type=Path, default=CACHE_DIR / "drive_metrics.json")
    parser.add_argument("--n-sims", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--market-weight", type=float, default=0.5)
    parser.add_argument("--dry-run", action="store_true", help="Fetch and simulate without opening PostgreSQL")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = run_daily(args.date, metrics=json.loads(args.metrics.read_text()), n_sims=args.n_sims,
                       seed=args.seed, market_weight=args.market_weight, dry_run=args.dry_run)
    output = args.output or OUTPUT_DIR / f"predictions_{args.date.isoformat()}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(f"{len(result['predictions'])} forecasts; run={result['run_id']}; output={output}")


if __name__ == "__main__":
    main()
