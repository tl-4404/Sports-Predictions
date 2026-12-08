"""Run the pre-slate shadow capture and post-slate CLV audit."""
import argparse
from datetime import datetime, time, timedelta, timezone
from decimal import Decimal, InvalidOperation
import json
import logging
import os
from pathlib import Path
import re
from time import sleep
from zoneinfo import ZoneInfo

import numpy as np
import requests

from mlb.models.prediction.game_scores import simulate_matchup as simulate_mlb
from nba.models.simulation.possessions import simulate_matchup as simulate_nba
from shared.data_fetching import polymarket
from shared.data_fetching.sportsbooks import OddsAPIClient, SharpSportsbook
from shared.forecasting.engine import ForecastEngine
from shared.forecasting.judge import BoundedJudge
from shared.forecasting.matchup import Matchup, QualitativeContext, TeamProfile, iso_datetime
from shared.forecasting.neural import WinModel
from shared.ledger.db import connect, initialize
from shared.ledger.shadow import EntryQuote, ShadowRepository
from shared.paths import PROJECT_ROOT


LOGGER = logging.getLogger(__name__)
JOBS = {"post_slate_clv_audit": time(5), "morning_baseline_capture": time(10)}
DEFAULT_MODEL = PROJECT_ROOT / "nba/saved_models/shadow_win_fixture.json"


def utcnow():
    return datetime.now(timezone.utc)


def _tokens(team):
    return tuple(re.findall(r"[a-z0-9]+", team.casefold()))


def _team_match(venue, sportsbook):
    part, full = _tokens(venue), _tokens(sportsbook)
    return bool(part) and full[-len(part):] == part


def _match_event(market, starts_at, sharp_events):
    teams = tuple(side["team"]["name"] for side in market["marketSides"])
    candidates = []
    for sharp in sharp_events:
        if abs(sharp.starts_at - starts_at) > timedelta(minutes=15):
            continue
        fits = [(_team_match(team, sharp.home), _team_match(team, sharp.away)) for team in teams]
        if fits in ([(True, False), (False, True)], [(False, True), (True, False)]):
            candidates.append((sharp, {team: fit[0] for team, fit in zip(teams, fits)}))
    return candidates[0] if len(candidates) == 1 else None


class LiveFeed:
    def __init__(self, sharp, *, profiles=None, clock=utcnow):
        self.sharp, self.profiles, self.clock = sharp, profiles, clock

    def _inputs(self, sport, sharp, starts_at, observed_at):
        datum = self.profiles.get(sharp.event_id, {}) if self.profiles else {}
        as_of = iso_datetime(datum["as_of"]) if datum else observed_at
        if as_of > observed_at:
            datum, as_of = {}, observed_at
        context = {key: tuple(values) for key, values in datum.get("context", {}).items()}
        return Matchup(sport, sharp.event_id, starts_at, as_of, sharp.home, sharp.away,
                       TeamProfile(**datum.get("home_profile", {})),
                       TeamProfile(**datum.get("away_profile", {}))), QualitativeContext(**context)

    def capture(self, sport, start, stop):
        sharp_events = self.sharp.live(sport, start, stop, clock=self.clock)
        if not sharp_events:
            return
        failures = 0
        for event, market, starts_at in polymarket.discover_moneylines(sport, start, stop):
            matched = _match_event(market, starts_at, sharp_events)
            if not matched:
                continue
            sharp, home_by_team = matched
            cutoff = min(starts_at, sharp.starts_at)
            if self.clock() >= cutoff:
                continue
            try:
                entry = polymarket.executable_moneyline(event, market)
            except (requests.RequestException, ValueError):
                failures += 1
                continue
            observed = self.clock()
            if (observed >= cutoff or sharp.observed_at > observed
                    or observed - sharp.observed_at > self.sharp.maximum_age):
                continue
            quotes = [
                EntryQuote(market["slug"], is_long, home_by_team[team], ask, sharp.fair_home,
                           observed, sharp.observed_at, sharp.bookmakers, sharp.source_quotes)
                for team, is_long, ask in entry if ask is not None
            ]
            if quotes:
                matchup, context = self._inputs(sport, sharp, cutoff, observed)
                yield matchup, context, quotes
        if failures:
            raise RuntimeError(f"{failures} {sport} venue quotes could not be read")

    def close(self, row):
        close = self.sharp.close(row["sport"], row["provider_event_id"], row["starts_at"])
        if close is None or (close.home, close.away) != (row["details"]["home"], row["details"]["away"]):
            return None
        fair = close.fair_home if row["details"]["home_selection"] else 1 - close.fair_home
        return fair, close.observed_at, close.bookmakers

    def settlement(self, row):
        official = polymarket.fetch_market_settlement(row["venue_slug"])
        if official is None:
            return None
        payout = Decimal(str(official["settlement"]))
        if not payout.is_finite() or not 0 <= payout <= 1:
            raise ValueError("Official settlement payout must be between zero and one dollar")
        return payout if row["venue_long"] else 1 - payout


def make_engine(*, offline=False):
    from shared.forecasting.judge import StubProvider

    checkpoint = os.getenv("SHADOW_TORCH_CHECKPOINT") if not offline else None
    portable = (os.getenv("SHADOW_MODEL_EXPORT") or str(DEFAULT_MODEL)) if not offline else str(DEFAULT_MODEL)
    model = WinModel(checkpoint=checkpoint) if checkpoint else WinModel(portable=portable)
    return ForecastEngine({
        "NBA": lambda matchup, **kw: simulate_nba(matchup, **kw).home_win_probability,
        "MLB": lambda matchup, **kw: float(np.mean(np.greater(*simulate_mlb(matchup, **kw)))),
    }, model, BoundedJudge(StubProvider() if offline else None))


def morning_baseline_capture(repo, feed, engine, mode, now, slate_end, *, n_sims=10000):
    count = errors = 0
    for sport in ("NBA", "MLB"):
        try:
            for matchup, context, quotes in feed.capture(sport, now, slate_end):
                if not repo.has_quotes(mode, matchup, quotes):
                    forecast = engine.predict(matchup, context, n_sims=n_sims)
                    count += repo.record(mode, matchup, context, forecast, quotes)
        except (requests.RequestException, RuntimeError, ValueError, KeyError) as error:
            LOGGER.warning("Capture failed for %s (%s)", sport, type(error).__name__)
            errors += 1
    return {"forecast_rows": count, "errors": errors}


def post_slate_clv_audit(repo, feed, mode, now):
    counts = {"closing_snapshots": 0, "settlements": 0, "errors": 0}
    for row in repo.pending(mode, now):
        if row["closing_fair"] is None:
            try:
                closing = feed.close(row)
            except (requests.RequestException, RuntimeError, ValueError, KeyError) as error:
                LOGGER.warning("Closing lookup failed for %s (%s)", row["provider_event_id"], type(error).__name__)
                counts["errors"] += 1
            else:
                if closing is not None:
                    counts["closing_snapshots"] += repo.append_close(row, *closing)
        if row["outcome"] is None:
            try:
                payout = feed.settlement(row)
            except (requests.RequestException, ValueError, InvalidOperation, KeyError) as error:
                LOGGER.warning("Settlement lookup failed for %s (%s)", row["venue_slug"], type(error).__name__)
                counts["errors"] += 1
            else:
                if payout is not None:
                    counts["settlements"] += repo.append_settlement(row, payout)
    return counts


def _run(job, mode, now, tz):
    with connect() as conn:
        repo = ShadowRepository(conn)
        today = now.astimezone(tz).date()
        if job in repo.completed_jobs(mode, today):
            return {"already_completed": True}
        if mode == "live":
            profiles = os.getenv("SHADOW_MATCHUP_PROFILES")
            data = json.loads(Path(profiles).read_text(encoding="utf-8")) if profiles else None
            feed = LiveFeed(SharpSportsbook(OddsAPIClient()), profiles=data)
        else:
            from scripts.seed_demo import DemoFeed
            feed = DemoFeed()
        if job == "morning_baseline_capture":
            end = datetime.combine(today + timedelta(days=1), time(5), tz).astimezone(timezone.utc)
            results = morning_baseline_capture(repo, feed, make_engine(offline=mode == "demo"), mode, now, end)
        else:
            results = post_slate_clv_audit(repo, feed, mode, now)
        if not results.get("errors"):
            repo.complete_job(mode, today, job)
        return results


def main():
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=["daemon", "init-db", *JOBS])
    parser.add_argument("--mode", choices=["live", "demo"], default=os.getenv("SHADOW_MODE", "demo"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tz = ZoneInfo(os.getenv("SHADOW_TIMEZONE", "America/New_York"))

    if args.job == "init-db":
        with connect() as conn:
            initialize(conn)
        return 0
    if args.job != "daemon":
        result = _run(args.job, args.mode, utcnow(), tz)
        print(json.dumps(result))
        return int(bool(result.get("errors")))

    while True:
        now = utcnow()
        local = now.astimezone(tz)
        try:
            with connect() as conn:
                completed = ShadowRepository(conn).completed_jobs(args.mode, local.date())
            for job, scheduled in JOBS.items():
                if scheduled <= local.time() and job not in completed:
                    try:
                        LOGGER.info("%s %s", job, _run(job, args.mode, now, tz))
                    except Exception as error:
                        LOGGER.error("%s failed (%s); will retry", job, type(error).__name__)
        except Exception as error:
            LOGGER.error("Scheduler could not read job state (%s); will retry", type(error).__name__)
        sleep(60)


if __name__ == "__main__":
    raise SystemExit(main())
