"""NFL featured-market adapter using the shared sportsbook HTTP transport."""
from datetime import datetime, timezone
import math

import pandas as pd

from shared.betting.math import devig_two_way
from shared.data_fetching.sportsbooks import OddsAPIClient

SPORT = "americanfootball_nfl"
EVENT_COLUMNS = ["event_id", "league", "commence_time", "home", "away"]
PRICE_COLUMNS = ["event_id", "book", "market", "outcome", "line", "odds_american", "as_of"]


def timestamp(value):
    value = datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else value
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Require a timezone-aware timestamp")
    return value.astimezone(timezone.utc)


def fetch_nfl_odds(client=None):
    client = OddsAPIClient() if client is None else client
    events = client.get(f"/sports/{SPORT}/odds", regions="us",
                        markets="h2h,spreads,totals", oddsFormat="american", dateFormat="iso")
    if not isinstance(events, list):
        raise ValueError("NFL odds response must be a list")
    return events


def _price(value):
    if isinstance(value, bool):
        raise ValueError("Boolean is not American odds")
    value = float(value)
    if not math.isfinite(value) or not value.is_integer() or abs(value) < 100:
        raise ValueError("Require finite integer American odds with absolute value >= 100")
    return int(value)


def _line(value):
    if isinstance(value, bool):
        raise ValueError("Boolean is not a line")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Require a finite line")
    return 0.0 if value == 0 else value


def paired_markets(events, *, observed_at=None, max_age_seconds=120):
    """Complete two-way quotes only; line identity is never inferred across books."""
    now = timestamp(observed_at or datetime.now(timezone.utc))
    if not math.isfinite(max_age_seconds) or max_age_seconds < 0:
        raise ValueError("max_age_seconds must be finite and nonnegative")
    pairs, seen = [], set()
    for event in events:
        if event.get("sport_key", SPORT) != SPORT:
            continue
        start = timestamp(event["commence_time"])
        if start <= now:
            continue
        for book in event.get("bookmakers", []):
            for market in book.get("markets", []):
                key = market["key"]
                if key not in ("h2h", "spreads", "totals"):
                    continue
                # Preserve the provider's quote time; receiving an old quote does not refresh it.
                updated = market.get("last_update") or book.get("last_update")
                if not updated:
                    continue
                quote_time = timestamp(updated)
                if not 0 <= (now - quote_time).total_seconds() <= max_age_seconds:
                    continue
                outcomes = market.get("outcomes", [])
                names = (event["home_team"], event["away_team"]) if key != "totals" else ("Over", "Under")
                if len(outcomes) != 2 or {o["name"] for o in outcomes} != set(names):
                    continue  # Three-way moneylines have different tie semantics.
                first, second = (next(o for o in outcomes if o["name"] == name) for name in names)
                try:
                    prices = (_price(first["price"]), _price(second["price"]))
                    line = None if key == "h2h" else _line(first["point"])
                    if key != "h2h":
                        other_line = _line(second["point"])
                        if (key == "spreads" and other_line != -line) or (key == "totals" and other_line != line):
                            continue
                        if key == "totals" and line < 0:
                            continue
                except (KeyError, TypeError, ValueError):
                    continue
                identity = (event["id"], book["key"], key, line)
                if identity in seen:
                    continue
                seen.add(identity)
                pairs.append({"event_id": event["id"], "book": book["key"], "market": key,
                              "line": line, "first": names[0], "second": names[1],
                              "odds": prices, "fair_probability": devig_two_way(*prices)[0],
                              "observed_at": quote_time, "scheduled_start": start,
                              "event": event, "raw_book": book, "raw_market": market})
    return pairs


def normalize_to_frames(events, *, observed_at=None):
    pairs = paired_markets(events, observed_at=observed_at)
    event_rows = [{"event_id": e["id"], "league": "NFL", "commence_time": timestamp(e["commence_time"]),
                   "home": e["home_team"], "away": e["away_team"]} for e in events
                  if e.get("sport_key", SPORT) == SPORT]
    prices = []
    for pair in pairs:
        for side, odds in zip((pair["first"], pair["second"]), pair["odds"]):
            line = pair["line"]
            if pair["market"] == "spreads" and side == pair["second"]:
                line = -line
            prices.append({"event_id": pair["event_id"], "book": pair["book"],
                           "market": pair["market"], "outcome": side, "line": line,
                           "odds_american": odds, "as_of": pair["observed_at"]})
    return (pd.DataFrame(event_rows, columns=EVENT_COLUMNS),
            pd.DataFrame(prices, columns=PRICE_COLUMNS))
