"""Shared The Odds API transport for league-specific sportsbook adapters."""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import os

import requests

from shared.betting.devig import shin_devig
from shared.forecasting.matchup import iso_datetime

BASE_URL = "https://api.the-odds-api.com/v4"


class OddsAPIClient:
    def __init__(self, api_key=None, base_url=BASE_URL, timeout=20):
        self.api_key = api_key or os.getenv("ODDS_API_KEY")
        if not self.api_key:
            raise RuntimeError("Set ODDS_API_KEY in your environment/.env")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def get(self, path, **params):
        params["apiKey"] = self.api_key
        response = requests.get(
            f"{self.base_url}/{path.lstrip('/')}", params=params,
            timeout=self.timeout,
        )
        if response.status_code == 401:
            raise RuntimeError(
                "The Odds API rejected the key. Note: player props require a "
                "paid plan — the free tier only serves featured markets."
            )
        response.raise_for_status()
        return response.json()


SPORT_KEYS = {"NBA": "basketball_nba", "MLB": "baseball_mlb"}


def _api_date(value):
    if value.utcoffset() is None:
        raise ValueError("An offset is required for sportsbook timestamps")
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class SharpMoneyline:
    event_id: str
    starts_at: datetime
    home: str
    away: str
    fair_home: Decimal
    observed_at: datetime
    bookmakers: tuple[str, ...]
    source_quotes: tuple[tuple[str, str, str, str], ...]


class SharpSportsbook:
    """Equal-weight consensus across complete, fresh Pinnacle/Circa books."""

    def __init__(self, client, bookmakers=None, maximum_age=timedelta(minutes=25)):
        if bookmakers is None:
            bookmakers = os.getenv("SHADOW_SHARP_BOOKS", "pinnacle,circasports").split(",")
        self.books = tuple(dict.fromkeys(book.strip() for book in bookmakers if book.strip()))
        if not self.books or maximum_age <= timedelta(0):
            raise ValueError("Configure at least one sharp bookmaker and a positive maximum age")
        self.client, self.maximum_age = client, maximum_age

    def _market(self, event, snapshot, *, historical=False):
        start = iso_datetime(event["commence_time"])
        home, away = event["home_team"], event["away_team"]
        accepted = {}
        for book in event.get("bookmakers", ()):
            if book["key"] not in self.books:
                continue
            for market in book.get("markets", ()):
                if market["key"] != "h2h" or len(market.get("outcomes", [])) != 2:
                    continue
                timestamp = market.get("last_update") or book.get("last_update")
                if timestamp is None:
                    continue
                update = iso_datetime(timestamp)
                if (update > snapshot or update >= start
                        or snapshot - update > self.maximum_age):
                    continue
                outcomes = {row["name"]: row["price"] for row in market["outcomes"]}
                if set(outcomes) != {home, away}:
                    continue
                try:
                    fair, _ = shin_devig((outcomes[home], outcomes[away]))
                except ValueError:
                    continue
                existing = accepted.get(book["key"])
                if existing is None or update > existing[1]:
                    accepted[book["key"]] = (
                        Decimal(str(fair)), update, str(outcomes[home]), str(outcomes[away]),
                    )
        if not accepted:
            return None
        fair_home = sum(row[0] for row in accepted.values()) / len(accepted)
        # The historical snapshot establishes when the combined quotes existed.
        observed_at = snapshot if historical else max(row[1] for row in accepted.values())
        odds = tuple((book, accepted[book][1].isoformat(), accepted[book][2], accepted[book][3])
                     for book in sorted(accepted))
        return SharpMoneyline(str(event["id"]), start, home, away, fair_home, observed_at,
                             tuple(sorted(accepted)), odds)

    def live(self, sport, start, stop, *, clock):
        records = self.client.get(
            f"sports/{SPORT_KEYS[sport]}/odds", markets="h2h", oddsFormat="american",
            bookmakers=",".join(self.books), dateFormat="iso",
            commenceTimeFrom=_api_date(start),
            commenceTimeTo=_api_date(stop),
        )
        snapshot = clock()
        return [market for event in records
                if snapshot < iso_datetime(event["commence_time"]) < stop
                if (market := self._market(event, snapshot)) is not None]

    def close(self, sport, event_id, starts_at):
        requested = starts_at - timedelta(seconds=1)
        reply = self.client.get(
            f"historical/sports/{SPORT_KEYS[sport]}/events/{event_id}/odds",
            date=_api_date(requested), markets="h2h",
            oddsFormat="american", bookmakers=",".join(self.books), dateFormat="iso",
        )
        snapshot = iso_datetime(reply["timestamp"])
        event = reply.get("data")
        if (not event or str(event["id"]) != event_id or snapshot > requested
                or starts_at - snapshot > self.maximum_age):
            return None
        if snapshot >= iso_datetime(event["commence_time"]):
            return None
        return self._market(event, snapshot, historical=True)
