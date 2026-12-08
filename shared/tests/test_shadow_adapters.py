from datetime import datetime, timedelta, timezone
from decimal import Decimal
from unittest.mock import Mock

from scheduler import LiveFeed
from shared.data_fetching import polymarket
from shared.data_fetching.sportsbooks import OddsAPIClient, SharpSportsbook


AT = datetime(2026, 4, 2, 15, tzinfo=timezone.utc)
START = AT + timedelta(hours=3)
SPORTSBOOK = {
    "id": "odds-id", "home_team": "Boston Celtics", "away_team": "Brooklyn Nets",
    "commence_time": START.isoformat(),
}
VENUE_MARKET = {
    "slug": "aec-nba-bkn-bos-offline", "active": True,
    "sportsMarketTypeV2": "SPORTS_MARKET_TYPE_MONEYLINE",
    "sportsMarketType": "basketball_team_full_game_winner",
    "marketSides": [{"team": {"name": "Nets"}, "long": True, "tradable": True},
                    {"team": {"name": "Celtics"}, "long": False, "tradable": True}],
}
VENUE_EVENT = {"id": 123, "active": True, "startTime": START.isoformat(), "markets": [VENUE_MARKET]}


def _event(observed):
    return {
        **SPORTSBOOK, "bookmakers": [
            {"key": "pinnacle", "last_update": observed.isoformat(),
             "markets": [{"key": "h2h", "outcomes": [
                 {"name": "Brooklyn Nets", "price": 140}, {"name": "Boston Celtics", "price": -160},
             ]}]},
        ],
    }


def test_market_feed_matches_teams_and_uses_executable_prices(monkeypatch):
    client = Mock(spec=OddsAPIClient)
    client.get.return_value = [_event(AT - timedelta(minutes=1))]
    monkeypatch.setattr(polymarket, "fetch_league_events", lambda *_a, **_kw: {"events": [VENUE_EVENT]})
    monkeypatch.setattr(polymarket, "fetch_market_bbo", lambda slug: {
        "marketSlug": slug, "state": "MARKET_STATE_OPEN",
        "bestBid": {"value": "0.445", "currency": "USD"},
        "bestAsk": {"value": "0.47", "currency": "USD"},
    })
    feed = LiveFeed(SharpSportsbook(client), clock=lambda: AT)
    (matchup, _, quotes), = feed.capture("NBA", AT - timedelta(seconds=1), START + timedelta(hours=1))
    assert matchup.home == "Boston Celtics"
    assert quotes[0].ask == Decimal(".47") and not quotes[0].home
    assert quotes[1].ask == Decimal(".555") and quotes[1].home
    assert quotes[1].fair_home > Decimal(".59")
    assert client.get.call_args.kwargs["bookmakers"] == "pinnacle,circasports"

    monkeypatch.setattr(polymarket, "fetch_market_settlement", lambda slug: {"slug": slug, "settlement": 0})
    assert feed.settlement({"venue_slug": VENUE_MARKET["slug"], "venue_long": False}) == 1


def test_sharp_historical_snapshot_strictly_pre_tip():
    client = Mock(spec=OddsAPIClient)
    provider = SharpSportsbook(client)
    snapshot = START - timedelta(minutes=4)
    client.get.return_value = {"timestamp": snapshot.isoformat(), "data": _event(snapshot)}
    closing = provider.close("NBA", "odds-id", START)
    assert closing.observed_at == snapshot
    assert closing.bookmakers == ("pinnacle",)
    assert client.get.call_args.kwargs["date"] == (START - timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    client.get.return_value = {"timestamp": START.isoformat(), "data": _event(snapshot)}
    assert provider.close("NBA", "odds-id", START) is None
    client.get.return_value = {"timestamp": snapshot.isoformat(), "data": _event(START)}
    assert provider.close("NBA", "odds-id", START) is None
