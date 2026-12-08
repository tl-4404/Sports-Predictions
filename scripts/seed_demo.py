"""Seed reproducible NBA/MLB shadow opportunities and resolved examples without HTTP."""
import argparse
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from shared.forecasting.matchup import Matchup, QualitativeContext, TeamProfile
from shared.ledger.db import connect, initialize
from shared.ledger.shadow import EntryQuote, ShadowRepository


EXAMPLES = {
    "NBA": ("Boston Celtics", "Brooklyn Nets", ".55", ".58", ".62"),
    "MLB": ("San Diego Padres", "Colorado Rockies", ".51", ".55", ".48"),
}


class DemoFeed:
    def capture(self, sport, start, stop):
        home, away, ask, fair, _ = EXAMPLES[sport]
        tip = min(start + timedelta(hours=8), stop - timedelta(minutes=5))
        if tip <= start:
            return
        key = f"{sport.lower()}-demo-{start.date().isoformat()}"
        matchup = Matchup(sport, key, tip, start, home, away,
                          TeamProfile(1.18, .94), TeamProfile(.89, 1.04))
        context = QualitativeContext(lineup_news=("Projected starters confirmed in the demo fixture.",))
        quotes = [EntryQuote(key, True, True, Decimal(ask), Decimal(fair),
                             start, start - timedelta(minutes=1), ("demo-sharp",)),
                  EntryQuote(key, False, False, 1 - Decimal(ask) + Decimal(".02"), Decimal(fair),
                             start, start - timedelta(minutes=1), ("demo-sharp",))]
        yield matchup, context, quotes

    def close(self, row):
        fair = Decimal(EXAMPLES[row["sport"]][4])
        return (fair if row["details"]["home_selection"] else 1 - fair,
                row["starts_at"] - timedelta(minutes=5), ("demo-sharp",))

    def settlement(self, row):
        if row["starts_at"] + timedelta(hours=4) > datetime.now(timezone.utc):
            return None
        home_won = row["sport"] == "NBA"
        return Decimal(int(home_won == row["details"]["home_selection"]))


def seed(repo, now):
    from scheduler import make_engine, morning_baseline_capture, post_slate_clv_audit

    feed, engine = DemoFeed(), make_engine(offline=True)
    yesterday = now - timedelta(days=1)
    previous = morning_baseline_capture(repo, feed, engine, "demo", yesterday, yesterday + timedelta(hours=18))
    current = morning_baseline_capture(repo, feed, engine, "demo", now, now + timedelta(hours=18))
    audit = post_slate_clv_audit(repo, feed, "demo", now)
    if previous["errors"] or current["errors"] or audit["errors"]:
        raise RuntimeError("Demo seeding was incomplete")
    return {"forecasts": previous["forecast_rows"] + current["forecast_rows"], **audit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-db", action="store_true", help="Install schema using a migration login")
    args = parser.parse_args()
    with connect() as conn:
        if args.init_db:
            initialize(conn)
        print(seed(ShadowRepository(conn), datetime.now(timezone.utc)))


if __name__ == "__main__":
    main()
