"""Timestamped, market-blind inputs shared by both forecasting lanes."""
from dataclasses import dataclass, field
from datetime import datetime
import math
from typing import Literal


@dataclass(frozen=True)
class TeamProfile:
    offense: float = 1.0  # scoring efficiency relative to the league
    defense: float = 1.0  # points/runs allowed relative to the league
    pace: float = 1.0

    def __post_init__(self):
        if not all(math.isfinite(v) and 0.5 <= v <= 1.5
                   for v in (self.offense, self.defense, self.pace)):
            raise ValueError("Team efficiencies and pace must be finite and in [0.5, 1.5]")


@dataclass(frozen=True)
class Matchup:
    sport: Literal["NBA", "MLB"]
    event_id: str
    starts_at: datetime
    as_of: datetime
    home: str
    away: str
    home_profile: TeamProfile = field(default_factory=TeamProfile)
    away_profile: TeamProfile = field(default_factory=TeamProfile)

    def __post_init__(self):
        if (self.sport not in {"NBA", "MLB"} or not self.event_id
                or not self.home or not self.away or self.home == self.away):
            raise ValueError("Matchup requires a supported sport, event ID, and distinct teams")
        if self.as_of.utcoffset() is None or self.starts_at.utcoffset() is None:
            raise ValueError("Matchup timestamps must include an offset")
        if self.as_of >= self.starts_at:
            raise ValueError("Matchup inputs must be available before the scheduled start")


@dataclass(frozen=True)
class QualitativeContext:
    injuries: tuple[str, ...] = ()
    role_changes: tuple[str, ...] = ()
    weather: tuple[str, ...] = ()
    lineup_news: tuple[str, ...] = ()

    def __post_init__(self):
        for notes in (self.injuries, self.role_changes, self.weather, self.lineup_news):
            if (not isinstance(notes, tuple) or len(notes) > 30
                    or any(not isinstance(item, str) or not 0 < len(item.strip()) <= 1000
                           for item in notes)):
                raise ValueError("Qualitative fields require short, nonempty text observations")


def iso_datetime(value):
    timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if timestamp.utcoffset() is None:
        raise ValueError("A timestamp with an offset is required")
    return timestamp
