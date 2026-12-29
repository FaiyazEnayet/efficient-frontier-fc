"""Canonical event schema and pluggable match-event source adapters.

Coordinate contract: canonical events preserve the 120x80 acting-team
attacking frame (acting team attacks toward x = 120) so that
``effc.vaep.features.featurize_match`` remains the single place where
coordinates are scaled into the 105x68 SPADL frame.

Existing ``effc.data.statsbomb`` functions are wrapped without changing
their behavior. Additional sources can implement ``EventSourceAdapter``
and register through ``register_event_adapter``.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import pandas as pd

from effc.data import statsbomb

CANONICAL_PITCH_X = 120.0
CANONICAL_PITCH_Y = 80.0

MATCH_COLUMNS = (
    "match_id",
    "competition_id",
    "season_id",
    "season_name",
    "match_date",
    "home_team",
    "away_team",
)

MINUTES_COLUMNS = (
    "match_id",
    "player_id",
    "player",
    "team",
    "position",
    "minutes",
)


@dataclass(frozen=True)
class CanonicalEvent:
    """Normalized on-ball match event in the 120x80 acting-team frame."""

    id: str
    index: int
    period: int
    minute: int
    second: int
    type_name: str
    team_name: str
    player_id: int | None = None
    player_name: str | None = None
    location: tuple[float, float] | None = None
    end_location: tuple[float, float] | None = None
    under_pressure: bool = False
    is_goal: bool = False
    overrun: bool = False
    outcome_name: str | None = None

    def to_statsbomb_dict(self) -> dict[str, Any]:
        """Convert to the dict shape consumed by ``featurize_match``."""
        event: dict[str, Any] = {
            "id": self.id,
            "index": int(self.index),
            "period": int(self.period),
            "minute": int(self.minute),
            "second": int(self.second),
            "type": {"name": self.type_name},
            "team": {"name": self.team_name},
            "under_pressure": bool(self.under_pressure),
        }
        if self.player_id is not None or self.player_name is not None:
            event["player"] = {
                "id": self.player_id,
                "name": self.player_name,
            }
        if self.location is not None:
            event["location"] = [float(self.location[0]), float(self.location[1])]

        if self.type_name == "Pass":
            block: dict[str, Any] = {}
            if self.end_location is not None:
                block["end_location"] = [
                    float(self.end_location[0]),
                    float(self.end_location[1]),
                ]
            if self.outcome_name is not None:
                block["outcome"] = {"name": self.outcome_name}
            if block:
                event["pass"] = block
        elif self.type_name == "Carry":
            if self.end_location is not None:
                event["carry"] = {
                    "end_location": [
                        float(self.end_location[0]),
                        float(self.end_location[1]),
                    ]
                }
        elif self.type_name == "Shot":
            block = {}
            if self.end_location is not None:
                block["end_location"] = [
                    float(self.end_location[0]),
                    float(self.end_location[1]),
                ]
            if self.is_goal:
                block["outcome"] = {"name": "Goal"}
            elif self.outcome_name is not None:
                block["outcome"] = {"name": self.outcome_name}
            if block:
                event["shot"] = block
        elif self.type_name == "Dribble":
            if self.overrun or self.outcome_name is not None:
                block = {}
                if self.overrun:
                    block["overrun"] = True
                if self.outcome_name is not None:
                    block["outcome"] = {"name": self.outcome_name}
                event["dribble"] = block

        return event


def _pair_or_none(raw: Any) -> tuple[float, float] | None:
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        return (float(raw[0]), float(raw[1]))
    return None


def statsbomb_event_to_canonical(event: dict[str, Any]) -> CanonicalEvent:
    """Convert a single raw StatsBomb event dict into ``CanonicalEvent``."""
    tname = (event.get("type") or {}).get("name", "")
    team_name = (event.get("team") or {}).get("name", "")
    player = event.get("player") or {}
    loc = _pair_or_none(event.get("location"))

    end_loc: tuple[float, float] | None = None
    outcome_name: str | None = None
    is_goal = False
    overrun = False

    for key in ("pass", "carry", "shot"):
        block = event.get(key)
        if isinstance(block, dict):
            if end_loc is None and block.get("end_location"):
                end_loc = _pair_or_none(block["end_location"])
            outcome = block.get("outcome")
            if isinstance(outcome, dict) and outcome.get("name"):
                outcome_name = str(outcome["name"])

    if tname == "Shot" and outcome_name == "Goal":
        is_goal = True
    if tname == "Dribble":
        dribble_block = event.get("dribble")
        if isinstance(dribble_block, dict):
            overrun = bool(dribble_block.get("overrun"))
            outcome = dribble_block.get("outcome")
            if isinstance(outcome, dict) and outcome.get("name"):
                outcome_name = str(outcome["name"])

    return CanonicalEvent(
        id=str(event.get("id", "")),
        index=int(event["index"]),
        period=int(event.get("period", 1)),
        minute=int(event.get("minute", 0)),
        second=int(event.get("second", 0)),
        type_name=str(tname),
        team_name=str(team_name),
        player_id=player.get("id"),
        player_name=player.get("name"),
        location=loc,
        end_location=end_loc,
        under_pressure=bool(event.get("under_pressure", False)),
        is_goal=is_goal,
        overrun=overrun,
        outcome_name=outcome_name,
    )


def validate_canonical_events(events: list[CanonicalEvent]) -> None:
    """Validate structural and coordinate invariants for canonical events."""
    seen_indices: set[int] = set()
    for ev in events:
        if not ev.type_name:
            raise ValueError(f"event {ev.id!r} missing type_name")
        if not ev.team_name:
            raise ValueError(f"event {ev.id!r} missing team_name")
        if ev.period < 1:
            raise ValueError(f"event {ev.id!r} has invalid period {ev.period}")
        if ev.index in seen_indices:
            raise ValueError(f"duplicate event index {ev.index}")
        seen_indices.add(ev.index)
        for label, point in (("location", ev.location), ("end_location", ev.end_location)):
            if point is None:
                continue
            x, y = point
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"event {ev.id!r} {label} contains non-finite value: {point}")
            if not (0.0 <= x <= CANONICAL_PITCH_X and 0.0 <= y <= CANONICAL_PITCH_Y):
                raise ValueError(
                    f"event {ev.id!r} {label} out of 120x80 bounds: {point}"
                )


@runtime_checkable
class EventSourceAdapter(Protocol):
    """Protocol implemented by pluggable match-event data sources."""

    name: str

    def list_matches(self) -> pd.DataFrame:
        """Return match metadata with standard ``MATCH_COLUMNS``."""

    def load_events(self, match_id: int) -> list[dict[str, Any]]:
        """Return match events in the 120x80 acting-team dict format."""

    def load_canonical_events(self, match_id: int) -> list[CanonicalEvent]:
        """Return match events normalized to ``CanonicalEvent`` instances."""

    def minutes_played(self, match_id: int) -> pd.DataFrame:
        """Return player minutes with standard ``MINUTES_COLUMNS``."""


class StatsBombAdapter:
    """Adapter wrapping ``effc.data.statsbomb`` with unchanged behavior."""

    name = "statsbomb"

    def __init__(self, pool: list[tuple[int, int]] | None = None) -> None:
        self.pool = pool

    def list_matches(self) -> pd.DataFrame:
        return statsbomb.list_matches(pool=self.pool)

    def load_events(self, match_id: int) -> list[dict[str, Any]]:
        return statsbomb.load_events(match_id)

    def load_canonical_events(self, match_id: int) -> list[CanonicalEvent]:
        raw = self.load_events(match_id)
        return [statsbomb_event_to_canonical(ev) for ev in raw]

    def minutes_played(self, match_id: int) -> pd.DataFrame:
        return statsbomb.minutes_played(match_id)


class FixtureEventAdapter:
    """Offline adapter reading a compact local fixture directory.

    Expected layout:
        <fixture_dir>/matches.json
        <fixture_dir>/events/<match_id>.json
        <fixture_dir>/lineups/<match_id>.json
    """

    name = "fixture"

    def __init__(self, fixture_dir: str | os.PathLike[str]) -> None:
        self.fixture_dir = os.fspath(fixture_dir)

    def _read_json(self, *parts: str) -> Any:
        path = os.path.join(self.fixture_dir, *parts)
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def list_matches(self) -> pd.DataFrame:
        rows = []
        for m in self._read_json("matches.json"):
            season = m.get("season") or {}
            home = m["home_team"]
            away = m["away_team"]
            rows.append(
                {
                    "match_id": int(m["match_id"]),
                    "competition_id": int(m.get("competition_id", 0)),
                    "season_id": int(m.get("season_id", 0)),
                    "season_name": str(m.get("season_name") or season.get("season_name", "")),
                    "match_date": str(m["match_date"]),
                    "home_team": home["home_team_name"] if isinstance(home, dict) else str(home),
                    "away_team": away["away_team_name"] if isinstance(away, dict) else str(away),
                }
            )
        return pd.DataFrame(rows, columns=list(MATCH_COLUMNS)).sort_values("match_date").reset_index(drop=True)

    def load_events(self, match_id: int) -> list[dict[str, Any]]:
        raw = self._read_json("events", f"{int(match_id)}.json")
        if not isinstance(raw, list):
            raise ValueError(f"fixture events for match {match_id} must be a list")
        return raw

    def load_canonical_events(self, match_id: int) -> list[CanonicalEvent]:
        events = [statsbomb_event_to_canonical(ev) for ev in self.load_events(match_id)]
        validate_canonical_events(events)
        return events

    def minutes_played(self, match_id: int) -> pd.DataFrame:
        rows = []
        for team in self._read_json("lineups", f"{int(match_id)}.json"):
            for p in team["lineup"]:
                spans = p.get("positions") or []
                total = 0.0
                pos = None
                for s in spans:
                    pos = pos or s.get("position")
                    total += statsbomb._span_minutes(s.get("from"), s.get("to"))
                rows.append(
                    {
                        "match_id": int(match_id),
                        "player_id": p["player_id"],
                        "player": p["player_name"],
                        "team": team["team_name"],
                        "position": pos,
                        "minutes": total,
                    }
                )
        return pd.DataFrame(rows, columns=list(MINUTES_COLUMNS))


_ADAPTER_REGISTRY: dict[str, type[Any]] = {
    "statsbomb": StatsBombAdapter,
    "fixture": FixtureEventAdapter,
}


def register_event_adapter(name: str, adapter_cls: type[Any]) -> None:
    """Register a custom ``EventSourceAdapter`` implementation by name."""
    key = name.strip().lower()
    if not key:
        raise ValueError("adapter name must be non-empty")
    _ADAPTER_REGISTRY[key] = adapter_cls


def get_event_adapter(source: str = "statsbomb", **kwargs: Any) -> EventSourceAdapter:
    """Instantiate a registered event source adapter by name."""
    key = source.strip().lower()
    if key not in _ADAPTER_REGISTRY:
        available = ", ".join(sorted(_ADAPTER_REGISTRY))
        raise ValueError(f"unknown event source {source!r}; available: {available}")
    return _ADAPTER_REGISTRY[key](**kwargs)
