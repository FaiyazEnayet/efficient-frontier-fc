"""Data loaders and canonical event schema adapters."""

from effc.data.canonical import (
    CANONICAL_PITCH_X,
    CANONICAL_PITCH_Y,
    MATCH_COLUMNS,
    MINUTES_COLUMNS,
    CanonicalEvent,
    EventSourceAdapter,
    FixtureEventAdapter,
    StatsBombAdapter,
    get_event_adapter,
    register_event_adapter,
    statsbomb_event_to_canonical,
    validate_canonical_events,
)

__all__ = [
    "CANONICAL_PITCH_X",
    "CANONICAL_PITCH_Y",
    "MATCH_COLUMNS",
    "MINUTES_COLUMNS",
    "CanonicalEvent",
    "EventSourceAdapter",
    "FixtureEventAdapter",
    "StatsBombAdapter",
    "get_event_adapter",
    "register_event_adapter",
    "statsbomb_event_to_canonical",
    "validate_canonical_events",
]
