"""Player exposure and availability contract for Stage 3 U08 (part 1).

Performance and exposure are estimated separately: intrinsic per-90
value is one thing, predicted future total exposure is another. The
availability and participation estimates used here are derived solely
from past matches, never from second-half selections or future
appearances.

Part 1 defines the past-only quantities and the allowed feature set.
Part 2 builds the forecasting model on top of them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Past-only features an availability estimate may use. Anything that
# needs a later match (a second-half appearance, a future selection)
# is forbidden by the leakage gate in player_value.
ALLOWED_PAST_FEATURES = (
    "past_matches_played",
    "past_matches_available",
    "past_minutes",
    "past_starts",
    "past_minutes_per_match",
    "days_since_last_appearance",
    "past_minutes_trend",
)

FORBIDDEN_FUTURE_FEATURES = (
    "second_half_appearances",
    "future_appearances",
    "future_minutes",
    "future_availability",
    "later_match_selection",
)


def past_participation_rate(past_matches_played,
                            past_matches_available) -> np.ndarray:
    """Share of past matches a player actually appeared in.

    Both counts come from matches already played. A player who sat out
    half the past matches is not assumed available for the future;
    this rate is the past-only participation signal part 2 forecasts
    from.
    """
    played = np.asarray(past_matches_played, dtype=float)
    available = np.asarray(past_matches_available, dtype=float)
    if (available < 0).any() or (played < 0).any():
        raise ValueError("match counts cannot be negative")
    if (played > available).any():
        raise ValueError(
            "matches played cannot exceed matches available")
    return np.where(available > 0, played / np.maximum(available, 1.0),
                    np.nan)


def past_minutes_per_match(past_minutes, past_matches_played) -> np.ndarray:
    """Average minutes per past appearance, past matches only."""
    minutes = np.asarray(past_minutes, dtype=float)
    played = np.asarray(past_matches_played, dtype=float)
    if (minutes < 0).any():
        raise ValueError("minutes cannot be negative")
    return np.where(played > 0, minutes / np.maximum(played, 1.0), 0.0)


def stable_exposure_minutes(train_minutes, n_train_matches: int,
                            n_future_matches: int) -> float:
    """The shipped exposure assumption, stated plainly: the future
    per-match minutes rate equals the past per-match rate, scaled to
    the future match count. This is the baseline part 2 must beat; it
    assumes stable exposure and availability, which is exactly what
    the U08 contract questions.
    """
    if n_train_matches <= 0:
        raise ValueError("training match count must be positive")
    return float(train_minutes) / n_train_matches * n_future_matches


def validate_exposure_features(columns) -> bool:
    """Reject any exposure feature that needs a future match."""
    cols = [str(c).lower() for c in columns]
    bad = [c for c in cols if c in FORBIDDEN_FUTURE_FEATURES]
    if bad:
        raise ValueError(
            "exposure features use future information: "
            f"{sorted(set(bad))}; availability is estimated solely "
            "from past matches"
        )
    return True


def exposure_summary(past: pd.DataFrame) -> pd.DataFrame:
    """Per-player past-only exposure table.

    Input rows are one per player per past match with columns
    player_id, minutes, and appeared (bool). Returns one row per
    player with past matches played, past minutes, past minutes per
    match and the participation rate against matches available (the
    matches in the frame). No future match is read.
    """
    if past.empty:
        return pd.DataFrame(columns=[
            "player_id", "past_matches_played",
            "past_matches_available", "past_minutes",
            "past_minutes_per_match", "past_participation_rate",
        ])
    grouped = past.groupby("player_id").agg(
        past_matches_available=("match_id", "nunique"),
        past_minutes=("minutes", "sum"),
        past_matches_played=("appeared", "sum"),
    ).reset_index()
    grouped["past_minutes_per_match"] = past_minutes_per_match(
        grouped["past_minutes"], grouped["past_matches_played"])
    grouped["past_participation_rate"] = past_participation_rate(
        grouped["past_matches_played"],
        grouped["past_matches_available"])
    return grouped
