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


# ---------------------------------------------------------------------------
# Part 2 (Stage 3 U08): the fitted exposure model.
#
# Part 1 defined the past-only quantities. The functions below fit them
# over a window of past matches and project predicted minutes over a
# future horizon, keeping intrinsic per-90 value separate from predicted
# future total exposure.
# ---------------------------------------------------------------------------


def fit_exposure(
    rows: pd.DataFrame, cutoff, horizon_matches: int
) -> pd.DataFrame:
    """Availability per player from past matches only.

    ``rows`` carries match_id, match_date, player_id and minutes and
    must contain only matches strictly before ``cutoff`` (a later row
    raises ValueError). ``horizon_matches`` is the number of future
    matches to project over. Returns one row per player with
    participation_rate, mean_minutes_when_played, pred_minutes and
    pred_appearances, plus the window match count for audit.
    """
    rows = rows.copy()
    rows["match_date"] = pd.to_datetime(rows["match_date"])
    cutoff = pd.to_datetime(cutoff)
    if (rows["match_date"] >= cutoff).any():
        bad = rows.loc[rows["match_date"] >= cutoff, "match_date"].min()
        raise ValueError(
            f"exposure fit received rows at or after the cutoff "
            f"(earliest {bad.date()}); past matches only"
        )
    window_matches = int(rows["match_id"].nunique())
    if window_matches == 0:
        raise ValueError("exposure fit received no past matches")
    appeared = (
        rows[rows["minutes"] > 0]
        .groupby("player_id")
        .agg(
            appearances=("match_id", "nunique"),
            mean_minutes_when_played=("minutes", "mean"),
        )
    )
    players = pd.DataFrame({"player_id": sorted(rows["player_id"].unique())})
    out = players.merge(appeared, on="player_id", how="left")
    out["appearances"] = out["appearances"].fillna(0).astype(int)
    out["mean_minutes_when_played"] = out["mean_minutes_when_played"].fillna(0.0)
    out["participation_rate"] = out["appearances"] / window_matches
    out["pred_appearances"] = out["participation_rate"] * float(horizon_matches)
    out["pred_minutes"] = (
        out["participation_rate"]
        * out["mean_minutes_when_played"]
        * float(horizon_matches)
    )
    out["window_matches"] = window_matches
    return out


def predicted_totals(
    forecast_per90: pd.Series, exposure: pd.DataFrame
) -> pd.DataFrame:
    """Predicted future total VAEP, keeping per-90 and exposure separate.

    Returns one row per player with forecast_per90, pred_minutes and
    pred_total_vaep = forecast_per90 / 90 * pred_minutes. The intrinsic
    rate and the exposure forecast stay visible side by side, so a
    reader can see which half of the prediction is doing the work.
    """
    frame = exposure[["player_id", "pred_minutes"]].copy()
    frame["forecast_per90"] = frame["player_id"].map(forecast_per90)
    frame["pred_total_vaep"] = frame["forecast_per90"] / 90.0 * frame["pred_minutes"]
    return frame
