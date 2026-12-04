"""Player availability and exposure forecasts for Stage 3 U08 part 1.

The shipped backtest approximates future contribution by first-half
minutes times per-90, which assumes a player keeps the same exposure.
This module estimates availability and participation from past matches
only, so intrinsic per-90 value and predicted future total exposure
stay separate quantities:

* participation rate: share of the team matches the player appeared in,
* mean minutes when played,
* predicted future minutes over a horizon of team matches,
* expected total value: intrinsic per-90 times predicted minutes over 90.

No function here accepts second-half selections or future minutes: the
only inputs are past per-match minutes and the list of team matches,
and ``exposure_before_cutoff`` drops any row dated after a cutoff.
"""

from __future__ import annotations

import pandas as pd


def exposure_before_cutoff(frame: pd.DataFrame, cutoff: str,
                           date_col: str = "match_date") -> pd.DataFrame:
    """Keep only rows dated strictly before the cutoff."""
    if date_col not in frame.columns:
        raise ValueError(
            f"frame has no {date_col!r} column to apply the cutoff to")
    return frame[frame[date_col] < cutoff].copy()


def player_exposure_history(player_match_minutes: pd.DataFrame,
                            team_match_ids) -> pd.DataFrame:
    """Per-player availability from past per-match minutes only.

    ``player_match_minutes`` carries one row per player per match with
    columns player_id, match_id, minutes. ``team_match_ids`` lists every
    match the team played in the window, including matches the player
    missed. A player counts as having played a match only when minutes
    are strictly positive. Players with no rows are absent from the
    result; callers needing explicit zeros must union a roster first.
    """
    required = ["player_id", "match_id", "minutes"]
    missing = [c for c in required if c not in player_match_minutes.columns]
    if missing:
        raise ValueError(
            f"player_match_minutes is missing columns: {missing}")
    team_matches = list(dict.fromkeys(team_match_ids))
    n_team = len(team_matches)
    if n_team == 0:
        raise ValueError("team_match_ids is empty")
    if (player_match_minutes["minutes"] < 0).any():
        raise ValueError("minutes must not be negative")
    rows = player_match_minutes[
        player_match_minutes["match_id"].isin(set(team_matches))].copy()
    played = rows[rows["minutes"] > 0]
    grouped = played.groupby("player_id")["minutes"]
    n_played = grouped.size()
    mean_when_played = grouped.mean()
    total_minutes = grouped.sum()
    out = pd.DataFrame({
        "player_id": n_played.index,
        "n_team_matches": n_team,
        "n_played": n_played.to_numpy(dtype=int),
        "participation_rate": (n_played / n_team).to_numpy(dtype=float),
        "mean_minutes_when_played": mean_when_played.to_numpy(dtype=float),
        "mean_minutes_per_team_match": (
            total_minutes / n_team).to_numpy(dtype=float),
    }).sort_values("player_id").reset_index(drop=True)
    return out


def predict_exposure(history: pd.DataFrame,
                     n_future_matches: int) -> pd.DataFrame:
    """Predicted future minutes from past availability only.

    predicted minutes = participation rate times mean minutes when
    played times the number of future team matches. The horizon is a
    count of team matches, not a claim about which matches those are.
    """
    missing = [c for c in ("participation_rate", "mean_minutes_when_played")
               if c not in history.columns]
    if missing:
        raise ValueError(f"history is missing columns: {missing}")
    if n_future_matches < 0:
        raise ValueError(
            f"n_future_matches must not be negative, got {n_future_matches}")
    out = history.copy()
    out["predicted_minutes"] = (
        out["participation_rate"] * out["mean_minutes_when_played"]
        * float(n_future_matches))
    return out


def expected_total_value(per90, predicted_minutes):
    """Expected total VAEP: intrinsic per-90 times predicted minutes / 90.

    Accepts scalars or pandas Series; keeps the per-90 value and the
    exposure forecast as separate factors so either can change alone.
    """
    return per90 * predicted_minutes / 90.0
