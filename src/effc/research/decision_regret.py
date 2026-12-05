"""Decision regret for Stage 3 U09 (part 1).

A squad is only as good as what its players actually produce. This
module defines the decision the rest of U09 measures, in the exact
terms of the contract:

    regret = realised value of the feasible hindsight-optimal squad
             minus realised value of the predicted squad

under the same ex-ante eligible set, budget and positional quotas.
The oracle solves the same MILP the predicted squad is picked with
(``portfolio.select_squad``), so the oracle genuinely upper-bounds
the scored quantity and regret is never negative.

A decision episode is one dated decision: players are rated on
matches strictly before the decision date and scored on the matches
after it. Training episodes come first; test episodes are disjoint
and chronologically later. The hindsight oracle may score an
evaluation window or supply training labels for earlier episodes
only; it never feeds held-out oracle decisions or future player
outcomes into model selection.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from effc.portfolio.portfolio import POS_QUOTA, SQUAD_SIZE, select_squad

DEFAULT_BUDGETS = (300000.0, 500000.0)
#: Early episodes have short training windows, so the shipped
#: 270-minute floor would leave too few eligible players to field a
#: squad. The floor is an episode parameter, recorded on the episode,
#: not a silent change to the shipped rating.
DEFAULT_MIN_MINUTES = 180.0


@dataclass
class DecisionEpisode:
    """One dated squad decision with its past and its future.

    ``train`` holds per-match rows strictly before ``decision_date``;
    ``evaluation`` holds the next ``horizon_matches`` matches at or
    after it. ``players`` is the wage and position frame the eligible
    set is drawn from. ``split`` is "train" or "test".
    """

    episode_id: str
    decision_date: pd.Timestamp
    train: pd.DataFrame
    evaluation: pd.DataFrame
    players: pd.DataFrame
    budgets: tuple[float, ...] = DEFAULT_BUDGETS
    squad_size: int = SQUAD_SIZE
    quota: dict = field(default_factory=lambda: dict(POS_QUOTA))
    horizon_matches: int = 2
    split: str = "train"
    min_minutes: float = DEFAULT_MIN_MINUTES

    @property
    def train_match_ids(self) -> list[int]:
        return sorted(int(i) for i in self.train["match_id"].unique())

    @property
    def eval_match_ids(self) -> list[int]:
        return sorted(int(i) for i in self.evaluation["match_id"].unique())

    @property
    def eligible_ids(self) -> list[int]:
        """Ex-ante eligible set: training minutes at or over the floor.

        Defined from pre-decision data only. A player with no training
        minutes can never be picked, whatever they do later.
        """
        totals = self.train.groupby("player_id")["minutes"].sum()
        eligible = totals[totals >= float(self.min_minutes)].index
        known = set(self.players["player_id"].tolist())
        return sorted(int(i) for i in eligible if int(i) in known)

    def to_dict(self) -> dict:
        return {
            "episode_id": self.episode_id,
            "decision_date": str(pd.to_datetime(self.decision_date).date()),
            "split": self.split,
            "train_match_ids": self.train_match_ids,
            "eval_match_ids": self.eval_match_ids,
            "n_eligible": len(self.eligible_ids),
            "budgets": [float(b) for b in self.budgets],
            "squad_size": int(self.squad_size),
            "quota": {str(k): int(v) for k, v in self.quota.items()},
            "horizon_matches": int(self.horizon_matches),
            "min_minutes": float(self.min_minutes),
        }


def build_episodes(
    vaep_rows: pd.DataFrame,
    players: pd.DataFrame,
    decision_dates,
    horizon_matches: int = 2,
    budgets: tuple[float, ...] = DEFAULT_BUDGETS,
    squad_size: int = SQUAD_SIZE,
    quota: dict | None = None,
    min_minutes: float = DEFAULT_MIN_MINUTES,
    test_start=None,
) -> list[DecisionEpisode]:
    """Build chronologically separated decision episodes.

    ``decision_dates`` must be strictly increasing. Each episode
    rates players on matches strictly before its decision date and
    scores them on the next ``horizon_matches`` matches at or after
    it. Evaluation windows are disjoint across episodes (overlap
    raises). Decision dates at or after ``test_start`` are test
    episodes; earlier ones are training episodes. Every episode must
    have a non-empty training window, a full horizon of evaluation
    matches, and enough eligible players to field a squad under its
    quotas, or the build fails closed instead of silently dropping
    the episode.
    """
    quota = dict(quota) if quota is not None else dict(POS_QUOTA)
    rows = vaep_rows.copy()
    rows["match_date"] = pd.to_datetime(rows["match_date"])
    dates = [pd.to_datetime(d) for d in decision_dates]
    if len(set(dates)) != len(dates) or dates != sorted(dates):
        raise ValueError("decision_dates must be strictly increasing")
    test_start = pd.to_datetime(test_start) if test_start is not None else None
    match_dates = (
        rows.groupby("match_id")["match_date"].first().sort_values()
    )
    episodes: list[DecisionEpisode] = []
    used_eval: set[int] = set()
    for k, date in enumerate(dates):
        train = rows[rows["match_date"] < date].copy()
        if train.empty:
            raise ValueError(f"episode {date.date()}: empty training window")
        upcoming = match_dates[match_dates >= date].index.tolist()
        eval_ids = [int(i) for i in upcoming[: int(horizon_matches)]]
        if len(eval_ids) < int(horizon_matches):
            raise ValueError(
                f"episode {date.date()}: only {len(eval_ids)} evaluation "
                f"matches at or after the decision date, need {horizon_matches}"
            )
        overlap = set(eval_ids) & used_eval
        if overlap:
            raise ValueError(
                f"episode {date.date()}: evaluation matches {sorted(overlap)} "
                "already scored by an earlier episode; evaluation windows "
                "must be disjoint"
            )
        used_eval |= set(eval_ids)
        evaluation = rows[rows["match_id"].isin(eval_ids)].copy()
        split = "test" if test_start is not None and date >= test_start else "train"
        episode = DecisionEpisode(
            episode_id=f"ep{k + 1:02d}",
            decision_date=date,
            train=train,
            evaluation=evaluation,
            players=players,
            budgets=tuple(float(b) for b in budgets),
            squad_size=int(squad_size),
            quota=dict(quota),
            horizon_matches=int(horizon_matches),
            split=split,
            min_minutes=float(min_minutes),
        )
        _check_eligible(episode)
        episodes.append(episode)
    validate_episode_split(episodes)
    return episodes


def _check_eligible(episode: DecisionEpisode) -> None:
    ids = episode.eligible_ids
    if len(ids) < episode.squad_size:
        raise ValueError(
            f"episode {episode.episode_id}: only {len(ids)} eligible "
            f"players, need {episode.squad_size} for a squad"
        )
    pos = episode.players.set_index("player_id").loc[ids]["pos_group"]
    counts = pos.value_counts().to_dict()
    for group, q in episode.quota.items():
        if counts.get(group, 0) < q:
            raise ValueError(
                f"episode {episode.episode_id}: quota needs {q} {group} "
                f"but only {counts.get(group, 0)} are eligible"
            )


def validate_episode(episode: DecisionEpisode) -> bool:
    """Check one episode for leakage: training strictly before the
    decision date, evaluation at or after it, and the eligible set
    drawn from training data only. Returns True when clean."""
    date = pd.to_datetime(episode.decision_date)
    train = episode.train.copy()
    train["match_date"] = pd.to_datetime(train["match_date"])
    evaluation = episode.evaluation.copy()
    evaluation["match_date"] = pd.to_datetime(evaluation["match_date"])
    if (train["match_date"] >= date).any():
        bad = train.loc[train["match_date"] >= date, "match_date"].min()
        raise ValueError(
            f"episode {episode.episode_id}: training rows at or after "
            f"the decision date (earliest {bad.date()}); training "
            "episodes contain only pre-decision data"
        )
    if (evaluation["match_date"] < date).any():
        raise ValueError(
            f"episode {episode.episode_id}: evaluation rows before the "
            "decision date"
        )
    if len(episode.eval_match_ids) != episode.horizon_matches:
        raise ValueError(
            f"episode {episode.episode_id}: evaluation holds "
            f"{len(episode.eval_match_ids)} matches, not "
            f"{episode.horizon_matches}"
        )
    _check_eligible(episode)
    return True


def validate_episode_split(episodes: list[DecisionEpisode]) -> bool:
    """Check a train/test episode set: evaluation windows disjoint,
    and every test episode chronologically later than every training
    episode. Returns True when clean."""
    seen: set[int] = set()
    for episode in episodes:
        overlap = set(episode.eval_match_ids) & seen
        if overlap:
            raise ValueError(
                f"episode {episode.episode_id}: evaluation matches "
                f"{sorted(overlap)} overlap an earlier episode; test "
                "episodes must be disjoint"
            )
        seen |= set(episode.eval_match_ids)
    train_dates = [pd.to_datetime(e.decision_date) for e in episodes
                   if e.split == "train"]
    test_dates = [pd.to_datetime(e.decision_date) for e in episodes
                  if e.split == "test"]
    if train_dates and test_dates and max(train_dates) >= min(test_dates):
        raise ValueError(
            "test episodes must be chronologically later than training "
            f"episodes (latest train {max(train_dates).date()}, earliest "
            f"test {min(test_dates).date()})"
        )
    return True


def episodes_digest(episodes: list[DecisionEpisode]) -> str:
    """Hash binding the episode definitions, so part 2 can verify it
    evaluates on exactly the episodes part 1 built."""
    blob = json.dumps(
        [e.to_dict() for e in episodes], sort_keys=True
    ).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def eligible_frame(episode: DecisionEpisode) -> pd.DataFrame:
    """Ratings-shaped frame over the ex-ante eligible set.

    Columns player_id, pos_group, wage_eur and train_minutes. No
    realised value appears here: values are attached by the caller,
    so the oracle and every policy share one eligible set, one wage
    frame and one set of constraints.
    """
    ids = episode.eligible_ids
    frame = episode.players.set_index("player_id").loc[ids][
        ["pos_group", "wage_eur"]
    ].copy()
    frame["player_id"] = frame.index
    train_minutes = episode.train.groupby("player_id")["minutes"].sum()
    frame["train_minutes"] = frame["player_id"].map(train_minutes).fillna(0.0)
    return frame.reset_index(drop=True)[
        ["player_id", "pos_group", "wage_eur", "train_minutes"]
    ]


def realized_totals(episode: DecisionEpisode) -> pd.Series:
    """Realised total VAEP per eligible player in the evaluation
    window. Players with no evaluation rows realise zero: that is
    the availability miss, scored as zero rather than dropped."""
    totals = episode.evaluation.groupby("player_id")["vaep"].sum()
    out = pd.Series(0.0, index=pd.Index(episode.eligible_ids, name="player_id"),
                    dtype=float, name="realized_total")
    out.loc[totals.index.intersection(out.index)] = totals
    return out


def realized_per90(episode: DecisionEpisode) -> pd.Series:
    """Realised per-90 in the evaluation window, players with
    evaluation minutes only. Players who never appear are absent
    here and reported as unavailable by score_squad."""
    agg = episode.evaluation.groupby("player_id").agg(
        vaep=("vaep", "sum"), minutes=("minutes", "sum")
    )
    agg = agg[agg["minutes"] > 0]
    return (agg["vaep"] / agg["minutes"] * 90.0).rename("realized_per90")


def select_with_values(
    episode: DecisionEpisode, values: pd.Series, budget: float
) -> tuple[pd.DataFrame, float]:
    """Pick a squad by ``values`` under the episode constraints.

    The nominal exact MILP (``portfolio.select_squad``) is retained,
    so inference keeps exact feasibility: same eligible set, same
    budget, same quotas, same squad size for every policy. Returns
    the squad and the solver wall time in seconds. A NaN value fails
    closed inside the MILP validation; a missing eligible player is
    scored as zero by the caller, never silently dropped here.
    """
    frame = eligible_frame(episode)
    frame["value"] = frame["player_id"].map(values)
    if frame["value"].isna().any():
        missing = frame.loc[frame["value"].isna(), "player_id"].tolist()
        raise ValueError(
            f"episode {episode.episode_id}: no predicted value for "
            f"eligible players {missing[:5]}; fill missing values "
            "explicitly before selection"
        )
    start = time.perf_counter()
    squad = select_squad(
        frame, float(budget), squad_size=episode.squad_size,
        quota=dict(episode.quota), value_col="value",
    )
    return squad, time.perf_counter() - start


def oracle_squad(
    episode: DecisionEpisode, budget: float
) -> tuple[pd.DataFrame, float, float]:
    """The feasible hindsight-optimal squad and its realised value.

    The oracle maximises realised totals under the same constraints
    the predicted squad faces, so it upper-bounds the scored
    quantity by construction. Returns the squad, its realised value
    and the solver wall time.
    """
    squad, seconds = select_with_values(
        episode, realized_totals(episode), float(budget)
    )
    value = float(realized_totals(episode).loc[squad["player_id"]].sum())
    return squad, value, seconds


def score_squad(
    episode: DecisionEpisode, selected_ids, budget: float
) -> dict:
    """Realised value and regret of a selected squad at one budget.

    ``selected_ids`` must lie inside the ex-ante eligible set. The
    oracle is solved on the same frame, so regret is the exact gap
    to the best feasible squad the decision could have picked.
    """
    selected = [int(i) for i in selected_ids]
    unknown = sorted(set(selected) - set(episode.eligible_ids))
    if unknown:
        raise ValueError(
            f"episode {episode.episode_id}: selected players {unknown[:5]} "
            "outside the ex-ante eligible set"
        )
    totals = realized_totals(episode)
    value = float(totals.loc[selected].sum()) if selected else 0.0
    _, oracle_value, oracle_seconds = oracle_squad(episode, float(budget))
    eval_ids = set(episode.evaluation["player_id"].unique().tolist())
    return {
        "episode_id": episode.episode_id,
        "split": episode.split,
        "budget": float(budget),
        "n_selected": len(selected),
        "n_unavailable": int(len(set(selected) - eval_ids)),
        "realized_value": value,
        "oracle_value": float(oracle_value),
        "regret": float(oracle_value - value),
        "oracle_solver_seconds": float(oracle_seconds),
    }


def score_predicted_squad(
    episode: DecisionEpisode, values: pd.Series, budget: float
) -> dict:
    """Select by ``values`` and score the picked squad, in one step.

    Returns the score_squad dict plus the picked player ids and the
    policy solver time. The oracle inside score_squad is solved
    under the identical constraints, so the regret is comparable
    across policies by construction.
    """
    squad, seconds = select_with_values(episode, values, float(budget))
    scored = score_squad(episode, squad["player_id"].tolist(), float(budget))
    scored["selected_ids"] = [int(i) for i in squad["player_id"].tolist()]
    scored["solver_seconds"] = float(seconds)
    return scored
