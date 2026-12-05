"""Decision-aware trainer for Stage 3 U09 (part 1).

The baseline the contract asks for first is deliberately simple:
validated post-hoc player-score reranking, plus a pairwise ranking
loss. Nothing here trains a structured predict-then-optimize
surrogate; that comparison is part 2, and it runs on the episodes
and harness built in part 1.

The incumbent forecast is the shipped rule: fixed-shrink per-90
(k = 900) times stable-exposure minutes, the training per-match
rate scaled to the evaluation horizon. Each reranker takes that
forecast and re-scores players using pre-decision information only:

* identity: the incumbent, unchanged;
* group blend: per-90 pulled toward the position-group target;
* reshrink: the same shrink form at a different strength;
* pairwise ranker: a logistic pairwise ranking loss over players in
  the same position group, trained on the realised totals of earlier
  episodes only, applied as a pure rerank (the base totals are
  reassigned by learned rank, so the value scale never changes).

Rerankers are selected by mean episode regret on validation
episodes, never by per-player error: a reranker that improves
per-player error but picks worse squads loses the selection.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from effc.models import player_exposure as exposure_mod
from effc.models import player_value as pv
from effc.research import decision_regret as regret_mod
from effc.research import policy_evaluation as eval_mod

FIXED_SHRINK_K = pv.ORIGINAL_SHRINK_K
GROUP_BLEND_ALPHAS = (0.25, 0.5, 0.75)
RESHRINK_KS = (90.0, 2700.0)
PAIRWISE_STEPS = 400
PAIRWISE_LR = 0.05


def build_base_forecast(episode) -> dict:
    """Incumbent forecast for one episode: fixed-shrink per-90 and
    stable-exposure totals, from pre-decision rows only.

    Returns per90 and totals Series indexed by eligible player_id,
    plus the context (training minutes, group targets, horizon match
    count) the rerankers reuse. Players outside the eligible set
    are never forecast.
    """
    train = episode.train.merge(
        episode.players[["player_id", "pos_group"]],
        on="player_id", how="left",
    )
    agg = pv.aggregate_players(train)
    agg = agg[agg["player_id"].isin(episode.eligible_ids)].copy()
    targets, _ = pv.group_targets(agg)
    per90 = pv.forecast_fixed_shrink(agg, targets, k=FIXED_SHRINK_K)
    train_minutes = agg.set_index("player_id")["minutes"]
    n_train_matches = int(episode.train["match_id"].nunique())
    pred_minutes = pd.Series(
        {
            pid: exposure_mod.stable_exposure_minutes(
                float(train_minutes.loc[pid]), n_train_matches,
                episode.horizon_matches,
            )
            for pid in per90.index
        },
        name="pred_minutes",
    )
    totals = (per90 / 90.0 * pred_minutes).rename("expected_total")
    return {
        "per90": per90,
        "totals": totals,
        "pred_minutes": pred_minutes,
        "train_minutes": train_minutes,
        "targets": targets,
        "agg": agg,
    }


def rerank_values(base_totals: pd.Series, scores: pd.Series) -> pd.Series:
    """Pure rerank: reassign the base totals by learned rank.

    Players are ordered by ``scores`` (best first) and receive the
    base totals in descending order. The multiset of values is
    unchanged, so the MILP sees the same value scale with a different
    assignment: the reranker can only change *who* is picked, never
    inflate the objective. Ties in scores are broken by the base
    total itself, so a flat score leaves the forecast unchanged.
    """
    order_frame = pd.DataFrame(
        {"score": scores, "base": base_totals}
    ).sort_values(
        ["score", "base"], ascending=False, kind="stable"
    )
    order = order_frame.index.tolist()
    ranked_totals = base_totals.sort_values(
        ascending=False, kind="stable"
    ).to_numpy()
    out = pd.Series(ranked_totals, index=pd.Index(order), name="expected_total")
    return out.reindex(base_totals.index)


class IdentityReranker:
    """Baseline: the incumbent forecast, unchanged."""

    name = "identity"

    def fit(self, episodes) -> "IdentityReranker":
        return self

    def adjust(self, episode, forecast: dict) -> pd.Series:
        return forecast["totals"]

    def predicted_per90(self, episode, forecast: dict) -> pd.Series:
        return forecast["per90"]


class GroupBlendReranker:
    """Blend the per-90 forecast toward the position-group target.

    ``alpha`` is the weight on the group target. A higher alpha
    flattens within-group differences, so expensive near-picks with
    noisy individual rates lose ground to steady group-typical
    players.
    """

    def __init__(self, alpha: float):
        if not 0.0 <= float(alpha) <= 1.0:
            raise ValueError(f"alpha must lie in [0, 1], got {alpha}")
        self.alpha = float(alpha)
        self.name = f"group_blend_{self.alpha:g}"

    def fit(self, episodes) -> "GroupBlendReranker":
        return self

    def predicted_per90(self, episode, forecast: dict) -> pd.Series:
        return (1.0 - self.alpha) * forecast["per90"] + self.alpha * forecast[
            "targets"
        ].reindex(forecast["per90"].index)

    def adjust(self, episode, forecast: dict) -> pd.Series:
        per90 = self.predicted_per90(episode, forecast)
        return (per90 / 90.0 * forecast["pred_minutes"]).rename("expected_total")


class ReshrinkReranker:
    """Re-shrink the per-90 at a different strength ``k``.

    A smaller k trusts observed rates more; a larger k leans harder
    on the group target. The form is the shipped shrink, only the
    strength changes.
    """

    def __init__(self, k: float):
        if float(k) <= 0:
            raise ValueError(f"k must be positive, got {k}")
        self.k = float(k)
        self.name = f"reshrink_k{self.k:g}"

    def fit(self, episodes) -> "ReshrinkReranker":
        return self

    def predicted_per90(self, episode, forecast: dict) -> pd.Series:
        return pv.forecast_fixed_shrink(
            forecast["agg"], forecast["targets"], k=self.k
        )

    def adjust(self, episode, forecast: dict) -> pd.Series:
        per90 = self.predicted_per90(episode, forecast)
        return (per90 / 90.0 * forecast["pred_minutes"]).rename("expected_total")


class PairwiseRanker:
    """Logistic pairwise ranking loss, fitted on earlier episodes.

    For each fit episode, every pair of players in the same position
    group with different realised totals contributes one pairwise
    term: the model scores each player from pre-decision features
    only (standardised forecast per-90, log training minutes, and
    the forecast's deviation from its group target), and the loss is
    the logistic loss on the score gap, ordered by realised total.
    Fitting uses gradient descent with a fixed step count and rate,
    so the fit is deterministic. Realised totals of the fit episodes
    are training labels for earlier episodes only; the ranker never
    sees a validation or test episode's outcomes while fitting.
    """

    name = "pairwise_ranker"

    def __init__(self, steps: int = PAIRWISE_STEPS, lr: float = PAIRWISE_LR):
        self.steps = int(steps)
        self.lr = float(lr)
        self.weights_: np.ndarray | None = None
        self.feature_mean_: np.ndarray | None = None
        self.feature_scale_: np.ndarray | None = None

    @staticmethod
    def _features(episode, forecast: dict) -> pd.DataFrame:
        per90 = forecast["per90"]
        minutes = forecast["train_minutes"].reindex(per90.index)
        target = forecast["targets"].reindex(per90.index)
        return pd.DataFrame(
            {
                "per90": per90.to_numpy(dtype=float),
                "log_minutes": np.log1p(minutes.to_numpy(dtype=float)),
                "deviation": (
                    per90.to_numpy(dtype=float)
                    - target.to_numpy(dtype=float)
                ),
            },
            index=per90.index,
        )

    def fit(self, episodes) -> "PairwiseRanker":
        feats = []
        for episode in episodes:
            forecast = build_base_forecast(episode)
            frame = self._features(episode, forecast)
            realised = regret_mod.realized_totals(episode)
            common = frame.index.intersection(realised.index)
            feats.append(frame.loc[common].to_numpy(dtype=float))
        if not feats:
            raise ValueError("pairwise ranker needs at least one fit episode")
        x = np.vstack(feats)
        self.feature_mean_ = x.mean(axis=0)
        self.feature_scale_ = x.std(axis=0)
        self.feature_scale_[self.feature_scale_ == 0] = 1.0
        xs = (x - self.feature_mean_) / self.feature_scale_
        # Pairs within the same episode and position group, ordered by
        # realised total. Episode boundaries are kept: no pair ever
        # spans two episodes.
        pairs = []
        offset = 0
        for episode in episodes:
            forecast = build_base_forecast(episode)
            frame = self._features(episode, forecast)
            realised = regret_mod.realized_totals(episode)
            common = frame.index.intersection(realised.index)
            frame = frame.loc[common]
            realised = realised.loc[common]
            pos = episode.players.set_index("player_id").loc[
                common]["pos_group"]
            idx = {pid: k for k, pid in enumerate(common)}
            for group in sorted(set(pos.tolist())):
                members = [pid for pid in common if pos.loc[pid] == group]
                for a_pos in range(len(members)):
                    for b_pos in range(a_pos + 1, len(members)):
                        a, b = members[a_pos], members[b_pos]
                        ya, yb = float(realised.loc[a]), float(realised.loc[b])
                        if ya == yb:
                            continue
                        hi, lo = (a, b) if ya > yb else (b, a)
                        pairs.append((offset + idx[hi], offset + idx[lo]))
            offset += len(common)
        if not pairs:
            raise ValueError(
                "pairwise ranker found no informative pairs: every "
                "same-group pair ties on realised total"
            )
        hi_idx = np.array([p[0] for p in pairs])
        lo_idx = np.array([p[1] for p in pairs])
        w = np.zeros(xs.shape[1])
        for _ in range(self.steps):
            gap = xs[hi_idx] @ w - xs[lo_idx] @ w
            p = 1.0 / (1.0 + np.exp(-gap))
            coef = (p - 1.0)  # d loss / d gap
            grad = (xs[hi_idx] - xs[lo_idx]).T @ coef / len(pairs)
            w = w - self.lr * grad
        self.weights_ = w
        return self

    def _scores(self, episode, forecast: dict) -> pd.Series:
        if self.weights_ is None:
            raise ValueError("pairwise ranker is not fitted yet")
        frame = self._features(episode, forecast)
        xs = (frame.to_numpy(dtype=float) - self.feature_mean_) / self.feature_scale_
        return pd.Series(
            xs @ self.weights_, index=frame.index, name="pairwise_score"
        )

    def adjust(self, episode, forecast: dict) -> pd.Series:
        scores = self._scores(episode, forecast)
        return rerank_values(forecast["totals"], scores)

    def predicted_per90(self, episode, forecast: dict) -> pd.Series:
        # A pure rerank reassigns totals without touching the rate
        # forecast, so the per-90 behind the ranker is the base one.
        return forecast["per90"]


def default_candidates() -> list:
    """The candidate reranker family part 1 validates."""
    candidates: list = [IdentityReranker()]
    candidates += [GroupBlendReranker(a) for a in GROUP_BLEND_ALPHAS]
    candidates += [ReshrinkReranker(k) for k in RESHRINK_KS]
    candidates.append(PairwiseRanker())
    return candidates


def validate_fit_episodes_before(fit_episodes, validation_episodes) -> bool:
    """Fitting episodes must be strictly earlier than validation
    episodes, with disjoint evaluation windows. Returns True when
    clean."""
    regret_mod.validate_episode_split(
        [
            *[
                regret_mod.DecisionEpisode(
                    episode_id=e.episode_id, decision_date=e.decision_date,
                    train=e.train, evaluation=e.evaluation,
                    players=e.players, budgets=e.budgets,
                    squad_size=e.squad_size, quota=dict(e.quota),
                    horizon_matches=e.horizon_matches, split="train",
                    min_minutes=e.min_minutes,
                )
                for e in fit_episodes
            ],
            *[
                regret_mod.DecisionEpisode(
                    episode_id=e.episode_id, decision_date=e.decision_date,
                    train=e.train, evaluation=e.evaluation,
                    players=e.players, budgets=e.budgets,
                    squad_size=e.squad_size, quota=dict(e.quota),
                    horizon_matches=e.horizon_matches, split="test",
                    min_minutes=e.min_minutes,
                )
                for e in validation_episodes
            ],
        ]
    )
    return True


def validate_reranker_inputs(columns) -> bool:
    """Leakage gate: reranker inputs must not name future information.

    Reuses the U08 forbidden-future column list: second-half minutes,
    future availability, future roles and realised totals never enter
    ranking or parameter tuning. Scoring against realised values
    happens in the oracle and the harness only.
    """
    return pv.validate_candidate_columns(columns)


def policy_for(reranker) -> callable:
    """Wrap a fitted reranker as a harness policy.

    Returns the predicted totals plus the per-90 behind them, so
    the tradeoff table can put prediction error next to regret for
    every policy, including rerankers. Rerankers that only reassign
    totals report the unchanged base per-90.
    """
    def policy(episode):
        forecast = build_base_forecast(episode)
        return {
            "totals": reranker.adjust(episode, forecast),
            "per90": reranker.predicted_per90(episode, forecast),
        }

    policy.__name__ = f"reranker_{reranker.name}"
    return policy


def _policy_for(reranker) -> callable:
    return policy_for(reranker)


def identity_policy(episode) -> dict:
    """Incumbent policy: fixed-shrink per-90 times stable exposure.

    Returns the predicted totals and the per-90 behind them, so the
    harness can report prediction error alongside regret.
    """
    forecast = build_base_forecast(episode)
    return {"totals": forecast["totals"], "per90": forecast["per90"]}


def group_mean_policy(episode) -> dict:
    """No-signal policy: every player at their position-group mean.

    Same stable exposure as the incumbent; only the rate changes.
    Any rating that cannot beat this on regret adds nothing.
    """
    forecast = build_base_forecast(episode)
    per90 = forecast["targets"].reindex(forecast["per90"].index)
    totals = (per90 / 90.0 * forecast["pred_minutes"]).rename("expected_total")
    return {"totals": totals, "per90": per90}


def capture_part1_baseline(
    vaep_rows,
    players,
    decision_dates,
    horizon_matches: int = 2,
    budgets=None,
    min_minutes: float = regret_mod.DEFAULT_MIN_MINUTES,
    test_start=None,
) -> dict:
    """Frozen part 1 baseline capture on one episode set.

    Builds the episodes, evaluates the incumbent and the group-mean
    policies through the paired harness, and selects a reranker on
    the training episodes only. No regret improvement is claimed
    here: the numbers are the baseline part 2 measures against.
    The test split is scored (it is the held-out measurement), but
    no test outcome feeds any selection.
    """
    budgets = list(budgets) if budgets is not None else list(
        regret_mod.DEFAULT_BUDGETS
    )
    episodes = regret_mod.build_episodes(
        vaep_rows, players, decision_dates,
        horizon_matches=horizon_matches, budgets=tuple(budgets),
        min_minutes=min_minutes, test_start=test_start,
    )
    train_eps = [e for e in episodes if e.split == "train"]
    test_eps = [e for e in episodes if e.split == "test"]
    evaluated = eval_mod.evaluate_policies(
        episodes,
        {"identity": identity_policy, "group_mean": group_mean_policy},
        budgets,
    )
    results = evaluated["results"]
    if len(train_eps) >= 2:
        # Selection is demonstrated inside the training set only:
        # the earliest training episode fits, the later training
        # episode validates. Test episodes never feed selection.
        _, selection = select_reranker(
            train_eps[:1], train_eps[1:], budgets=budgets,
        )
    else:
        selection = {}
    summary = eval_mod.summarize_by_budget(results)
    return {
        "episodes_digest": evaluated["episodes_digest"],
        "episodes": evaluated["episodes"],
        "n_train_episodes": len(train_eps),
        "n_test_episodes": len(test_eps),
        "budgets": [float(b) for b in budgets],
        "horizon_matches": int(horizon_matches),
        "min_minutes": float(min_minutes),
        "policies": evaluated["policies"],
        "summary_by_budget": summary.to_dict("records"),
        "identity_test_regret": {
            str(b): float(
                results[(results["policy"] == "identity")
                        & (results["split"] == "test")
                        & (results["budget"] == float(b))]["regret"].mean()
            )
            for b in budgets
        },
        "paired_identity_vs_group_mean": eval_mod.paired_regret_interval(
            results, "identity", "group_mean"
        ),
        "tradeoff": eval_mod.report_prediction_regret_tradeoff(
            results, "identity"
        ).to_dict("records"),
        "reranker_selection_on_train": selection,
    }


def select_reranker(
    fit_episodes,
    validation_episodes,
    candidates=None,
    budgets=None,
) -> tuple[object, dict]:
    """Select a reranker by mean episode regret on validation episodes.

    Each candidate is fitted on the fit episodes only, then every
    candidate picks squads on the validation episodes through the
    paired harness. The winner is the lowest mean regret; ties go to
    the earliest candidate in the list (identity first, so a tie
    keeps the incumbent). The report carries each candidate's mean
    regret and realised value plus a paired bootstrap interval for
    its regret against identity, so the selection is auditable
    rather than a bare argmin.
    """
    candidates = list(candidates) if candidates is not None else default_candidates()
    if not fit_episodes or not validation_episodes:
        raise ValueError(
            "reranker selection needs non-empty fit and validation episodes"
        )
    validate_fit_episodes_before(fit_episodes, validation_episodes)
    budgets = list(budgets) if budgets is not None else list(
        validation_episodes[0].budgets
    )
    fitted = []
    for candidate in candidates:
        candidate.fit(list(fit_episodes))
        fitted.append(candidate)
    policies = {c.name: _policy_for(c) for c in fitted}
    results = eval_mod.evaluate_policies(
        list(validation_episodes), policies, budgets
    )
    table = results["results"]
    summary = {}
    for candidate in fitted:
        rows = table[table["policy"] == candidate.name]
        summary[candidate.name] = {
            "mean_regret": float(rows["regret"].mean()),
            "mean_realized_value": float(rows["realized_value"].mean()),
            "mean_oracle_value": float(rows["oracle_value"].mean()),
            "n_rows": int(len(rows)),
        }
    ranked = sorted(
        fitted,
        key=lambda c: (summary[c.name]["mean_regret"], fitted.index(c)),
    )
    best = ranked[0]
    intervals = {}
    for candidate in fitted:
        if candidate.name == "identity":
            continue
        intervals[candidate.name] = eval_mod.paired_regret_interval(
            table, candidate.name, "identity"
        )
    return best, {
        "best": best.name,
        "candidates": summary,
        "regret_vs_identity": intervals,
        "n_fit_episodes": len(fit_episodes),
        "n_validation_episodes": len(validation_episodes),
        "budgets": [float(b) for b in budgets],
    }
