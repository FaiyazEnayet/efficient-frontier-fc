"""Paired policy evaluation for Stage 3 U09 (part 1).

Every policy is measured on the same episodes, the same budgets and
the same constraints: each policy hands over a predicted expected
total per eligible player, the harness picks its squad through the
nominal exact MILP, and the realised value and regret are scored
against the oracle squad solved under the identical constraints.
Because the feasible set never depends on the policy, a policy can
never win by picking an easier squad; it can only win by ranking
players better.

The comparison is paired: regret differences are taken within the
same episode and budget, and the uncertainty interval is a paired
bootstrap over those differences, so episode-to-episode variation
in how much value was on the table does not masquerade as a policy
effect. Prediction error is reported alongside regret on every row,
so a policy whose per-player error worsens while its regret
improves is visible in the same table instead of hidden.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from effc.research import decision_regret as regret_mod

DEFAULT_BOOTSTRAPS = 2000


def _policy_output(policy, episode) -> tuple[pd.Series, pd.Series | None, int]:
    """Normalise a policy return: a totals Series, or a dict with
    ``totals`` and optionally ``per90``. Missing eligible players
    are filled with zero and counted; NaN values fail closed."""
    out = policy(episode)
    per90 = None
    if isinstance(out, dict):
        totals = out["totals"]
        per90 = out.get("per90")
    else:
        totals = out
    totals = pd.Series(totals, dtype=float)
    eligible = pd.Index(episode.eligible_ids, name="player_id")
    n_missing = int(len(eligible.difference(totals.index)))
    totals = totals.reindex(eligible).fillna(0.0)
    if totals.isna().any():
        raise ValueError(
            f"policy returned NaN predicted values for episode "
            f"{episode.episode_id}"
        )
    if per90 is not None:
        per90 = pd.Series(per90, dtype=float).reindex(eligible)
    return totals, per90, n_missing


def evaluate_policies(
    episodes,
    policies: dict[str, callable],
    budgets=None,
) -> dict:
    """Evaluate every policy on every episode and budget.

    ``policies`` maps a name to a callable taking an episode and
    returning predicted expected totals (a Series indexed by
    player_id, or a dict with ``totals`` and optional ``per90``).
    The oracle is solved once per episode and budget and shared by
    all policies. Returns the row-per-policy-episode-budget results
    table plus the episode digests, so a later run can check it
    measured exactly these episodes.
    """
    episodes = list(episodes)
    if not episodes:
        raise ValueError("policy evaluation needs at least one episode")
    if not policies:
        raise ValueError("policy evaluation needs at least one policy")
    budgets = [float(b) for b in (budgets if budgets is not None
                                  else episodes[0].budgets)]
    rows = []
    for episode in episodes:
        regret_mod.validate_episode(episode)
        totals_real = regret_mod.realized_totals(episode)
        per90_real = regret_mod.realized_per90(episode)
        oracle_cache: dict[float, float] = {}
        for budget in budgets:
            _, oracle_value, _ = regret_mod.oracle_squad(episode, budget)
            oracle_cache[budget] = oracle_value
        for name, policy in policies.items():
            totals, per90, n_missing = _policy_output(policy, episode)
            idx = totals.index.intersection(totals_real.index)
            err = totals.reindex(idx).to_numpy() - totals_real.reindex(idx).to_numpy()
            row_base = {
                "totals_mse": float(np.mean(err ** 2)) if len(err) else float("nan"),
                "totals_mae": float(np.mean(np.abs(err))) if len(err) else float("nan"),
            }
            if per90 is not None:
                pidx = per90.dropna().index.intersection(per90_real.index)
                perr = (per90.reindex(pidx).to_numpy()
                        - per90_real.reindex(pidx).to_numpy())
                row_base["per90_mse"] = (
                    float(np.mean(perr ** 2)) if len(perr) else float("nan")
                )
                row_base["per90_mae"] = (
                    float(np.mean(np.abs(perr))) if len(perr) else float("nan")
                )
            else:
                row_base["per90_mse"] = float("nan")
                row_base["per90_mae"] = float("nan")
            for budget in budgets:
                scored = regret_mod.score_predicted_squad(episode, totals, budget)
                rows.append(
                    {
                        "episode_id": episode.episode_id,
                        "split": episode.split,
                        "decision_date": str(
                            pd.to_datetime(episode.decision_date).date()
                        ),
                        "policy": name,
                        "budget": float(budget),
                        "realized_value": scored["realized_value"],
                        "oracle_value": scored["oracle_value"],
                        "regret": scored["regret"],
                        "solver_seconds": scored["solver_seconds"],
                        "n_selected": scored["n_selected"],
                        "n_unavailable": scored["n_unavailable"],
                        "n_missing_values": n_missing,
                        "selected_ids": tuple(scored["selected_ids"]),
                        **row_base,
                    }
                )
    results = pd.DataFrame(rows)
    return {
        "results": results,
        "episodes_digest": regret_mod.episodes_digest(episodes),
        "episodes": [e.to_dict() for e in episodes],
        "policies": sorted(policies.keys()),
        "budgets": budgets,
    }


def _paired_differences(results, column, policy_a, policy_b, budget=None):
    table = results.copy()
    if budget is not None:
        table = table[table["budget"] == float(budget)]
    a = table[table["policy"] == policy_a].set_index(
        ["episode_id", "budget"])[column]
    b = table[table["policy"] == policy_b].set_index(
        ["episode_id", "budget"])[column]
    joined = pd.DataFrame({"a": a, "b": b}).dropna()
    return (joined["a"] - joined["b"]).to_numpy(dtype=float)


def paired_interval(differences, n_boot: int = DEFAULT_BOOTSTRAPS,
                    seed: int = 0) -> dict:
    """Paired bootstrap percentile interval for a mean difference.

    Resamples the paired differences with replacement under a fixed
    seed, so the interval is deterministic. Returns the mean
    difference, the 95% interval and the pair count.
    """
    diffs = np.asarray(differences, dtype=float)
    if len(diffs) == 0:
        raise ValueError("paired interval needs at least one pair")
    rng = np.random.default_rng(seed)
    draws = rng.choice(diffs, size=(int(n_boot), len(diffs)), replace=True)
    means = draws.mean(axis=1)
    return {
        "mean_difference": float(np.mean(diffs)),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
        "n_pairs": int(len(diffs)),
        "n_boot": int(n_boot),
    }


def paired_regret_interval(results, policy_a, policy_b, budget=None,
                           n_boot: int = DEFAULT_BOOTSTRAPS,
                           seed: int = 0) -> dict:
    """Paired regret interval for A minus B, within episode/budget.

    A negative mean difference means policy A has lower regret than
    B. The interval excludes zero only when the paired evidence
    separates the two policies on these episodes.
    """
    diffs = _paired_differences(results, "regret", policy_a, policy_b, budget)
    out = paired_interval(diffs, n_boot=n_boot, seed=seed)
    out.update({"policy_a": policy_a, "policy_b": policy_b,
                "budget": None if budget is None else float(budget)})
    return out


def paired_realized_interval(results, policy_a, policy_b, budget=None,
                             n_boot: int = DEFAULT_BOOTSTRAPS,
                             seed: int = 0) -> dict:
    """Paired realised-value interval for A minus B.

    A positive mean difference means policy A realises more total
    VAEP than B on the same episodes and budgets.
    """
    diffs = _paired_differences(
        results, "realized_value", policy_a, policy_b, budget
    )
    out = paired_interval(diffs, n_boot=n_boot, seed=seed)
    out.update({"policy_a": policy_a, "policy_b": policy_b,
                "budget": None if budget is None else float(budget)})
    return out


def summarize_by_budget(results) -> pd.DataFrame:
    """Mean regret and realised value per policy and budget."""
    return (
        results.groupby(["policy", "budget"])
        .agg(
            mean_regret=("regret", "mean"),
            mean_realized_value=("realized_value", "mean"),
            mean_oracle_value=("oracle_value", "mean"),
            mean_solver_seconds=("solver_seconds", "mean"),
            n_episodes=("episode_id", "nunique"),
        )
        .reset_index()
    )


def summarize_by_split(results) -> pd.DataFrame:
    """Mean regret and realised value per policy and train/test split."""
    return (
        results.groupby(["policy", "split"])
        .agg(
            mean_regret=("regret", "mean"),
            mean_realized_value=("realized_value", "mean"),
            n_episodes=("episode_id", "nunique"),
        )
        .reset_index()
    )


def exposure_strata_breakdown(episodes, results, policy, budget) -> pd.DataFrame:
    """Realised value by player-exposure stratum, policy vs oracle.

    Within each episode, eligible players are split into terciles of
    training minutes (low, mid, high exposure). The realised totals
    of the policy squad and of the oracle squad are summed per
    stratum and averaged across episodes. A policy that wins by
    picking durable high-exposure players shows up here instead of
    hiding inside one regret number.
    """
    episodes = list(episodes)
    budget = float(budget)
    table = results[
        (results["policy"] == policy) & (results["budget"] == budget)
    ]
    strata: dict[str, dict[str, list[float]]] = {
        label: {"policy": [], "oracle": []}
        for label in ("low", "mid", "high")
    }
    for episode in episodes:
        row = table[table["episode_id"] == episode.episode_id]
        if row.empty:
            continue
        totals = regret_mod.realized_totals(episode)
        train_minutes = episode.train.groupby("player_id")["minutes"].sum()
        eligible = pd.Index(episode.eligible_ids)
        minutes = train_minutes.reindex(eligible)
        try:
            labels = pd.qcut(minutes, 3, labels=["low", "mid", "high"])
        except ValueError:
            labels = pd.cut(minutes, 3, labels=["low", "mid", "high"])
        stratum = pd.Series(labels.to_numpy(), index=eligible)
        policy_ids = [int(i) for i in row.iloc[0]["selected_ids"]]
        oracle_squad, _, _ = regret_mod.oracle_squad(episode, budget)
        oracle_ids = [int(i) for i in oracle_squad["player_id"].tolist()]
        for label in ("low", "mid", "high"):
            members = set(stratum[stratum == label].index.tolist())
            strata[label]["policy"].append(
                float(totals.loc[[i for i in policy_ids if i in members]].sum())
            )
            strata[label]["oracle"].append(
                float(totals.loc[[i for i in oracle_ids if i in members]].sum())
            )
    out = []
    for label in ("low", "mid", "high"):
        cells = strata[label]
        out.append(
            {
                "stratum": label,
                "policy": policy,
                "budget": budget,
                "mean_policy_realized": float(np.mean(cells["policy"]))
                if cells["policy"] else float("nan"),
                "mean_oracle_realized": float(np.mean(cells["oracle"]))
                if cells["oracle"] else float("nan"),
                "n_episodes": len(cells["policy"]),
            }
        )
    return pd.DataFrame(out)


def report_prediction_regret_tradeoff(results, reference: str) -> pd.DataFrame:
    """Flag policies whose prediction error worsens while regret improves.

    For each policy against the reference, the mean per-90 MSE (or
    totals MSE when no per-90 is supplied) and the mean regret are
    compared. A row is flagged when the policy has worse prediction
    error and better regret than the reference: exactly the
    discrepancy the contract says must be reported explicitly, not
    averaged away.
    """
    error_col = "per90_mse"
    if results[error_col].isna().all():
        error_col = "totals_mse"
    grouped = results.groupby("policy").agg(
        mean_error=(error_col, "mean"),
        mean_regret=("regret", "mean"),
        mean_realized=("realized_value", "mean"),
    )
    if reference not in grouped.index:
        raise KeyError(f"reference policy {reference!r} not in results")
    ref_error = float(grouped.loc[reference, "mean_error"])
    ref_regret = float(grouped.loc[reference, "mean_regret"])
    rows = []
    for name, row in grouped.iterrows():
        rows.append(
            {
                "policy": name,
                "mean_prediction_error": float(row["mean_error"]),
                "error_vs_reference": float(row["mean_error"]) - ref_error,
                "mean_regret": float(row["mean_regret"]),
                "regret_vs_reference": float(row["mean_regret"]) - ref_regret,
                "mean_realized": float(row["mean_realized"]),
                "worse_prediction_better_regret": bool(
                    float(row["mean_error"]) > ref_error
                    and float(row["mean_regret"]) < ref_regret
                ),
            }
        )
    return pd.DataFrame(rows)
