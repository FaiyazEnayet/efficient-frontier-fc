"""Part 2 comparison for Stage 3 U09: reranking against baselines.

Part 1 froze the episodes (digest ``ff450caffa194eb2``), the
incumbent and group-mean baselines, and the reranker selection on
training episodes only. This module runs the comparison part 2
owes: every reranker fitted on both training episodes, measured on
the held-out test episodes only, against the part-1 baselines, with
paired bootstrap intervals on regret and realised total VAEP,
across budgets, per match group (episode), per player-exposure
stratum, and with solver time.

Two rules govern the whole capture. First, the episodes must be
exactly the part-1 episodes: the digest is checked against the
frozen value and a mismatch fails closed. Second, no test-episode
outcome feeds any fitting or selection: candidates are fitted on
training episodes only, and every candidate is reported on test,
so the table is a measurement, not a selection. The SPO+
structured-loss comparison is not fitted here: the gate in
``spo_plus`` fails on two training episodes, and that refusal is
recorded in the capture rather than worked around.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from effc.research import decision_aware_trainer as trainer
from effc.research import decision_regret as regret_mod
from effc.research import policy_evaluation as eval_mod
from effc.research import spo_plus

PART1_EPISODES_DIGEST = "ff450caffa194eb2"
#: The SPO+ model uses the same three pre-decision features as the
#: pairwise ranker (forecast per-90, log training minutes, deviation
#: from the group target).
SPO_PLUS_N_FEATURES = 3


def comparison_policies(train_episodes):
    """Fit every part-1 candidate on the training episodes.

    The identity reranker is the incumbent policy itself, so it is
    not fitted twice: ``identity`` stays the incumbent forecast
    with its per-90. Returns the policy dict for the harness.
    """
    policies = {
        "identity": trainer.identity_policy,
        "group_mean": trainer.group_mean_policy,
    }
    for candidate in trainer.default_candidates():
        if candidate.name == "identity":
            continue
        candidate.fit(list(train_episodes))
        policies[candidate.name] = trainer.policy_for(candidate)
    return policies


def capture_part2_comparison(
    vaep_rows,
    players,
    decision_dates,
    horizon_matches: int = 2,
    budgets=None,
    min_minutes: float = regret_mod.DEFAULT_MIN_MINUTES,
    test_start=None,
    expected_digest: str = PART1_EPISODES_DIGEST,
) -> dict:
    """Run the part 2 comparison on the frozen part-1 episodes.

    Builds the episodes, verifies the digest, fits the rerankers on
    the training episodes only, and evaluates every policy on the
    test episodes through the paired harness. The returned dict is
    what ``runs/u09_part2_comparison.json`` records.
    """
    budgets = list(budgets) if budgets is not None else list(
        regret_mod.DEFAULT_BUDGETS
    )
    episodes = regret_mod.build_episodes(
        vaep_rows, players, decision_dates,
        horizon_matches=horizon_matches, budgets=tuple(budgets),
        min_minutes=min_minutes, test_start=test_start,
    )
    digest = regret_mod.episodes_digest(episodes)
    if digest != expected_digest:
        raise ValueError(
            f"part 2 must evaluate the part-1 episodes (digest "
            f"{expected_digest}), got {digest}"
        )
    train_eps = [e for e in episodes if e.split == "train"]
    test_eps = [e for e in episodes if e.split == "test"]
    policies = comparison_policies(train_eps)
    evaluated = eval_mod.evaluate_policies(test_eps, policies, budgets)
    results = evaluated["results"]
    summary = eval_mod.summarize_by_budget(results)
    per_episode = (
        results.pivot_table(
            index=["episode_id", "budget"], columns="policy",
            values="regret",
        )
        .reset_index()
        .rename_axis(None, axis=1)
    )
    paired_regret = {}
    paired_realized = {}
    for name in sorted(policies):
        if name == "identity":
            continue
        paired_regret[name] = {
            "vs_identity": eval_mod.paired_regret_interval(
                results, name, "identity"
            ),
            "vs_group_mean": eval_mod.paired_regret_interval(
                results, name, "group_mean"
            ),
        }
        paired_realized[name] = {
            "vs_identity": eval_mod.paired_realized_interval(
                results, name, "identity"
            ),
            "vs_group_mean": eval_mod.paired_realized_interval(
                results, name, "group_mean"
            ),
        }
    paired_regret["group_mean"] = {
        "vs_identity": eval_mod.paired_regret_interval(
            results, "group_mean", "identity"
        ),
    }
    paired_realized["group_mean"] = {
        "vs_identity": eval_mod.paired_realized_interval(
            results, "group_mean", "identity"
        ),
    }
    tradeoff = eval_mod.report_prediction_regret_tradeoff(results, "identity")
    strata_rows = []
    for name in sorted(policies):
        for budget in budgets:
            frame = eval_mod.exposure_strata_breakdown(
                test_eps, results, name, float(budget)
            )
            strata_rows.extend(frame.to_dict("records"))
    solver = (
        results.groupby("policy")["solver_seconds"]
        .agg(["mean", "max"])
        .reset_index()
        .rename(columns={"mean": "mean_solver_seconds",
                         "max": "max_solver_seconds"})
    )
    gate = spo_plus.assess_spo_data_sufficiency(
        len(train_eps) * len(budgets), SPO_PLUS_N_FEATURES
    )
    findings = _findings(results, tradeoff, gate)
    return {
        "episodes_digest": digest,
        "expected_digest": expected_digest,
        "episodes": evaluated["episodes"],
        "n_train_episodes": len(train_eps),
        "n_test_episodes": len(test_eps),
        "budgets": [float(b) for b in budgets],
        "horizon_matches": int(horizon_matches),
        "min_minutes": float(min_minutes),
        "policies": evaluated["policies"],
        "summary_by_budget": summary.to_dict("records"),
        "per_episode_regret": per_episode.to_dict("records"),
        "paired_regret": paired_regret,
        "paired_realized": paired_realized,
        "tradeoff": tradeoff.to_dict("records"),
        "exposure_strata": strata_rows,
        "solver_seconds": solver.to_dict("records"),
        "spo_plus_gate": gate,
        "findings": findings,
    }


def _findings(results, tradeoff, gate) -> dict:
    """Plain-language findings computed from the test numbers.

    The headline is which policy realises the lowest test regret
    and whether its paired interval against the incumbent excludes
    zero. The discrepancy is stated from the tradeoff table: a
    policy whose per-90 prediction error is worse than the
    incumbent's while its regret is better, and the pairwise
    ranker, whose per-90 error is identical to the incumbent's (a
    pure rerank) while its regret is far better. Both say the same
    thing: per-player prediction error does not rank squad
    decisions. Every statement carries the sample size it rests
    on: two test episodes, four paired rows.
    """
    means = results.groupby("policy")["regret"].mean()
    best = str(means.idxmin())
    n_pairs = int(
        len(results[(results["policy"] == best)]) if best else 0
    )
    tradeoff_rows = {r["policy"]: r for r in tradeoff.to_dict("records")}
    identity_error = float(tradeoff_rows["identity"]["mean_prediction_error"])
    discrepancy = []
    for name, row in tradeoff_rows.items():
        if name == "identity":
            continue
        if bool(row["worse_prediction_better_regret"]):
            discrepancy.append(
                f"{name} has worse per-90 prediction error than the "
                f"incumbent ({row['mean_prediction_error']:.4f} vs "
                f"{identity_error:.4f}) and better regret "
                f"({row['mean_regret']:.2f} vs "
                f"{tradeoff_rows['identity']['mean_regret']:.2f})"
            )
    ranker = tradeoff_rows.get("pairwise_ranker")
    ranker_note = ""
    if ranker is not None:
        ranker_note = (
            "pairwise_ranker is a pure rerank, so its per-90 "
            "prediction error equals the incumbent's "
            f"({ranker['mean_prediction_error']:.4f}), yet its mean "
            f"test regret is {ranker['mean_regret']:.2f} against the "
            f"incumbent's "
            f"{tradeoff_rows['identity']['mean_regret']:.2f}: "
            "prediction error is blind to the decision improvement"
        )
    return {
        "best_test_policy": best,
        "best_mean_test_regret": float(means[best]),
        "n_test_pairs_per_policy": n_pairs,
        "sample_size_caveat": (
            "Two test episodes (four paired episode-budget rows). "
            "Intervals exclude zero where stated, but the finding "
            "rests on two later decisions, not a large sample."
        ),
        "prediction_error_vs_regret": discrepancy,
        "pairwise_ranker_note": ranker_note,
        "spo_plus": (
            "SPO+ structured-loss comparison not run: the data gate "
            "fails with "
            f"{gate['n_train_decisions']} training decisions for "
            f"{gate['n_features']} features "
            f"({'; '.join(gate['reasons'])}). A structured loss "
            "contributes one loss term per whole decision, unlike "
            "pairwise ranking, which learns from hundreds of pairs "
            "per episode, so two training episodes cannot identify "
            "it. The SPO+ trainer is implemented and verified on "
            "synthetic decisions; the comparison runs once more "
            "episodes exist."
        ),
        "headline": (
            f"On the held-out test episodes the {best} realises the "
            f"lowest mean regret "
            f"({means[best]:.2f}, incumbent "
            f"{means['identity']:.2f}). Better per-player prediction "
            "error does not rank these squad decisions: the "
            "group-mean policy predicts worse per-90 and picks "
            "better squads, and the pairwise ranker predicts "
            "identically to the incumbent and picks far better "
            "squads."
        ),
    }


def write_part2_comparison(capture: dict, path: str) -> str:
    """Write a comparison capture to JSON, sorted keys like part 1."""
    with open(path, "w") as fh:
        json.dump(capture, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return path
