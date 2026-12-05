"""Stage 3 U09 part 2: structured-loss comparison and the finding.

Part 1 froze the episodes, the baselines and the reranker selection.
Part 2 measures the reranking and pairwise-ranking policies on the
held-out test episodes, checks the SPO+ structured-loss comparison
against its data-sufficiency gate, and publishes the
prediction-error versus regret discrepancy as a finding.

The SPO+ comparison is not forced: two training episodes give four
decision instances for a three-feature model, so the gate fails and
no SPO+ policy is fitted on the real episodes. The SPO+ loss,
subgradient and trainer are verified here on synthetic decision
instances and on synthetic episodes, where data does suffice. No
network is used; the only real data is the frozen U04 fixture.
"""

import itertools
import json
import os

import numpy as np
import pandas as pd
import pytest

from effc.research import decision_aware_trainer as trainer
from effc.research import decision_comparison as comp
from effc.research import decision_regret as regret_mod
from effc.research import policy_evaluation as eval_mod
from effc.research import spo_plus

_FIXTURE_PATH = os.path.join(
    os.path.dirname(__file__), "fixtures", "forward_backtest",
    "forward_fixture.json",
)
_COMPARISON_PATH = os.path.join(
    os.path.dirname(__file__), "..", "runs", "u09_part2_comparison.json",
)
_DECISION_DATES = ("2015-10-03", "2015-11-21", "2016-01-16", "2016-03-05")
_HORIZON = 2
_TEST_START = "2016-01-16"
_BUDGETS = [300000.0, 500000.0]
_MIN_MINUTES = 180.0
_DIGEST = "ff450caffa194eb2"


def _load_fixture():
    with open(_FIXTURE_PATH) as fh:
        return json.load(fh)


def _frames(fixture):
    rows = pd.DataFrame(fixture["vaep_rows"])
    rows["match_date"] = pd.to_datetime(rows["match_date"])
    players = pd.DataFrame(fixture["players"])
    return rows, players


def _episodes(fixture=None):
    fixture = fixture or _load_fixture()
    rows, players = _frames(fixture)
    return regret_mod.build_episodes(
        rows, players, _DECISION_DATES, horizon_matches=_HORIZON,
        budgets=tuple(_BUDGETS), min_minutes=_MIN_MINUTES,
        test_start=_TEST_START,
    )


def _capture(fixture=None):
    fixture = fixture or _load_fixture()
    rows, players = _frames(fixture)
    return comp.capture_part2_comparison(
        rows, players, _DECISION_DATES, horizon_matches=_HORIZON,
        budgets=_BUDGETS, min_minutes=_MIN_MINUTES, test_start=_TEST_START,
    )


def _bruteforce_solve(n, k):
    """Cost-minimising solve over all choose-k subsets of n items."""
    combos = [
        np.array([1.0 if i in c else 0.0 for i in range(n)])
        for c in itertools.combinations(range(n), k)
    ]

    def solve(costs):
        costs = np.asarray(costs, dtype=float)
        objs = [float(costs @ w) for w in combos]
        j = int(np.argmin(objs))
        return combos[j], objs[j]

    return solve


def test_stage3_efficient_frontier_fc_09_part_2_spo_plus_loss_properties():
    solve = _bruteforce_solve(4, 2)
    rng = np.random.default_rng(0)
    for _ in range(25):
        true = rng.normal(0.0, 1.0, size=4)
        predicted = rng.normal(0.0, 1.0, size=4)
        plus = spo_plus.spo_plus_loss(predicted, true, solve)
        plain = spo_plus.spo_loss(predicted, true, solve)
        # The surrogate upper-bounds the true SPO loss.
        assert plus >= plain - 1e-9
        assert plain >= -1e-9
    # A perfect forecast has zero SPO+ loss and zero SPO loss.
    true = rng.normal(0.0, 1.0, size=4)
    assert spo_plus.spo_plus_loss(true, true, solve) == pytest.approx(0.0)
    assert spo_plus.spo_loss(true, true, solve) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        spo_plus.spo_plus_loss([1.0, 2.0], [1.0, 2.0, 3.0], solve)


def test_stage3_efficient_frontier_fc_09_part_2_spo_plus_subgradient():
    solve = _bruteforce_solve(5, 2)
    rng = np.random.default_rng(1)
    true = rng.normal(0.0, 1.0, size=5)
    predicted = rng.normal(0.0, 1.0, size=5)
    sub = spo_plus.spo_plus_subgradient(predicted, true, solve)
    assert sub.shape == (5,)
    assert np.all(np.isfinite(sub))
    # Central-difference check along two random directions: the
    # loss is piecewise linear, so the directional derivative at a
    # generic point matches the subgradient.
    for _ in range(2):
        direction = rng.normal(0.0, 1.0, size=5)
        direction /= np.linalg.norm(direction)
        eps = 1e-7
        forward = spo_plus.spo_plus_loss(predicted + eps * direction, true, solve)
        backward = spo_plus.spo_plus_loss(predicted - eps * direction, true, solve)
        numeric = (forward - backward) / (2.0 * eps)
        assert numeric == pytest.approx(float(sub @ direction), abs=1e-4)


def test_stage3_efficient_frontier_fc_09_part_2_spo_plus_fit_reduces_loss():
    rng = np.random.default_rng(2)
    theta_true = np.array([1.5, -0.8, 0.6])
    solve = _bruteforce_solve(8, 3)
    instances = []
    for _ in range(12):
        x = rng.normal(0.0, 1.0, size=(8, 3))
        true_costs = x @ theta_true + rng.normal(0.0, 0.1, size=8)
        instances.append((x, true_costs, solve))
    zero_loss = float(np.mean([
        spo_plus.spo_plus_loss(np.zeros(8), c, s) for _, c, s in instances
    ]))
    fitted = spo_plus.fit_linear_spo_plus(instances, steps=400, lr=0.05)
    assert np.all(np.isfinite(fitted["weights"]))
    assert len(fitted["loss_history"]) == 400
    assert fitted["loss_history"][-1] < zero_loss
    assert fitted["loss_history"][-1] < fitted["loss_history"][0]
    assert fitted["n_instances"] == 12
    with pytest.raises(ValueError):
        spo_plus.fit_linear_spo_plus([])


def test_stage3_efficient_frontier_fc_09_part_2_spo_plus_gate():
    failing = spo_plus.assess_spo_data_sufficiency(4, 3)
    assert failing["sufficient"] is False
    assert failing["n_train_decisions"] == 4
    assert failing["n_features"] == 3
    assert len(failing["reasons"]) == 2
    assert spo_plus.assess_spo_data_sufficiency(9, 3)["sufficient"] is False
    assert spo_plus.assess_spo_data_sufficiency(10, 3)["sufficient"] is True
    assert spo_plus.assess_spo_data_sufficiency(12, 3)["sufficient"] is True
    assert spo_plus.assess_spo_data_sufficiency(10, 4)["sufficient"] is False


def _synthetic_episode(k, rng):
    """One small dated decision with persistent player skill.

    Eight players, one per quota slot twice over, a four-player
    squad. Train vaep and evaluation vaep share the same per-player
    skill, so the decision is learnable; noise is small.
    """
    players = pd.DataFrame({
        "player_id": [1, 2, 3, 4, 5, 6, 7, 8],
        "pos_group": ["GK", "GK", "DEF", "DEF", "MID", "MID", "FWD", "FWD"],
        "wage_eur": [200.0, 300.0, 250.0, 350.0, 300.0, 400.0, 350.0, 450.0],
    })
    skill = {1: 0.05, 2: 0.08, 3: 0.10, 4: 0.15,
             5: 0.20, 6: 0.28, 7: 0.30, 8: 0.42}
    decision = pd.Timestamp("2016-01-09") + pd.Timedelta(days=7 * k)
    train_rows = []
    for match_id, when in ((1, decision - pd.Timedelta(days=14)),
                           (2, decision - pd.Timedelta(days=7))):
        for pid in range(1, 9):
            train_rows.append({
                "match_id": match_id, "match_date": when,
                "player_id": pid, "minutes": 90.0,
                "vaep": float(skill[pid] + rng.normal(0.0, 0.01)),
            })
    eval_rows = [{
        "match_id": 3, "match_date": decision, "player_id": pid,
        "minutes": 90.0,
        "vaep": float(skill[pid] + rng.normal(0.0, 0.01)),
    } for pid in range(1, 9)]
    return regret_mod.DecisionEpisode(
        episode_id=f"syn{k:02d}", decision_date=decision,
        train=pd.DataFrame(train_rows),
        evaluation=pd.DataFrame(eval_rows), players=players,
        budgets=(1500.0,), squad_size=4,
        quota={"GK": 1, "DEF": 1, "MID": 1, "FWD": 1},
        horizon_matches=1, split="train", min_minutes=90.0,
    )


def test_stage3_efficient_frontier_fc_09_part_2_spo_plus_learner_on_synthetic_episodes():
    rng = np.random.default_rng(3)
    episodes = [_synthetic_episode(k, rng) for k in range(10)]
    learner = spo_plus.SpoPlusLearner(steps=25, lr=0.1)
    learner.fit(episodes, budgets=[1500.0])
    assert learner.gate_["sufficient"] is True
    assert learner.weights_ is not None
    assert np.all(np.isfinite(learner.weights_))
    assert len(learner.loss_history_) == 25
    assert learner.loss_history_[-1] < learner.loss_history_[0]
    # The fitted learner scores a fresh later episode feasibly.
    fresh = _synthetic_episode(10, rng)
    forecast = trainer.build_base_forecast(fresh)
    totals = learner.adjust(fresh, forecast)
    assert set(totals.index) == set(fresh.eligible_ids)
    assert np.all(np.isfinite(totals.to_numpy(dtype=float)))
    scored = regret_mod.score_predicted_squad(fresh, totals, 1500.0)
    assert scored["n_selected"] == 4
    assert scored["regret"] >= 0.0
    per90 = learner.predicted_per90(fresh, forecast)
    assert np.all(np.isfinite(per90.dropna().to_numpy(dtype=float)))


def test_stage3_efficient_frontier_fc_09_part_2_spo_plus_refuses_frozen_episodes():
    episodes = _episodes()
    train_eps = [e for e in episodes if e.split == "train"]
    learner = spo_plus.SpoPlusLearner()
    with pytest.raises(ValueError, match="SPO\\+ data gate fails"):
        learner.fit(train_eps, budgets=_BUDGETS)
    assert learner.gate_ is not None
    assert learner.gate_["sufficient"] is False
    assert learner.gate_["n_train_decisions"] == 4
    assert learner.weights_ is None


def test_stage3_efficient_frontier_fc_09_part_2_reranker_per90():
    episodes = _episodes()
    forecast = trainer.build_base_forecast(episodes[0])
    # The pure rerank keeps the base per-90; blends move it.
    ranker = trainer.PairwiseRanker().fit(episodes[:1])
    pd.testing.assert_series_equal(
        ranker.predicted_per90(episodes[0], forecast), forecast["per90"]
    )
    blended = trainer.GroupBlendReranker(0.5).predicted_per90(
        episodes[0], forecast
    )
    assert not blended.equals(forecast["per90"])
    assert trainer.ReshrinkReranker(900.0).predicted_per90(
        episodes[0], forecast
    ).equals(forecast["per90"])
    policy = trainer.policy_for(ranker)
    out = policy(episodes[0])
    assert set(out) == {"totals", "per90"}
    assert not out["per90"].isna().any()


def test_stage3_efficient_frontier_fc_09_part_2_comparison_on_frozen_episodes():
    capture = _capture()
    assert capture["episodes_digest"] == _DIGEST
    assert capture["expected_digest"] == _DIGEST
    assert capture["n_train_episodes"] == 2
    assert capture["n_test_episodes"] == 2
    assert capture["policies"] == [
        "group_blend_0.25", "group_blend_0.5", "group_blend_0.75",
        "group_mean", "identity", "pairwise_ranker",
        "reshrink_k2700", "reshrink_k90",
    ]
    summary = {
        (r["policy"], r["budget"]): r for r in capture["summary_by_budget"]
    }
    assert len(summary) == 16
    # Headline test numbers: the ranker halves the incumbent's
    # regret on the held-out episodes; the group mean also beats
    # the incumbent.
    assert summary[("pairwise_ranker", 300000.0)]["mean_regret"] == pytest.approx(5.32)
    assert summary[("identity", 300000.0)]["mean_regret"] == pytest.approx(10.782)
    assert summary[("group_mean", 300000.0)]["mean_regret"] == pytest.approx(8.58)
    assert summary[("pairwise_ranker", 300000.0)]["mean_realized_value"] == pytest.approx(23.346)
    assert summary[("identity", 300000.0)]["mean_realized_value"] == pytest.approx(17.884)
    for row in capture["summary_by_budget"]:
        assert row["mean_regret"] >= 0.0
        assert row["n_episodes"] == 2
        assert row["mean_solver_seconds"] >= 0.0
    with pytest.raises(ValueError, match="part 2 must evaluate"):
        comp.capture_part2_comparison(
            *_frames(_load_fixture()), _DECISION_DATES,
            horizon_matches=_HORIZON, budgets=_BUDGETS,
            min_minutes=_MIN_MINUTES, test_start=_TEST_START,
            expected_digest="0" * 16,
        )


def test_stage3_efficient_frontier_fc_09_part_2_paired_intervals_exclude_zero():
    capture = _capture()
    ranker = capture["paired_regret"]["pairwise_ranker"]["vs_identity"]
    assert ranker["mean_difference"] == pytest.approx(-5.462)
    assert ranker["ci_high"] < 0.0
    assert ranker["n_pairs"] == 4
    group_mean = capture["paired_regret"]["group_mean"]["vs_identity"]
    assert group_mean["mean_difference"] == pytest.approx(-2.124)
    assert group_mean["ci_high"] < 0.0
    realised = capture["paired_realized"]["pairwise_ranker"]["vs_identity"]
    assert realised["mean_difference"] == pytest.approx(5.462)
    assert realised["ci_low"] > 0.0
    # The ranker also separates from the group mean, not only from
    # the incumbent.
    vs_group = capture["paired_regret"]["pairwise_ranker"]["vs_group_mean"]
    assert vs_group["mean_difference"] == pytest.approx(-3.338)
    assert vs_group["ci_high"] < 0.0
    # The blends do not separate from the incumbent.
    blend = capture["paired_regret"]["group_blend_0.25"]["vs_identity"]
    assert blend["mean_difference"] == pytest.approx(0.0)
    assert blend["ci_low"] == pytest.approx(0.0)
    assert blend["ci_high"] == pytest.approx(0.0)


def test_stage3_efficient_frontier_fc_09_part_2_per_episode_and_strata():
    capture = _capture()
    assert len(capture["per_episode_regret"]) == 4
    first = capture["per_episode_regret"][0]
    assert first["episode_id"] == "ep03"
    assert first["identity"] == pytest.approx(9.432)
    assert first["pairwise_ranker"] == pytest.approx(5.828)
    for row in capture["per_episode_regret"]:
        for policy in capture["policies"]:
            assert row[policy] >= 0.0
    # Eight policies x two budgets x three exposure strata.
    assert len(capture["exposure_strata"]) == 48
    for row in capture["exposure_strata"]:
        assert row["stratum"] in ("low", "mid", "high")
        assert row["n_episodes"] == 2
        assert np.isfinite(row["mean_policy_realized"])
        assert row["mean_policy_realized"] >= 0.0
        assert row["mean_oracle_realized"] >= 0.0
    # Solver time stays small: the exact MILP is retained and cheap.
    for row in capture["solver_seconds"]:
        assert row["mean_solver_seconds"] < 0.1
        assert row["max_solver_seconds"] < 1.0


def test_stage3_efficient_frontier_fc_09_part_2_tradeoff_discrepancy():
    capture = _capture()
    tradeoff = {r["policy"]: r for r in capture["tradeoff"]}
    identity_error = tradeoff["identity"]["mean_prediction_error"]
    assert identity_error == pytest.approx(0.1044, abs=1e-3)
    # The group mean predicts worse per-90 and picks better squads.
    group_mean = tradeoff["group_mean"]
    assert group_mean["mean_prediction_error"] > identity_error
    assert group_mean["mean_regret"] < tradeoff["identity"]["mean_regret"]
    assert bool(group_mean["worse_prediction_better_regret"]) is True
    # The reshrink at k=90 shows the same discrepancy, smaller.
    reshrink = tradeoff["reshrink_k90"]
    assert reshrink["mean_prediction_error"] > identity_error
    assert reshrink["mean_regret"] < tradeoff["identity"]["mean_regret"]
    assert bool(reshrink["worse_prediction_better_regret"]) is True
    # The pairwise ranker is a pure rerank: identical prediction
    # error to the incumbent, far better regret. Prediction error
    # is blind to the decision improvement.
    ranker = tradeoff["pairwise_ranker"]
    assert ranker["mean_prediction_error"] == pytest.approx(
        identity_error, abs=1e-9
    )
    assert ranker["mean_regret"] == pytest.approx(5.32)
    assert capture["findings"]["best_test_policy"] == "pairwise_ranker"
    assert "pairwise_ranker" in capture["findings"]["headline"]
    assert len(capture["findings"]["prediction_error_vs_regret"]) == 2


def test_stage3_efficient_frontier_fc_09_part_2_spo_plus_gate_in_capture():
    capture = _capture()
    gate = capture["spo_plus_gate"]
    assert gate["sufficient"] is False
    assert gate["n_train_decisions"] == 4
    assert gate["n_features"] == 3
    assert "SPO+" in capture["findings"]["spo_plus"]
    assert "not run" in capture["findings"]["spo_plus"]
    assert "Two test episodes" in capture["findings"]["sample_size_caveat"]


def test_stage3_efficient_frontier_fc_09_part_2_test_outcomes_never_fit():
    episodes = _episodes()
    train_eps = [e for e in episodes if e.split == "train"]
    test_eps = [e for e in episodes if e.split == "test"]
    before = comp.comparison_policies(train_eps)
    # Scramble every realised value in the test windows and refit:
    # the fitted policies must not move, because fitting uses
    # training episodes only.
    fixture = _load_fixture()
    rng = np.random.default_rng(7)
    for r in fixture["vaep_rows"]:
        if r["match_date"] >= "2016-01-16":
            r["vaep"] = float(rng.uniform(0.0, 2.0))
    scrambled = _episodes(fixture)
    scrambled_train = [e for e in scrambled if e.split == "train"]
    after = comp.comparison_policies(scrambled_train)
    assert set(before) == set(after)
    for name in before:
        first = before[name](test_eps[0])
        second = after[name](test_eps[0])
        pd.testing.assert_series_equal(first["totals"], second["totals"])
        pd.testing.assert_series_equal(first["per90"], second["per90"])


def test_stage3_efficient_frontier_fc_09_part_2_capture_deterministic():
    first = _capture()
    second = _capture()
    assert first["episodes_digest"] == second["episodes_digest"]
    assert first["summary_by_budget"] == second["summary_by_budget"] or all(
        abs(a["mean_regret"] - b["mean_regret"]) < 1e-9
        and abs(a["mean_realized_value"] - b["mean_realized_value"]) < 1e-9
        for a, b in zip(
            first["summary_by_budget"], second["summary_by_budget"]
        )
    )
    assert first["paired_regret"] == second["paired_regret"]
    assert first["tradeoff"] == second["tradeoff"]
    assert first["findings"] == second["findings"]


def test_stage3_efficient_frontier_fc_09_part_2_committed_comparison_matches_capture():
    with open(_COMPARISON_PATH) as fh:
        committed = json.load(fh)
    fresh = _capture()
    assert committed["episodes_digest"] == fresh["episodes_digest"] == _DIGEST
    committed_summary = {
        (r["policy"], r["budget"]): r
        for r in committed["summary_by_budget"]
    }
    for row in fresh["summary_by_budget"]:
        other = committed_summary[(row["policy"], row["budget"])]
        assert other["mean_regret"] == pytest.approx(row["mean_regret"])
        assert other["mean_realized_value"] == pytest.approx(
            row["mean_realized_value"]
        )
    assert committed["paired_regret"] == fresh["paired_regret"]
    assert committed["paired_realized"] == fresh["paired_realized"]
    assert committed["tradeoff"] == fresh["tradeoff"]
    assert committed["spo_plus_gate"] == fresh["spo_plus_gate"]
    assert committed["findings"] == fresh["findings"]
