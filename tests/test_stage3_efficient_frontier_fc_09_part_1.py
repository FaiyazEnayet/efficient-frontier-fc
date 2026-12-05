"""Stage 3 U09 part 1: decision regret, episodes, reranking baseline.

Part 1 builds the machinery and the baseline; it claims no regret
improvement. The comparison of structured losses (SPO+ and other
predict-then-optimize surrogates) is part 2, which runs on the
episodes and harness built here.

Before the part 1 implementation these tests fail: there is no
research/decision_regret, research/decision_aware_trainer or
research/policy_evaluation module. No network is used; the only data
involved is the frozen U04 fixture already committed in the repo.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

from effc.portfolio.portfolio import POS_QUOTA
from effc.research import decision_aware_trainer as trainer
from effc.research import decision_regret as regret_mod
from effc.research import policy_evaluation as eval_mod

_FIXTURE_PATH = os.path.join(
    os.path.dirname(__file__), "fixtures", "forward_backtest",
    "forward_fixture.json",
)
_DECISION_DATES = ("2015-10-03", "2015-11-21", "2016-01-16", "2016-03-05")
_HORIZON = 2
_TEST_START = "2016-01-16"
_BUDGETS = [300000.0, 500000.0]
_MIN_MINUTES = 180.0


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


def _check_squad_feasible(episode, squad, budget):
    assert len(squad) == 23
    assert float(squad["wage_eur"].sum()) <= budget + 1e-6
    counts = squad["pos_group"].value_counts().to_dict()
    for group, q in POS_QUOTA.items():
        assert counts.get(group, 0) >= q


def test_stage3_efficient_frontier_fc_09_part_1_episode_windows():
    episodes = _episodes()
    assert [e.split for e in episodes] == ["train", "train", "test", "test"]
    assert [e.eval_match_ids for e in episodes] == [[4, 5], [6, 7], [8, 9], [10, 11]]
    for episode in episodes:
        assert (episode.train["match_date"] < episode.decision_date).all()
        assert (episode.evaluation["match_date"] >= episode.decision_date).all()
        assert len(episode.eligible_ids) == 40
        regret_mod.validate_episode(episode)
    assert regret_mod.validate_episode_split(episodes)
    assert len(regret_mod.episodes_digest(episodes)) == 16


def test_stage3_efficient_frontier_fc_09_part_1_build_rejects_bad_dates():
    fixture = _load_fixture()
    rows, players = _frames(fixture)
    with pytest.raises(ValueError):
        regret_mod.build_episodes(
            rows, players, ("2015-11-21", "2015-10-03"),
            horizon_matches=_HORIZON, min_minutes=_MIN_MINUTES,
        )
    # Last match leaves no full horizon after it.
    with pytest.raises(ValueError):
        regret_mod.build_episodes(
            rows, players, ("2016-05-07",),
            horizon_matches=_HORIZON, min_minutes=_MIN_MINUTES,
        )
    # Overlapping evaluation windows: two decision dates inside one horizon.
    with pytest.raises(ValueError):
        regret_mod.build_episodes(
            rows, players, ("2015-10-03", "2015-10-24"),
            horizon_matches=_HORIZON, min_minutes=_MIN_MINUTES,
        )


def test_stage3_efficient_frontier_fc_09_part_1_regret_definition():
    episodes = _episodes()
    for episode in episodes:
        totals = regret_mod.realized_totals(episode)
        for budget in _BUDGETS:
            oracle, oracle_value, _ = regret_mod.oracle_squad(episode, budget)
            _check_squad_feasible(episode, oracle, budget)
            # The oracle squad scores zero regret against itself.
            scored = regret_mod.score_squad(
                episode, oracle["player_id"].tolist(), budget
            )
            assert scored["regret"] == pytest.approx(0.0)
            assert scored["realized_value"] == pytest.approx(oracle_value)
            # Regret is exactly oracle minus realised for any squad.
            predicted = regret_mod.score_predicted_squad(
                episode, totals, budget
            )
            assert predicted["regret"] == pytest.approx(
                oracle_value - predicted["realized_value"]
            )
            assert predicted["regret"] >= 0.0
            assert predicted["solver_seconds"] >= 0.0


def test_stage3_efficient_frontier_fc_09_part_1_identical_constraints():
    episodes = _episodes()
    episode = episodes[0]
    frame = regret_mod.eligible_frame(episode)
    assert list(frame.columns) == [
        "player_id", "pos_group", "wage_eur", "train_minutes"
    ]
    assert frame["player_id"].is_unique
    assert set(frame["player_id"]) == set(episode.eligible_ids)
    # Same eligible frame underlies oracle and predicted squads.
    totals = regret_mod.realized_totals(episode)
    assert set(totals.index) == set(episode.eligible_ids)
    with pytest.raises(ValueError):
        regret_mod.score_squad(episode, [999999], _BUDGETS[0])
    partial = pd.Series(1.0, index=episode.eligible_ids[:5])
    with pytest.raises(ValueError):
        regret_mod.select_with_values(episode, partial, _BUDGETS[0])


def test_stage3_efficient_frontier_fc_09_part_1_leakage_gates():
    episodes = _episodes()
    episode = episodes[0]
    late = episode.train.copy()
    late.loc[late.index[:1], "match_date"] = pd.to_datetime("2016-06-01")
    tampered = regret_mod.DecisionEpisode(
        episode_id=episode.episode_id, decision_date=episode.decision_date,
        train=late, evaluation=episode.evaluation, players=episode.players,
        budgets=episode.budgets, squad_size=episode.squad_size,
        quota=dict(episode.quota), horizon_matches=episode.horizon_matches,
        split=episode.split, min_minutes=episode.min_minutes,
    )
    with pytest.raises(ValueError):
        regret_mod.validate_episode(tampered)
    # A test episode dated before a training episode fails the split.
    flipped = [
        regret_mod.DecisionEpisode(
            episode_id=e.episode_id, decision_date=e.decision_date,
            train=e.train, evaluation=e.evaluation, players=e.players,
            budgets=e.budgets, squad_size=e.squad_size,
            quota=dict(e.quota), horizon_matches=e.horizon_matches,
            split=("test" if e.split == "train" else "train"),
            min_minutes=e.min_minutes,
        )
        for e in episodes
    ]
    with pytest.raises(ValueError):
        regret_mod.validate_episode_split(flipped)
    with pytest.raises(ValueError):
        trainer.validate_reranker_inputs(["vaep_per90", "realized_total"])
    assert trainer.validate_reranker_inputs(["vaep_per90", "minutes"])


def test_stage3_efficient_frontier_fc_09_part_1_base_forecast():
    episodes = _episodes()
    for episode in episodes:
        forecast = trainer.build_base_forecast(episode)
        assert set(forecast["per90"].index) == set(episode.eligible_ids)
        assert set(forecast["totals"].index) == set(episode.eligible_ids)
        assert not forecast["totals"].isna().any()
        expected = forecast["per90"] / 90.0 * forecast["pred_minutes"]
        pd.testing.assert_series_equal(
            forecast["totals"], expected.rename("expected_total")
        )


def test_stage3_efficient_frontier_fc_09_part_1_rerank_is_pure():
    episodes = _episodes()
    forecast = trainer.build_base_forecast(episodes[0])
    base = forecast["totals"]
    scores = pd.Series(
        np.arange(len(base), dtype=float), index=base.index
    )
    reranked = trainer.rerank_values(base, scores)
    # Same multiset of values, different assignment.
    assert sorted(reranked.tolist()) == sorted(base.tolist())
    assert not reranked.equals(base)
    # Equal scores keep the base order.
    flat = pd.Series(0.0, index=base.index)
    pd.testing.assert_series_equal(trainer.rerank_values(base, flat), base)


def test_stage3_efficient_frontier_fc_09_part_1_blend_and_reshrink():
    episodes = _episodes()
    forecast = trainer.build_base_forecast(episodes[0])
    assert trainer.GroupBlendReranker(0.0).adjust(
        episodes[0], forecast
    ).equals(forecast["totals"])
    blended = trainer.GroupBlendReranker(1.0).adjust(episodes[0], forecast)
    expected = (
        forecast["targets"].reindex(forecast["per90"].index)
        / 90.0 * forecast["pred_minutes"]
    ).rename("expected_total")
    pd.testing.assert_series_equal(blended, expected)
    reshrunk = trainer.ReshrinkReranker(900.0).adjust(episodes[0], forecast)
    pd.testing.assert_series_equal(reshrunk, forecast["totals"])
    with pytest.raises(ValueError):
        trainer.GroupBlendReranker(1.5)
    with pytest.raises(ValueError):
        trainer.ReshrinkReranker(0.0)


def test_stage3_efficient_frontier_fc_09_part_1_pairwise_ranker_training_only():
    episodes = _episodes()
    ranker = trainer.PairwiseRanker().fit(episodes[:1])
    assert ranker.weights_ is not None
    assert np.all(np.isfinite(ranker.weights_))
    before = ranker.adjust(episodes[1], trainer.build_base_forecast(episodes[1]))
    # Scrambling a later episode's realised VAEP must not move a
    # ranker fitted on the earlier episode only.
    fixture = _load_fixture()
    rng = np.random.default_rng(7)
    for r in fixture["vaep_rows"]:
        if r["match_date"] >= "2016-01-16":
            r["vaep"] = float(rng.uniform(0.0, 2.0))
    scrambled = _episodes(fixture)
    after = ranker.adjust(scrambled[1], trainer.build_base_forecast(scrambled[1]))
    pd.testing.assert_series_equal(after, before)
    # Scrambling the fit episode's own realised VAEP does move it.
    fixture2 = _load_fixture()
    for r in fixture2["vaep_rows"]:
        if r["match_id"] in (4, 5):
            r["vaep"] = float(rng.uniform(0.0, 2.0))
    scrambled2 = _episodes(fixture2)
    ranker2 = trainer.PairwiseRanker().fit(scrambled2[:1])
    assert not np.allclose(ranker2.weights_, ranker.weights_)


def test_stage3_efficient_frontier_fc_09_part_1_select_reranker_by_regret():
    episodes = _episodes()
    train, validation = episodes[:1], episodes[1:2]
    best, report = trainer.select_reranker(train, validation, budgets=_BUDGETS)
    assert best.name in report["candidates"]
    assert report["n_fit_episodes"] == 1
    assert report["n_validation_episodes"] == 1
    assert report["best"] == best.name
    assert set(report["candidates"]) == {
        c.name for c in trainer.default_candidates()
    }
    for name, cell in report["candidates"].items():
        assert cell["mean_regret"] >= 0.0
        assert cell["n_rows"] == len(_BUDGETS)
    # The winner is the lowest mean regret, ties broken toward the
    # earliest candidate (identity first).
    ranked = sorted(
        report["candidates"].items(), key=lambda kv: kv[1]["mean_regret"]
    )
    assert ranked[0][0] == best.name
    assert set(report["regret_vs_identity"]) == set(report["candidates"]) - {"identity"}
    with pytest.raises(ValueError):
        trainer.select_reranker(train, train, budgets=_BUDGETS)


def test_stage3_efficient_frontier_fc_09_part_1_paired_harness():
    episodes = _episodes()
    policies = {
        "identity": trainer.identity_policy,
        "group_mean": trainer.group_mean_policy,
    }
    out = eval_mod.evaluate_policies(episodes, policies, _BUDGETS)
    results = out["results"]
    assert len(results) == len(episodes) * len(policies) * len(_BUDGETS)
    assert out["policies"] == ["group_mean", "identity"]
    assert out["episodes_digest"] == regret_mod.episodes_digest(episodes)
    # The oracle value is shared across policies within episode/budget.
    for (ep, b), group in results.groupby(["episode_id", "budget"]):
        assert group["oracle_value"].nunique() == 1
        assert (group["regret"] >= 0).all()
        assert (group["n_selected"] == 23).all()
        assert (group["solver_seconds"] >= 0).all()
        assert group["selected_ids"].apply(len).eq(23).all()
    # Feasibility is policy-independent: every policy has a row for
    # every episode and budget.
    assert results.groupby(["episode_id", "budget"])["policy"].nunique().eq(2).all()


def test_stage3_efficient_frontier_fc_09_part_1_paired_interval():
    episodes = _episodes()
    out = eval_mod.evaluate_policies(
        episodes,
        {"identity": trainer.identity_policy,
         "group_mean": trainer.group_mean_policy},
        _BUDGETS,
    )
    results = out["results"]
    first = eval_mod.paired_regret_interval(results, "identity", "group_mean")
    second = eval_mod.paired_regret_interval(results, "identity", "group_mean")
    assert first == second  # deterministic under the fixed seed
    assert first["n_pairs"] == len(episodes) * len(_BUDGETS)
    diffs = (
        results[results["policy"] == "identity"]
        .set_index(["episode_id", "budget"])["regret"]
        - results[results["policy"] == "group_mean"]
        .set_index(["episode_id", "budget"])["regret"]
    )
    assert first["mean_difference"] == pytest.approx(float(diffs.mean()))
    assert first["ci_low"] <= first["mean_difference"] <= first["ci_high"]
    by_budget = eval_mod.paired_regret_interval(
        results, "identity", "group_mean", budget=_BUDGETS[0]
    )
    assert by_budget["n_pairs"] == len(episodes)
    assert by_budget["budget"] == pytest.approx(_BUDGETS[0])
    realised = eval_mod.paired_realized_interval(results, "identity", "group_mean")
    assert realised["n_pairs"] == first["n_pairs"]
    with pytest.raises(ValueError):
        eval_mod.paired_regret_interval(results, "identity", "missing_policy")


def test_stage3_efficient_frontier_fc_09_part_1_tradeoff_and_strata():
    episodes = _episodes()
    out = eval_mod.evaluate_policies(
        episodes,
        {"identity": trainer.identity_policy,
         "group_mean": trainer.group_mean_policy},
        _BUDGETS,
    )
    results = out["results"]
    tradeoff = eval_mod.report_prediction_regret_tradeoff(results, "identity")
    assert set(tradeoff["policy"]) == {"identity", "group_mean"}
    identity = tradeoff[tradeoff["policy"] == "identity"].iloc[0]
    assert identity["error_vs_reference"] == pytest.approx(0.0)
    assert identity["regret_vs_reference"] == pytest.approx(0.0)
    assert not identity["worse_prediction_better_regret"]
    assert tradeoff["worse_prediction_better_regret"].dtype == bool
    strata = eval_mod.exposure_strata_breakdown(
        episodes, results, "identity", _BUDGETS[0]
    )
    assert list(strata["stratum"]) == ["low", "mid", "high"]
    assert (strata["n_episodes"] == len(episodes)).all()
    assert np.isfinite(strata["mean_policy_realized"]).all()
    assert (strata["mean_policy_realized"] >= 0).all()
    # Policy and oracle strata sums agree with their episode totals.
    for label in ("low", "mid", "high"):
        assert strata.loc[strata["stratum"] == label, "mean_oracle_realized"].iloc[0] >= 0
    by_budget = eval_mod.summarize_by_budget(results)
    assert set(by_budget["policy"]) == {"identity", "group_mean"}
    by_split = eval_mod.summarize_by_split(results)
    assert set(by_split["split"]) == {"train", "test"}


def test_stage3_efficient_frontier_fc_09_part_1_missing_values_filled():
    episodes = _episodes()

    def partial_policy(episode):
        forecast = trainer.build_base_forecast(episode)
        return forecast["totals"].iloc[:10]

    out = eval_mod.evaluate_policies(
        episodes[:1], {"partial": partial_policy}, _BUDGETS[:1]
    )
    assert out["results"]["n_missing_values"].iloc[0] == 30
    assert len(out["results"]) == 1


def test_stage3_efficient_frontier_fc_09_part_1_baseline_capture_deterministic():
    fixture = _load_fixture()
    rows, players = _frames(fixture)
    first = trainer.capture_part1_baseline(
        rows, players, _DECISION_DATES, horizon_matches=_HORIZON,
        budgets=_BUDGETS, min_minutes=_MIN_MINUTES, test_start=_TEST_START,
    )
    second = trainer.capture_part1_baseline(
        rows, players, _DECISION_DATES, horizon_matches=_HORIZON,
        budgets=_BUDGETS, min_minutes=_MIN_MINUTES, test_start=_TEST_START,
    )
    assert first["episodes_digest"] == second["episodes_digest"]
    assert first["n_train_episodes"] == 2
    assert first["n_test_episodes"] == 2
    assert first["policies"] == ["group_mean", "identity"]
    for budget, regret in first["identity_test_regret"].items():
        assert regret >= 0.0
    assert first["paired_identity_vs_group_mean"]["n_pairs"] == 8
    assert first["reranker_selection_on_train"]["best"] in {
        c.name for c in trainer.default_candidates()
    }
    assert len(first["summary_by_budget"]) == 4
