"""Stage 3 efficient-frontier-fc U08 part 1: source contract, baseline
capture, fixture and independent oracle.

Part 1 only. No performance promotion, no model selection, no new
rating ships here: the contract freezes the shipped fixed shrinkage
(minutes / (minutes + 900)) as the baseline, records the five
player-value baselines as proposed specifications, and the oracle in
evaluation/player_value_oracle.py scores held-forward forecasts
independently of the shipped ratings module.

The fixture is synthetic player-match data, built deterministically
from a seed. It is not real StatsBomb data: no tuned shrinkage,
cutoff or model is selected using it, and the frozen test split
(matches 501-505) is never scored in part 1.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

from effc.evaluation import player_value_oracle as oracle
from effc.models import player_exposure as exposure
from effc.models import player_value as contract
from effc.ratings.ratings import build_ratings

TRAIN_IDS = tuple(range(301, 311))
VALIDATION_IDS = tuple(range(401, 406))
TEST_IDS = tuple(range(501, 506))
FIXTURE_SEED = 11

BASELINE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "runs",
    "u08_part1_baseline.json",
)

# (player_id, pos_group, team) roster: 24 players across four groups.
ROSTER = (
    [(i, "GK", f"Team {chr(65 + (i % 4))}") for i in (1, 2, 3)]
    + [(i, "DEF", f"Team {chr(65 + (i % 4))}") for i in range(4, 11)]
    + [(i, "MID", f"Team {chr(65 + (i % 4))}") for i in range(11, 19)]
    + [(i, "FWD", f"Team {chr(65 + (i % 4))}") for i in range(19, 25)]
)
GROUP_SKILL = {"GK": 0.05, "DEF": 0.10, "MID": 0.20, "FWD": 0.30}
# Player 24 trains but never appears in validation (missing-later case).
# Player 23 appears in train and validation but never in test.
# Player 22 barely plays in training and falls below min_minutes.
NEVER_IN_VALIDATION = {24}
NEVER_IN_TEST = {23, 24}
LOW_MINUTES_TRAIN = {22}


def build_fixture_frames():
    """Deterministic synthetic player-match, minutes and wage frames.

    Each appearance contributes true per-90 skill times minutes/90
    plus small noise, so the fixture has real signal for the oracle
    to score without any tuned parameter.
    """
    rng = np.random.default_rng(FIXTURE_SEED)
    skill = {}
    for pid, group, _ in ROSTER:
        skill[pid] = max(
            0.01, GROUP_SKILL[group] + float(rng.normal(0, 0.03)))
    pm_rows, min_rows = [], []
    for mid in TRAIN_IDS + VALIDATION_IDS + TEST_IDS:
        for pid, group, team in ROSTER:
            if mid in VALIDATION_IDS and pid in NEVER_IN_VALIDATION:
                continue
            if mid in TEST_IDS and pid in NEVER_IN_TEST:
                continue
            if mid in TRAIN_IDS and pid in LOW_MINUTES_TRAIN:
                # Only two brief training appearances.
                if mid not in (301, 302):
                    continue
                minutes = 60.0
            elif rng.random() < 0.85:
                minutes = float(rng.integers(45, 91))
            else:
                continue
            vaep = skill[pid] * minutes / 90.0 + float(rng.normal(0, 0.05))
            pm_rows.append({
                "match_id": mid, "player_id": pid,
                "player": f"Player {pid:02d}", "team": team,
                "vaep": vaep,
            })
            min_rows.append({
                "match_id": mid, "player_id": pid, "minutes": minutes,
                "position": group,
            })
    pm = pd.DataFrame(pm_rows)
    minutes = pd.DataFrame(min_rows)
    wage_map = pd.DataFrame([
        {"player": f"Player {pid:02d}", "team": team,
         "wage_eur": float(1_000_000 + pid * 250_000),
         "value_eur": float(5_000_000 + pid * 1_000_000),
         "pos_group": group, "matched": True,
         "wage_source": "test_fixture"}
        for pid, group, team in ROSTER
    ])
    return {"player_match": pm, "minutes": minutes, "wage_map": wage_map,
            "skill": skill}


def split_frames(frames, match_ids):
    """Restrict player-match and minutes frames to a match set."""
    ids = set(match_ids)
    return (
        frames["player_match"][frames["player_match"]["match_id"].isin(ids)],
        frames["minutes"][frames["minutes"]["match_id"].isin(ids)],
    )


@pytest.fixture(scope="module")
def fixture_frames():
    return build_fixture_frames()


@pytest.fixture(scope="module")
def split_registry():
    return oracle.SplitRegistry(TRAIN_IDS, VALIDATION_IDS, TEST_IDS)


def test_stage3_efficient_frontier_fc_08_part_1_contract_freezes_original_shrink():
    assert contract.ORIGINAL_SHRINK_K == 900.0
    assert contract.ORIGINAL_MIN_MINUTES == 270.0
    assert contract.CONTRACT_VERSION == 1
    assert contract.contract_digest() == contract.contract_digest()
    assert len(contract.contract_digest()) == 16


def test_stage3_efficient_frontier_fc_08_part_1_baseline_specs_proposed_only():
    keys = [s["key"] for s in contract.BASELINE_SPECS]
    assert keys == ["raw", "group_mean", "fixed_shrink",
                    "empirical_bayes", "uncertainty_aware"]
    for spec in contract.BASELINE_SPECS:
        assert spec["status"] == "proposed"
        assert spec["evaluated"] is False
        assert spec["selected"] is False
        assert spec["required_inputs"], spec["key"]
    fixed = contract.baseline_spec("fixed_shrink")
    assert fixed["shrink_k"] == 900.0
    assert fixed["min_minutes"] == 270.0
    assert fixed["name"] == "fixed shrink (original)"
    with pytest.raises(KeyError):
        contract.baseline_spec("no_such_baseline")


def test_stage3_efficient_frontier_fc_08_part_1_fixed_shrink_matches_build_ratings(
    fixture_frames,
):
    train_pm, train_minutes = split_frames(fixture_frames, TRAIN_IDS)
    ratings = build_ratings(
        train_pm, train_minutes, fixture_frames["wage_map"],
        min_minutes=contract.ORIGINAL_MIN_MINUTES,
        shrink_k=contract.ORIGINAL_SHRINK_K,
    )
    group_mean = contract.group_means(ratings)
    recomputed = contract.fixed_shrink_rating(
        ratings["vaep_per90_raw"],
        ratings["pos_group"].map(group_mean),
        ratings["minutes"],
    )
    np.testing.assert_allclose(recomputed, ratings["vaep_per90"], rtol=1e-12)
    np.testing.assert_allclose(
        ratings["shrink_w"],
        ratings["minutes"] / (ratings["minutes"] + 900.0), rtol=1e-12)
    # A player with almost no minutes sits almost exactly on the mean.
    low = ratings.loc[ratings["minutes"].idxmin()]
    assert abs(low["vaep_per90"]
               - group_mean[low["pos_group"]]) < abs(
        low["vaep_per90_raw"] - group_mean[low["pos_group"]])
    # The low-minutes training player never makes the ratings.
    assert 22 not in set(ratings["player_id"])


def test_stage3_efficient_frontier_fc_08_part_1_group_means_match_manual(
    fixture_frames,
):
    train_pm, train_minutes = split_frames(fixture_frames, TRAIN_IDS)
    ratings = build_ratings(
        train_pm, train_minutes, fixture_frames["wage_map"])
    means = contract.group_means(ratings)
    for group, rows in ratings.groupby("pos_group"):
        assert means[group] == pytest.approx(
            rows["vaep_per90_raw"].mean())
    assert set(means.index) == {"GK", "DEF", "MID", "FWD"}


def test_stage3_efficient_frontier_fc_08_part_1_leakage_gate_rejects_future():
    assert contract.validate_candidate_columns(
        ["vaep_per90_raw", "pos_group", "minutes", "role"]) is True
    for bad in contract.FORBIDDEN_FUTURE_COLUMNS:
        with pytest.raises(ValueError, match="future"):
            contract.validate_candidate_columns(["minutes", bad])
    assert contract.validate_no_u08_selection() is True
    assert contract.leakage_gate_statement().startswith(
        "No U08 baseline is evaluated")


def test_stage3_efficient_frontier_fc_08_part_1_exposure_is_past_only():
    rate = exposure.past_participation_rate([8, 5, 0], [10, 10, 0])
    assert rate[0] == pytest.approx(0.8)
    assert rate[1] == pytest.approx(0.5)
    assert np.isnan(rate[2])
    with pytest.raises(ValueError, match="cannot exceed"):
        exposure.past_participation_rate([11], [10])
    assert exposure.past_minutes_per_match([450.0, 0.0], [5, 0]).tolist() \
        == pytest.approx([90.0, 0.0])
    assert exposure.stable_exposure_minutes(560.0, 10, 5) == 280.0
    assert exposure.validate_exposure_features(
        list(exposure.ALLOWED_PAST_FEATURES)) is True
    for bad in exposure.FORBIDDEN_FUTURE_FEATURES:
        with pytest.raises(ValueError, match="future"):
            exposure.validate_exposure_features(["past_minutes", bad])


def test_stage3_efficient_frontier_fc_08_part_1_exposure_summary(
    fixture_frames,
):
    train_pm, train_minutes = split_frames(fixture_frames, TRAIN_IDS)
    past = train_minutes.copy()
    past["appeared"] = True
    summary = exposure.exposure_summary(past)
    assert set(summary["player_id"]) == set(
        train_minutes["player_id"].unique())
    row = summary.loc[summary["player_id"] == 1].iloc[0]
    assert row["past_matches_played"] <= row["past_matches_available"]
    assert row["past_participation_rate"] == pytest.approx(
        row["past_matches_played"] / row["past_matches_available"])
    assert exposure.exposure_summary(
        pd.DataFrame(columns=["player_id", "match_id", "minutes",
                              "appeared"])).empty


def test_stage3_efficient_frontier_fc_08_part_1_split_registry_disjoint_and_frozen(
    split_registry,
):
    assert split_registry.train_ids == list(TRAIN_IDS)
    assert split_registry.validation_ids == list(VALIDATION_IDS)
    assert split_registry.test_ids == list(TEST_IDS)
    assert split_registry.digest == oracle.SplitRegistry(
        TRAIN_IDS, VALIDATION_IDS, TEST_IDS).digest
    assert len(split_registry.digest) == 16
    d = split_registry.to_dict()
    assert d["train_ids"] == list(TRAIN_IDS)
    assert d["test_ids"] == list(TEST_IDS)
    with pytest.raises(ValueError, match="overlap"):
        oracle.SplitRegistry((301, 302), (302,), (501,))
    with pytest.raises(ValueError, match="overlap"):
        oracle.SplitRegistry((301,), (401,), (301,))


def test_stage3_efficient_frontier_fc_08_part_1_oracle_errors_match_manual():
    pred = pd.Series([0.20, 0.10, 0.30], index=[1, 2, 3])
    real = pd.Series([0.22, 0.08, 0.25], index=[1, 2, 3])
    out = oracle.held_forward_errors(pred, real)
    manual = np.array([-0.02, 0.02, 0.05])
    assert out["n_scored"] == 3
    assert out["mse"] == pytest.approx(float(np.mean(manual ** 2)))
    assert out["mae"] == pytest.approx(float(np.mean(np.abs(manual))))
    assert out["bias"] == pytest.approx(float(np.mean(manual)))
    # A player with no later appearance is not scored as zero.
    out2 = oracle.held_forward_errors(
        pd.Series([0.20, 0.10], index=[1, 4]), real)
    assert out2["n_scored"] == 1


def test_stage3_efficient_frontier_fc_08_part_1_oracle_minutes_and_ranks():
    pred_m = pd.Series([500.0, 300.0, 0.0], index=[1, 2, 3])
    real_m = pd.Series([450.0, 350.0], index=[1, 2])
    q = oracle.minutes_prediction_quality(pred_m, real_m)
    assert q["n_scored"] == 3
    assert q["mae"] == pytest.approx((50.0 + 50.0 + 0.0) / 3)
    assert q["bias"] == pytest.approx((50.0 - 50.0 + 0.0) / 3)
    pred = pd.Series([0.3, 0.2, 0.1], index=[1, 2, 3])
    assert oracle.rank_correlation(
        pred, pd.Series([0.3, 0.2, 0.1], index=[1, 2, 3])) == pytest.approx(1.0)
    assert oracle.rank_correlation(
        pred, pd.Series([0.1, 0.2, 0.3], index=[1, 2, 3])) == pytest.approx(-1.0)
    assert oracle.rank_correlation(
        pd.Series([0.3], index=[1]),
        pd.Series([0.3], index=[1])) == 0.0
    top = oracle.top_k_overlap(
        pred, pd.Series([0.25, 0.3, 0.05], index=[1, 2, 3]), k=2)
    assert top["overlap"] == 2
    assert top["overlap_share"] == pytest.approx(1.0)
    assert top["predicted_top_k"] == [1, 2]
    assert top["realized_top_k"] == [2, 1]


def test_stage3_efficient_frontier_fc_08_part_1_oracle_squad_value_and_regret():
    totals = pd.Series([5.0, 4.0, 3.0, 2.0], index=[1, 2, 3, 4])
    out = oracle.squad_value_and_regret([3, 4], totals, squad_size=2)
    assert out["realized_value"] == pytest.approx(5.0)
    assert out["oracle_value"] == pytest.approx(9.0)
    assert out["regret"] == pytest.approx(4.0)
    assert out["oracle_ids"] == [1, 2]
    best = oracle.squad_value_and_regret([1, 2], totals, squad_size=2)
    assert best["regret"] == pytest.approx(0.0)
    assert best["realized_value"] == pytest.approx(9.0)


def test_stage3_efficient_frontier_fc_08_part_1_oracle_missing_and_by_position(
    fixture_frames,
):
    train_pm, _ = split_frames(fixture_frames, TRAIN_IDS)
    val_pm, val_minutes = split_frames(fixture_frames, VALIDATION_IDS)
    missing = oracle.missing_later_appearances(
        train_pm["player_id"], val_pm["player_id"])
    assert 24 in missing["missing_ids"]
    assert missing["n_missing"] >= 1
    assert missing["n_train"] == len(set(train_pm["player_id"]))
    pred = pd.Series([0.2, 0.1, 0.3, 0.15], index=[1, 2, 3, 4])
    real = pd.Series([0.22, 0.08, 0.25, 0.15], index=[1, 2, 3, 4])
    pos = pd.Series(["GK", "GK", "DEF", "DEF"], index=[1, 2, 3, 4])
    by_pos = oracle.errors_by_position(pred, real, pos)
    assert set(by_pos) == {"GK", "DEF"}
    assert by_pos["GK"]["n"] == 2
    assert by_pos["GK"]["mae"] == pytest.approx(0.02)
    assert by_pos["DEF"]["mse"] == pytest.approx(
        (0.05 ** 2 + 0.0 ** 2) / 2)


def test_stage3_efficient_frontier_fc_08_part_1_fixture_is_deterministic():
    a = build_fixture_frames()
    b = build_fixture_frames()
    pd.testing.assert_frame_equal(a["player_match"], b["player_match"])
    pd.testing.assert_frame_equal(a["minutes"], b["minutes"])
    pd.testing.assert_frame_equal(a["wage_map"], b["wage_map"])
    assert a["skill"] == b["skill"]
    # Train, validation and test cover disjoint match sets.
    pm = a["player_match"]
    assert set(pm[pm["match_id"].isin(TRAIN_IDS)]["match_id"]).isdisjoint(
        VALIDATION_IDS)
    assert set(pm[pm["match_id"].isin(VALIDATION_IDS)]["match_id"]).isdisjoint(
        TEST_IDS)


def test_stage3_efficient_frontier_fc_08_part_1_baseline_capture_frozen(
    fixture_frames, split_registry,
):
    train_pm, train_minutes = split_frames(fixture_frames, TRAIN_IDS)
    val_pm, val_minutes = split_frames(fixture_frames, VALIDATION_IDS)
    captured = oracle.baseline_capture(
        train_pm, train_minutes, fixture_frames["wage_map"],
        val_pm, val_minutes, split_registry)
    assert captured["baseline"] == "fixed_shrink"
    assert captured["shrink_k"] == 900.0
    assert captured["min_minutes"] == 270.0
    assert captured["contract_digest"] == contract.contract_digest()
    assert captured["split_digest"] == split_registry.digest
    assert captured["per90_errors"]["n_scored"] > 0
    assert captured["per90_errors"]["mse"] >= 0.0
    assert captured["per90_errors"]["mae"] >= 0.0
    assert -1.0 <= captured["rank_correlation"] <= 1.0
    assert 0.0 <= captured["top_k"]["overlap_share"] <= 1.0
    assert captured["squad"]["regret"] >= 0.0
    assert captured["squad"]["realized_value"] <= \
        captured["squad"]["oracle_value"]
    assert 24 in captured["missing"]["missing_ids"]
    assert set(captured["errors_by_position"]) <= {"GK", "DEF", "MID", "FWD"}
    # The frozen artifact records the same capture.
    assert os.path.exists(BASELINE_PATH), "runs/u08_part1_baseline.json missing"
    with open(BASELINE_PATH) as fh:
        frozen = json.load(fh)
    assert frozen["contract_digest"] == captured["contract_digest"]
    assert frozen["split_digest"] == captured["split_digest"]
    assert frozen["baseline"] == captured["baseline"]
    assert frozen["n_train_players"] == captured["n_train_players"]
    assert frozen["per90_errors"]["mse"] == pytest.approx(
        captured["per90_errors"]["mse"], abs=1e-12)
    assert frozen["per90_errors"]["mae"] == pytest.approx(
        captured["per90_errors"]["mae"], abs=1e-12)
    assert frozen["minutes_quality"]["mae"] == pytest.approx(
        captured["minutes_quality"]["mae"], abs=1e-12)
    assert frozen["rank_correlation"] == pytest.approx(
        captured["rank_correlation"], abs=1e-12)
    assert frozen["squad"]["regret"] == pytest.approx(
        captured["squad"]["regret"], abs=1e-12)
    assert frozen["missing"]["missing_ids"] == \
        captured["missing"]["missing_ids"]
    # The frozen test split is never scored in part 1.
    assert set(frozen["split"]["test_ids"]) == set(TEST_IDS)
    assert set(frozen["split"]["validation_ids"]) == set(VALIDATION_IDS)
