"""Unit and offline integration tests for VAEP proper scoring and reliability."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from effc.data import FixtureEventAdapter
from effc.vaep.calibration import LABELS
from effc.vaep.features import featurize_match
from effc.vaep.scoring import (
    assign_pitch_zone,
    binary_crps,
    brier_skill_score,
    crps_empirical,
    ece_mce,
    evaluate_held_out_calibration,
    positional_reliability_curves,
    reliability_curve,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SYNTHETIC_DIR = REPO_ROOT / "tests" / "fixtures" / "synthetic_match"


def _pos_group(pos: str | None) -> str:
    if not pos:
        return "MID"
    p = pos.lower()
    if "goalkeeper" in p:
        return "GK"
    if "back" in p:
        return "DEF"
    if "forward" in p or "wing" in p:
        return "FWD"
    return "MID"


def _load_synthetic_frames() -> tuple[list[pd.DataFrame], pd.DataFrame]:
    adapter = FixtureEventAdapter(SYNTHETIC_DIR)
    matches = adapter.list_matches()
    frames = []
    minutes_parts = []
    for mid in matches["match_id"].tolist():
        mid = int(mid)
        events = [ev.to_statsbomb_dict() for ev in adapter.load_canonical_events(mid)]
        df = featurize_match(events, match_id=mid)
        df["match_id"] = mid
        mins = adapter.minutes_played(mid)
        mins["pos_group"] = mins["position"].map(_pos_group)
        pos_map = mins.set_index("player_id")["pos_group"].to_dict()
        df["pos_group"] = df["player_id"].map(pos_map).fillna("MID")
        frames.append(df)
        minutes_parts.append(mins)
    return frames, pd.concat(minutes_parts, ignore_index=True)


def test_brier_skill_score_known_values():
    y = np.array([1, 0, 1, 0])
    assert brier_skill_score(y, np.array([1.0, 0.0, 1.0, 0.0]), 0.5) == pytest.approx(1.0)
    assert brier_skill_score(y, np.full(4, 0.5), 0.5) == pytest.approx(0.0)
    assert brier_skill_score(y, np.array([0.0, 1.0, 0.0, 1.0]), 0.5) < 0.0
    # Degenerate zero-variance target
    assert brier_skill_score(np.zeros(4), np.zeros(4), 0.0) == 0.0
    assert brier_skill_score(np.zeros(4), np.full(4, 0.1), 0.0) == float("-inf")


def test_binary_crps_matches_brier_score():
    rng = np.random.default_rng(7)
    y = (rng.random(100) < 0.25).astype(float)
    p = rng.uniform(0.01, 0.99, size=100)
    expected = float(np.mean((y - p) ** 2))
    assert binary_crps(y, p) == pytest.approx(expected)


def test_crps_empirical_exact_and_matches_brute_force():
    rng = np.random.default_rng(123)
    y = rng.normal(size=12)
    samples = rng.normal(loc=0.1, scale=1.2, size=(12, 25))
    # Brute-force reference
    ref = []
    for yi, si in zip(y, samples):
        t1 = np.mean(np.abs(si - yi))
        t2 = 0.5 * np.mean(np.abs(si[:, None] - si[None, :]))
        ref.append(t1 - t2)
    assert crps_empirical(y, samples) == pytest.approx(float(np.mean(ref)), rel=1e-12)
    # Perfect point ensemble has zero CRPS
    assert crps_empirical(2.5, np.full(10, 2.5)) == pytest.approx(0.0)


def test_reliability_curve_and_ece_mce():
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    p = np.array([0.1, 0.1, 0.2, 0.8, 0.9, 0.9, 0.9, 0.9])
    curve = reliability_curve(y, p, n_bins=5, strategy="uniform")
    assert curve["n_samples"].sum() == len(y)
    assert set(curve.columns) == {
        "bin_idx",
        "bin_lower",
        "bin_upper",
        "n_samples",
        "mean_pred",
        "obs_rate",
        "gap",
        "abs_gap",
    }
    ece, mce = ece_mce(y, p, n_bins=5, strategy="uniform")
    assert 0.0 <= ece <= mce <= 1.0
    # Quantile bins cover every observation too
    q_curve = reliability_curve(y, p, n_bins=4, strategy="quantile")
    assert q_curve["n_samples"].sum() == len(y)


def test_input_validation_rejects_bad_inputs():
    with pytest.raises(ValueError, match="binary"):
        binary_crps([0, 2], [0.1, 0.2])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        binary_crps([0, 1], [-0.1, 0.5])
    with pytest.raises(ValueError, match="strategy"):
        reliability_curve([0, 1], [0.2, 0.8], strategy="invalid")
    with pytest.raises(ValueError, match="n_bins"):
        reliability_curve([0, 1], [0.2, 0.8], n_bins=0)
    with pytest.raises(ValueError, match="shape"):
        crps_empirical(np.zeros((2, 2)), np.zeros((2, 3)))


def test_assign_pitch_zone():
    zones = assign_pitch_zone([0.0, 34.9, 35.0, 69.9, 70.0, 105.0])
    assert zones.tolist() == [
        "defensive_third",
        "defensive_third",
        "middle_third",
        "middle_third",
        "attacking_third",
        "attacking_third",
    ]


def test_positional_reliability_curves_and_summary():
    rng = np.random.default_rng(11)
    n = 60
    df = pd.DataFrame(
        {
            "pos_group": np.repeat(["DEF", "MID", "FWD"], 20),
            "scores_incl": (rng.random(n) < 0.3).astype(int),
            "p_scores_incl": rng.uniform(0.05, 0.95, size=n),
        }
    )
    out = positional_reliability_curves(
        df, labels=("scores_incl",), group_col="pos_group", n_bins=4
    )
    summary = out["summary"]
    assert set(summary["group"]) == {"DEF", "MID", "FWD"}
    assert summary["n_samples"].sum() == n
    assert np.allclose(summary["brier"], summary["binary_crps"])
    for group in ("DEF", "MID", "FWD"):
        curve = out["curves"][(group, "scores_incl")]
        assert curve["n_samples"].sum() == 20


def test_held_out_calibration_on_synthetic_fixture_offline():
    frames, _ = _load_synthetic_frames()
    train_frames, scored_frames = [frames[0]], [frames[1]]

    # Disjointness guard rejects overlap
    with pytest.raises(ValueError, match="disjoint"):
        evaluate_held_out_calibration(train_frames, train_frames)

    report = evaluate_held_out_calibration(
        train_frames,
        scored_frames,
        group_col="pos_group",
        n_bins=3,
        seed=42,
    )
    assert report["n_train_matches"] == 1
    assert report["n_scored_matches"] == 1
    assert report["group_col"] == "pos_group"
    assert set(report["overall"]) == set(LABELS)
    for label in LABELS:
        metrics = report["overall"][label]
        assert metrics["n_samples"] == len(scored_frames[0])
        assert 0.0 <= metrics["brier"] <= 1.0
        assert metrics["binary_crps"] == pytest.approx(metrics["brier"])
        assert 0.0 <= metrics["ece"] <= metrics["mce"] <= 1.0
        assert metrics["reliability_curve"]["n_samples"].sum() == len(scored_frames[0])

    pos_summary = report["positional"]["summary"]
    assert not pos_summary.empty
    assert set(pos_summary["label"]) == set(LABELS)
    assert np.allclose(pos_summary["brier"], pos_summary["binary_crps"])
