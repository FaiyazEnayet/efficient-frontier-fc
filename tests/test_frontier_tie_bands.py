"""Unit and offline integration tests for bootstrap Pareto tie-bands."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from effc.data import FixtureEventAdapter
from effc.portfolio.tie_bands import (
    bootstrap_player_values,
    compute_frontier_tie_bands,
    flag_tied_budgets,
)
from effc.ratings.ratings import build_ratings
from effc.vaep.features import featurize_match
from effc.vaep.models import train_goal_models
from effc.vaep.values import add_vaep, player_match_vaep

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


def _synthetic_pool() -> tuple[pd.DataFrame, pd.DataFrame]:
    adapter = FixtureEventAdapter(SYNTHETIC_DIR)
    matches = adapter.list_matches()
    wages = pd.read_csv(SYNTHETIC_DIR / "wages.csv").rename(
        columns={"long_name": "player"}
    )
    frames = []
    minutes_parts = []
    for mid in matches["match_id"].tolist():
        mid = int(mid)
        events = [ev.to_statsbomb_dict() for ev in adapter.load_canonical_events(mid)]
        df = featurize_match(events, match_id=mid)
        df["match_id"] = mid
        frames.append(df)
        minutes_parts.append(adapter.minutes_played(mid))

    minutes = pd.concat(minutes_parts, ignore_index=True)
    models = train_goal_models(frames, seed=42)
    pmv = pd.concat(
        [player_match_vaep(add_vaep(df, models)) for df in frames],
        ignore_index=True,
    )
    roster = (
        minutes[["player", "team", "position"]]
        .drop_duplicates(subset=["player", "team"])
        .merge(wages, on="player", how="left")
    )
    roster["value_eur"] = roster["wage_eur"] * 52.0
    roster["pos_group"] = roster["position"].map(_pos_group)
    roster["matched"] = True
    roster["match_type"] = "exact"
    roster["wage_source"] = "synthetic_fixture"
    ratings = build_ratings(pmv, minutes, roster, min_minutes=1.0)
    pmv_with_mins = pmv.merge(
        minutes[["match_id", "player_id", "minutes"]],
        on=["match_id", "player_id"],
        how="left",
    )
    return ratings, pmv_with_mins


def test_identical_noise_flags_tie_and_large_gap_separates():
    ratings = pd.DataFrame(
        {
            "player_id": ["p1", "p2", "p3", "p4"],
            "pos_group": ["MID", "MID", "MID", "MID"],
            "vaep_per90": [1.00, 1.01, 2.50, 0.20],
            "wage_eur": [10.0, 20.0, 100.0, 5.0],
            "se": [0.25, 0.25, 0.05, 0.05],
        }
    )
    result = compute_frontier_tie_bands(
        ratings,
        budgets=[15.0, 25.0, 110.0],
        squad_size=1,
        quota={"MID": 1},
        uncertainty_col="se",
        n_boot=400,
        alpha=0.05,
        seed=0,
    )
    assert len(result.bands) == 3
    assert len(result.ties) == 2

    # 15 -> 25 swaps p1 (1.00) for p2 (1.01) with wide uncertainty -> tied
    t_low = result.ties[0]
    assert (t_low.budget_a, t_low.budget_b) == (15.0, 25.0)
    assert t_low.is_tied is True
    assert t_low.ci_lower <= 0.0 <= t_low.ci_upper

    # 25 -> 110 upgrades to p3 (2.50) with tight uncertainty -> separated
    t_high = result.ties[1]
    assert (t_high.budget_a, t_high.budget_b) == (25.0, 110.0)
    assert t_high.is_tied is False
    assert t_high.ci_lower > 0.0
    assert flag_tied_budgets(result) == [(15.0, 25.0)]
    assert result.tie_groups == [(15.0, 25.0), (110.0,)]


def test_deterministic_bootstrap_draws_and_validation():
    ratings = pd.DataFrame(
        {
            "player_id": ["p1", "p2"],
            "pos_group": ["MID", "MID"],
            "vaep_per90": [0.5, 0.8],
            "wage_eur": [10.0, 20.0],
            "se": [0.1, 0.1],
        }
    )
    ids1, d1 = bootstrap_player_values(ratings, n_boot=50, seed=7, uncertainty_col="se")
    ids2, d2 = bootstrap_player_values(ratings, n_boot=50, seed=7, uncertainty_col="se")
    assert ids1 == ids2 == ["p1", "p2"]
    np.testing.assert_array_equal(d1, d2)

    with pytest.raises(ValueError, match="supply either"):
        bootstrap_player_values(ratings, n_boot=20)
    with pytest.raises(ValueError, match="n_boot"):
        bootstrap_player_values(ratings, n_boot=5, uncertainty_col="se")
    with pytest.raises(ValueError, match="alpha"):
        compute_frontier_tie_bands(
            ratings, [15.0], squad_size=1, quota={"MID": 1}, uncertainty_col="se", alpha=1.2
        )


def test_synthetic_fixture_cluster_bootstrap_tie_bands():
    ratings, pmv = _synthetic_pool()
    wages = np.sort(ratings["wage_eur"].to_numpy())
    # Feasibility-spanning budgets for a 4-player mini-squad
    budgets = [float(wages[:4].sum() * m) for m in (0.5, 1.0, 1.25, 2.0, 3.0)]

    result = compute_frontier_tie_bands(
        ratings,
        budgets=budgets,
        squad_size=4,
        quota={"GK": 1},
        player_match_df=pmv,
        n_boot=200,
        alpha=0.05,
        seed=42,
        compare_all_pairs=True,
    )
    assert len(result.infeasible_budgets) >= 1
    assert len(result.bands) >= 2

    bands_df = result.to_dataframe()
    assert (bands_df["ci_lower"] <= bands_df["ci_upper"]).all()
    assert (bands_df["wage_bill"] <= bands_df["budget"] + 1e-6).all()

    ties_df = result.ties_dataframe()
    assert not ties_df.empty
    assert (ties_df["p_b_gt_a"].between(0.0, 1.0)).all()
    assert (ties_df["jaccard"].between(0.0, 1.0)).all()

    # Exact reproducibility on same seed
    again = compute_frontier_tie_bands(
        ratings,
        budgets=budgets,
        squad_size=4,
        quota={"GK": 1},
        player_match_df=pmv,
        n_boot=200,
        alpha=0.05,
        seed=42,
        compare_all_pairs=True,
    )
    pd.testing.assert_frame_equal(bands_df, again.to_dataframe())
    pd.testing.assert_frame_equal(ties_df, again.ties_dataframe())
