"""Tests for the two-stage stochastic transfer MILP module."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from effc.portfolio.portfolio import InfeasibleError
from effc.portfolio.transfer_milp import (
    compare_transfer_vs_baseline,
    deterministic_transfer_baseline,
    solve_two_stage_transfer,
)


def _toy_pool():
    return pd.DataFrame(
        {
            "player_id": [1, 2, 3, 4],
            "pos_group": ["FWD", "FWD", "MID", "MID"],
            "wage_eur": [10.0, 10.0, 10.0, 10.0],
        }
    )


def test_transfer_milp_captures_availability_recourse():
    """Stochastic MILP keeps a backup pair that stays available across scenarios."""
    pool = _toy_pool()
    # Two equally likely scenarios.
    # Player 1 is great when available, zero when absent; player 2 is the opposite.
    # Players 3 and 4 are reliable midfielders.
    ratings = np.array(
        [
            [1.0, 1.0, 0.5, 0.5],
            [1.0, 1.0, 0.5, 0.5],
        ]
    )
    availability = np.array(
        [
            [1.0, 0.0, 1.0, 1.0],
            [0.0, 1.0, 1.0, 1.0],
        ]
    )
    res = solve_two_stage_transfer(
        players=pool,
        scenario_ratings=ratings,
        scenario_availability=availability,
        probabilities=[0.5, 0.5],
        budget=30.0,
        formation={"FWD": 1, "MID": 1},
        squad_size=3,
        quota={"FWD": 1, "MID": 1},
    )
    # Must pick both forwards {1, 2} plus one midfielder to achieve 1.5 in both scenarios.
    assert {1, 2}.issubset(set(res["squad_ids"]))
    assert res["expected_objective"] == pytest.approx(1.5, abs=1e-9)
    assert res["scenario_objectives"] == pytest.approx([1.5, 1.5], abs=1e-9)


def test_transfer_milp_beats_or_ties_baseline():
    """By optimality, the stochastic MILP never trails the deterministic baseline."""
    pool = _toy_pool()
    ratings = np.array(
        [
            [1.2, 0.9, 0.6, 0.4],
            [0.8, 0.9, 0.5, 0.7],
        ]
    )
    availability = np.array(
        [
            [1.0, 0.2, 1.0, 1.0],
            [0.2, 1.0, 1.0, 1.0],
        ]
    )
    cmp = compare_transfer_vs_baseline(
        players=pool,
        scenario_ratings=ratings,
        scenario_availability=availability,
        probabilities=[0.5, 0.5],
        budget=30.0,
        formation={"FWD": 1, "MID": 1},
        squad_size=3,
        quota={"FWD": 1, "MID": 1},
    )
    assert cmp["vss"] >= -1e-9
    assert cmp["stochastic"]["expected_objective"] >= (
        cmp["baseline"]["expected_objective"] - 1e-9
    )


def test_transfer_milp_respects_max_transfers():
    pool = _toy_pool()
    ratings = np.array([[1.0, 0.2, 0.9, 0.1]])
    # Starting club holds {2, 4} and may make at most 1 outgoing transfer.
    res = solve_two_stage_transfer(
        players=pool,
        scenario_ratings=ratings,
        budget=20.0,
        formation={"FWD": 1, "MID": 1},
        squad_size=2,
        quota={"FWD": 1, "MID": 1},
        current_squad_ids=[2, 4],
        max_transfers=1,
    )
    assert res["n_outgoing"] <= 1
    assert set(res["squad_ids"]) == {1, 4}
    assert res["expected_objective"] == pytest.approx(1.1, abs=1e-9)


def test_transfer_milp_fail_closed_validation():
    pool = _toy_pool()
    ratings = np.ones((2, 4))

    with pytest.raises(ValueError, match="probabilities must sum to 1.0"):
        solve_two_stage_transfer(
            pool, ratings, budget=40.0, probabilities=[0.3, 0.3],
            formation={"FWD": 1, "MID": 1}, squad_size=2, quota={"FWD": 1, "MID": 1},
        )
    with pytest.raises(ValueError, match="scenario_availability"):
        solve_two_stage_transfer(
            pool, ratings, budget=40.0,
            scenario_availability=np.full((2, 4), 1.5),
            formation={"FWD": 1, "MID": 1}, squad_size=2, quota={"FWD": 1, "MID": 1},
        )
    with pytest.raises(ValueError, match="supplied together"):
        solve_two_stage_transfer(
            pool, ratings, budget=40.0, max_transfers=1,
            formation={"FWD": 1, "MID": 1}, squad_size=2, quota={"FWD": 1, "MID": 1},
        )
    with pytest.raises(ValueError, match="unknown player id"):
        solve_two_stage_transfer(
            pool, ratings, budget=40.0, current_squad_ids=[999], max_transfers=1,
            formation={"FWD": 1, "MID": 1}, squad_size=2, quota={"FWD": 1, "MID": 1},
        )
    with pytest.raises(InfeasibleError):
        solve_two_stage_transfer(
            pool, ratings, budget=5.0,
            formation={"FWD": 1, "MID": 1}, squad_size=2, quota={"FWD": 1, "MID": 1},
        )


def test_transfer_milp_demo_pool_real_fixture():
    """Verify feasibility and optimality dominance on the committed 268-player demo pool."""
    demo_path = Path(__file__).resolve().parents[1] / "demo" / "players.csv"
    demo = pd.read_csv(demo_path)
    n = len(demo)
    base_ratings = demo["vaep_per90"].to_numpy(dtype=float)

    # Three deterministic stress scenarios built strictly from the demo pool:
    # (0) nominal, (1) top-half availability drop, (2) high-wage players unavailable.
    ratings = np.vstack([base_ratings, base_ratings, base_ratings])
    availability = np.ones((3, n), dtype=float)
    median_rating = float(np.median(base_ratings))
    median_wage = float(np.median(demo["wage_eur"].to_numpy(dtype=float)))
    availability[1, base_ratings >= median_rating] = 0.5
    availability[2, demo["wage_eur"].to_numpy(dtype=float) >= median_wage] = 0.25

    cmp = compare_transfer_vs_baseline(
        players=demo,
        scenario_ratings=ratings,
        scenario_availability=availability,
        probabilities=[0.5, 0.25, 0.25],
        budget=500_000.0,
        formation="4-3-3",
        squad_size=23,
    )
    assert cmp["stochastic"]["squad_size"] == 23
    assert cmp["baseline"]["squad_size"] == 23
    assert cmp["stochastic"]["wage_bill"] <= 500_000.0 + 1e-6
    assert cmp["baseline"]["wage_bill"] <= 500_000.0 + 1e-6
    assert cmp["vss"] >= -1e-6
    assert len(cmp["stochastic"]["scenario_xi_ids"]) == 3
    for xi in cmp["stochastic"]["scenario_xi_ids"]:
        assert len(xi) == 11
        assert set(xi).issubset(set(cmp["stochastic"]["squad_ids"]))
