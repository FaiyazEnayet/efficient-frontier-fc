"""Walk-forward point-in-time causality and deterministic MILP invariant tests.

Verifies two core guarantees without touching the archived StatsBomb corpus:
1. Point-in-time causality: future-match poisoning leaves pre-cutoff decision
   schedules, cache keys, and canonical hashes unchanged; same-day or future
   pooled-training matches, wage snapshots, or overlapping scored match IDs
   fail closed with PointInTimeError.
2. Deterministic MILP & two-stage recourse invariants: repeated solves are
   identical, relaxing the wage budget never worsens the optimal objective,
   stochastic recourse never trails the deterministic baseline, and every
   feasible squad satisfies budget, squad-size, XI, quota, and transfer-cap
   constraints across edge cases.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from effc.evaluation.forward_backtest import (
    PointInTimeError,
    assert_pool_point_in_time,
    build_decision_schedule,
    canonical_hash,
    check_pool_point_in_time,
    decision_cache_key,
    validate_decision,
)
from effc.portfolio.portfolio import InfeasibleError
from effc.portfolio.transfer_milp import (
    compare_transfer_vs_baseline,
    solve_two_stage_transfer,
)


def _sample_matches() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": [101, 102, 103, 104, 105, 106],
            "match_date": pd.to_datetime(
                [
                    "2025-08-15",
                    "2025-09-01",
                    "2025-10-01",
                    "2025-11-01",
                    "2025-12-01",
                    "2026-01-15",
                ]
            ),
        }
    )


def _pool_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "player_id": [1, 2, 3, 4, 5, 6],
            "pos_group": ["GK", "DEF", "MID", "MID", "FWD", "FWD"],
            "wage_eur": [8.0, 9.0, 12.0, 10.0, 15.0, 11.0],
        }
    )


# ---------------------------------------------------------------------------
# Walk-forward point-in-time causality tests
# ---------------------------------------------------------------------------


def test_future_match_poisoning_leaves_pre_cutoff_decision_unchanged():
    """Mutating or appending future matches must not affect earlier cutoffs."""
    base_matches = _sample_matches()
    cutoffs = [pd.Timestamp("2025-10-15"), pd.Timestamp("2025-12-15")]

    base_sched = build_decision_schedule(
        matches=base_matches,
        cutoffs=cutoffs,
        horizon_days=30,
    )

    poisoned = pd.concat(
        [
            base_matches,
            pd.DataFrame(
                {
                    "match_id": [9991, 9992],
                    "match_date": pd.to_datetime(["2026-06-01", "2027-01-01"]),
                }
            ),
        ],
        ignore_index=True,
    )
    poisoned_sched = build_decision_schedule(
        matches=poisoned,
        cutoffs=cutoffs,
        horizon_days=30,
    )

    for d_base, d_pois in zip(base_sched, poisoned_sched):
        assert d_base.input_match_ids == d_pois.input_match_ids
        assert d_base.max_input_timestamp == d_pois.max_input_timestamp
        assert d_base.cache_key == d_pois.cache_key
        assert canonical_hash(d_base.__dict__) == canonical_hash(d_pois.__dict__)


def test_expanding_window_monotonic_superset_and_cache_key_sensitivity():
    """Each later cutoff sees a strict superset of prior input IDs and distinct cache key."""
    matches = _sample_matches()
    cutoffs = [
        pd.Timestamp("2025-09-15"),
        pd.Timestamp("2025-10-15"),
        pd.Timestamp("2025-12-15"),
    ]
    sched = build_decision_schedule(matches=matches, cutoffs=cutoffs, horizon_days=30)

    for earlier, later in zip(sched, sched[1:]):
        assert set(earlier.input_match_ids).issubset(set(later.input_match_ids))
        assert len(later.input_match_ids) > len(earlier.input_match_ids)
        assert earlier.cache_key != later.cache_key

    # Permuting input ID order yields the exact same canonical cache key.
    k1 = decision_cache_key(cutoffs[0], (101, 102))
    k2 = decision_cache_key(cutoffs[0], (102, 101))
    assert k1 == k2


def test_pooled_training_future_and_same_day_leakage_fail_closed():
    """Both future and exact-cutoff pooled training matches trigger PointInTimeError."""
    cutoff = pd.Timestamp("2025-10-15")
    leaked_pool = pd.DataFrame(
        {
            "match_id": [1, 2, 3],
            "match_date": pd.to_datetime(["2025-09-01", "2025-10-15", "2025-11-01"]),
            "source": ["league", "same_day_leak", "future_leak"],
        }
    )
    violations = check_pool_point_in_time(leaked_pool, cutoff)
    assert len(violations) == 2
    assert {v["match_id"] for v in violations} == {2, 3}
    with pytest.raises(PointInTimeError):
        assert_pool_point_in_time(leaked_pool, cutoff)


def test_validate_decision_rejects_overlap_and_future_wage_snapshot():
    """Overlapping scored match IDs or future wage snapshots must fail closed."""
    matches = _sample_matches()
    cutoff = pd.Timestamp("2025-10-15")
    decision = build_decision_schedule(
        matches=matches,
        cutoffs=[cutoff],
        horizon_days=30,
    )[0]
    input_stamps = matches.loc[matches["match_id"].isin(decision.input_match_ids), "match_date"].tolist()

    # Disjoint scored match strictly after cutoff passes cleanly.
    validate_decision(decision, input_timestamps=input_stamps, scored_match_ids=[104], wage_snapshot_date=pd.Timestamp("2025-10-10"))

    # Overlapping scored match (101 is in input_match_ids) fails closed.
    with pytest.raises(PointInTimeError):
        validate_decision(decision, input_timestamps=input_stamps, scored_match_ids=[101, 104], wage_snapshot_date=pd.Timestamp("2025-10-10"))

    # Future wage snapshot date fails closed.
    with pytest.raises(PointInTimeError):
        validate_decision(decision, input_timestamps=input_stamps, scored_match_ids=[104], wage_snapshot_date=pd.Timestamp("2025-10-20"))


# ---------------------------------------------------------------------------
# Deterministic MILP & two-stage recourse invariant tests
# ---------------------------------------------------------------------------


def test_transfer_milp_deterministic_reproducibility():
    """Identical inputs must produce identical squads, objectives, and XI selections."""
    pool = _pool_frame()
    ratings = np.array(
        [
            [0.6, 0.7, 1.1, 0.8, 1.3, 0.9],
            [0.6, 0.8, 0.9, 1.0, 0.7, 1.2],
            [0.5, 0.7, 1.0, 0.9, 1.1, 1.0],
        ]
    )
    availability = np.array(
        [
            [1.0, 1.0, 1.0, 1.0, 0.8, 1.0],
            [1.0, 1.0, 0.4, 1.0, 0.3, 1.0],
            [1.0, 0.9, 1.0, 0.6, 1.0, 0.7],
        ]
    )
    kwargs = dict(
        players=pool,
        scenario_ratings=ratings,
        scenario_availability=availability,
        probabilities=[0.5, 0.3, 0.2],
        budget=55.0,
        formation={"GK": 1, "DEF": 1, "MID": 1, "FWD": 1},
        squad_size=5,
        quota={"GK": 1, "DEF": 1, "MID": 1, "FWD": 1},
    )
    r1 = solve_two_stage_transfer(**kwargs)
    r2 = solve_two_stage_transfer(**kwargs)

    assert r1["squad_ids"] == r2["squad_ids"]
    assert r1["scenario_xi_ids"] == r2["scenario_xi_ids"]
    assert r1["wage_bill"] == pytest.approx(r2["wage_bill"], abs=1e-12)
    assert r1["expected_objective"] == pytest.approx(r2["expected_objective"], abs=1e-12)


def test_transfer_milp_budget_monotonicity_and_constraint_invariants():
    """Relaxing the wage budget never worsens the optimal objective."""
    pool = _pool_frame()
    ratings = np.array(
        [
            [0.6, 0.7, 1.2, 0.8, 1.4, 0.9],
            [0.6, 0.8, 0.9, 1.0, 0.6, 1.3],
        ]
    )
    availability = np.array(
        [
            [1.0, 1.0, 1.0, 1.0, 1.0, 0.8],
            [1.0, 1.0, 0.5, 1.0, 0.4, 1.0],
        ]
    )
    formation = {"GK": 1, "DEF": 1, "MID": 1, "FWD": 1}
    quota = {"GK": 1, "DEF": 1, "MID": 1, "FWD": 1}

    prev_obj = -np.inf
    for budget in (50.0, 56.0, 62.0, 80.0):
        res = solve_two_stage_transfer(
            players=pool,
            scenario_ratings=ratings,
            scenario_availability=availability,
            probabilities=[0.6, 0.4],
            budget=budget,
            formation=formation,
            squad_size=5,
            quota=quota,
        )
        assert res["squad_size"] == 5
        assert res["wage_bill"] <= budget + 1e-9
        assert len(res["squad_ids"]) == len(set(res["squad_ids"])) == 5
        selected = pool[pool["player_id"].isin(res["squad_ids"])]
        for pos, req in quota.items():
            assert int((selected["pos_group"] == pos).sum()) >= req
        for xi in res["scenario_xi_ids"]:
            assert len(xi) == sum(formation.values())
            assert set(xi).issubset(set(res["squad_ids"]))
        assert res["expected_objective"] >= prev_obj - 1e-9
        prev_obj = res["expected_objective"]


def test_transfer_milp_zero_transfers_locks_existing_squad():
    """With max_transfers=0, outgoing transfers must be zero and squad preserved."""
    pool = _pool_frame()
    ratings = np.array([[0.6, 0.7, 1.2, 0.8, 1.4, 0.9]])
    starting = [1, 2, 4, 6]
    res = solve_two_stage_transfer(
        players=pool,
        scenario_ratings=ratings,
        budget=100.0,
        formation={"GK": 1, "DEF": 1, "MID": 1, "FWD": 1},
        squad_size=4,
        quota={"GK": 1, "DEF": 1, "MID": 1, "FWD": 1},
        current_squad_ids=starting,
        max_transfers=0,
    )
    assert res["n_outgoing"] == 0
    assert set(res["squad_ids"]) == set(starting)


def test_transfer_milp_zero_availability_player_and_recourse_dominance():
    """Stochastic MILP matches or beats deterministic baseline even with unavailable stars."""
    pool = _pool_frame()
    ratings = np.array(
        [
            [0.6, 0.7, 1.3, 0.9, 1.8, 1.0],
            [0.6, 0.7, 1.3, 0.9, 1.8, 1.0],
        ]
    )
    # Star FWD (id=5) is completely unavailable in scenario 1.
    availability = np.array(
        [
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0, 0.0, 1.0],
        ]
    )
    cmp = compare_transfer_vs_baseline(
        players=pool,
        scenario_ratings=ratings,
        scenario_availability=availability,
        probabilities=[0.5, 0.5],
        budget=58.0,
        formation={"GK": 1, "DEF": 1, "MID": 1, "FWD": 1},
        squad_size=5,
        quota={"GK": 1, "DEF": 1, "MID": 1, "FWD": 1},
    )
    assert cmp["vss"] >= -1e-9
    assert cmp["stochastic"]["expected_objective"] >= cmp["baseline"]["expected_objective"] - 1e-9

    # Tight budget below minimum feasible squad raises InfeasibleError cleanly.
    with pytest.raises(InfeasibleError):
        solve_two_stage_transfer(
            players=pool,
            scenario_ratings=ratings,
            budget=20.0,
            formation={"GK": 1, "DEF": 1, "MID": 1, "FWD": 1},
            squad_size=5,
            quota={"GK": 1, "DEF": 1, "MID": 1, "FWD": 1},
        )
