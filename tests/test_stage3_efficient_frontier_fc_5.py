"""Stage 3 efficient-frontier-fc FC5: rotation-aware tactical squad.

Before this item, squad selection summed 23 per-90 rates and ignored
the finite minutes and role assignments of a season: the same player
could be credited with a full season of minutes in two roles at once,
and nothing checked that the XI minutes across a run of matches add up.

These tests pin the fix in src/effc/portfolio/portfolio.py:

- plan_rotation assigns players to one role per scenario, with a
  per-scenario reserve per position group, availability limits in
  minutes, and a reserve-depth term in the objective;
- total XI minutes are conserved exactly (roles x 90 minutes x
  scenarios), no player holds two roles in one scenario, and no
  reserve starts in the scenario it covers;
- on a tiny problem the MILP optimum matches exhaustive enumeration;
- on the full demo pool (268 real players) the solver reports its
  bound and gap.
"""

import itertools
import os

import numpy as np
import pandas as pd
import pytest

from effc.portfolio.portfolio import (
    InfeasibleError,
    plan_rotation,
    validate_rotation_plan,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TINY_FORMATION = {"GK": 1, "DEF": 2, "MID": 1, "FWD": 1}


def _tiny_ratings():
    """Nine players, five roles, values chosen so the best XI is not
    the trivial top-five: the star defender is availability-limited
    and the second goalkeeper is nearly as good as the first."""
    rows = [
        (1, "GK A", "GK", 0.30),
        (2, "GK B", "GK", 0.28),
        (3, "DEF A", "DEF", 0.40),
        (4, "DEF B", "DEF", 0.35),
        (5, "DEF C", "DEF", 0.20),
        (6, "MID A", "MID", 0.38),
        (7, "MID B", "MID", 0.22),
        (8, "FWD A", "FWD", 0.45),
        (9, "FWD B", "FWD", 0.25),
    ]
    return pd.DataFrame(
        rows, columns=["player_id", "player", "pos_group", "vaep_per90"]
    )


def _brute_force_rotation(ratings, formation, n_scenarios, availability,
                          reserve_weight, minutes_per_match=90):
    """Exhaustive oracle: enumerate every per-scenario role assignment.

    Returns the best achievable objective (starter value plus
    reserve_weight times the best non-starting backup per group per
    scenario). Scenarios are independent except for the availability
    limits, which couple them.
    """
    roles = []
    for group, count in formation.items():
        roles.extend([(f"{group}{k + 1}", group) for k in range(count)])
    pool = {
        g: ratings.loc[ratings["pos_group"] == g, "player_id"].tolist()
        for g in formation
    }
    value = dict(zip(ratings["player_id"], ratings["vaep_per90"]))
    avail = availability or {}

    def scenario_options():
        per_role = [pool[group] for _, group in roles]
        for combo in itertools.product(*per_role):
            if len(set(combo)) == len(combo):
                yield combo

    options = list(scenario_options())
    best = -np.inf
    for joint in itertools.product(options, repeat=n_scenarios):
        minutes = {}
        starter_value = 0.0
        reserve_value = 0.0
        feasible = True
        for s, combo in enumerate(joint):
            starters = set(combo)
            for pid in combo:
                minutes[pid] = minutes.get(pid, 0) + minutes_per_match
                starter_value += value[pid]
            for group in formation:
                backups = [p for p in pool[group] if p not in starters]
                reserve_value += max(value[p] for p in backups)
        for pid, mins in minutes.items():
            if pid in avail and mins > avail[pid] + 1e-9:
                feasible = False
        if not feasible:
            continue
        total = starter_value + reserve_weight * reserve_value
        best = max(best, total)
    return best


def test_stage3_efficient_frontier_fc_5_minutes_conserved():
    ratings = _tiny_ratings()
    plan = plan_rotation(
        ratings, formation=TINY_FORMATION, n_scenarios=3,
        reserve_weight=0.1,
    )
    n_roles = sum(TINY_FORMATION.values())
    assert plan["total_minutes"] == n_roles * 90 * 3
    assert len(plan["assignments"]) == n_roles * 3
    assert plan["player_minutes"].sum() == plan["total_minutes"]
    assert set(plan["player_minutes"].unique()) <= {0, 90, 180, 270}
    assert validate_rotation_plan(
        plan, ratings, formation=TINY_FORMATION, n_scenarios=3) == []


def test_stage3_efficient_frontier_fc_5_no_simultaneous_roles():
    ratings = _tiny_ratings()
    plan = plan_rotation(
        ratings, formation=TINY_FORMATION, n_scenarios=3,
        reserve_weight=0.1,
    )
    for s, block in plan["assignments"].groupby("scenario"):
        assert block["player_id"].is_unique, f"scenario {s} reuses a player"
        assert block["role"].is_unique, f"scenario {s} reuses a role"
    for _, res in plan["reserves"].iterrows():
        starters = plan["assignments"].loc[
            plan["assignments"]["scenario"] == res["scenario"],
            "player_id",
        ]
        assert res["player_id"] not in set(starters), (
            "reserve starts in the scenario it covers"
        )


def test_stage3_efficient_frontier_fc_5_matches_exhaustive_enumeration():
    ratings = _tiny_ratings()
    availability = {3: 90}  # star defender DEF A plays at most one match
    plan = plan_rotation(
        ratings, formation=TINY_FORMATION, n_scenarios=2,
        availability=availability, reserve_weight=0.25,
    )
    oracle = _brute_force_rotation(
        ratings, TINY_FORMATION, 2, availability, 0.25)
    assert plan["objective"] == pytest.approx(oracle, abs=1e-6)
    assert plan["player_minutes"].loc[3] <= 90
    assert validate_rotation_plan(
        plan, ratings, formation=TINY_FORMATION, n_scenarios=2,
        availability=availability) == []


def test_stage3_efficient_frontier_fc_5_reserve_is_best_backup():
    ratings = _tiny_ratings()
    plan = plan_rotation(
        ratings, formation=TINY_FORMATION, n_scenarios=2,
        reserve_weight=0.25,
    )
    value = dict(zip(ratings["player_id"], ratings["vaep_per90"]))
    for _, res in plan["reserves"].iterrows():
        starters = set(plan["assignments"].loc[
            plan["assignments"]["scenario"] == res["scenario"],
            "player_id",
        ])
        group = ratings.loc[
            ratings["player_id"] == res["player_id"], "pos_group"].iloc[0]
        backups = [
            p for p in ratings.loc[
                ratings["pos_group"] == group, "player_id"]
            if p not in starters
        ]
        assert value[res["player_id"]] == pytest.approx(
            max(value[p] for p in backups), abs=1e-9)


def test_stage3_efficient_frontier_fc_5_availability_respected():
    ratings = _tiny_ratings()
    availability = {1: 90, 3: 90}  # first-choice GK and DEF play once each
    plan = plan_rotation(
        ratings, formation=TINY_FORMATION, n_scenarios=3,
        availability=availability, reserve_weight=0.1,
    )
    assert plan["player_minutes"].loc[1] <= 90
    assert plan["player_minutes"].loc[3] <= 90
    gk_minutes = plan["assignments"].loc[
        plan["assignments"]["pos_group"] == "GK", "minutes"].sum()
    assert gk_minutes == 90 * 3
    assert validate_rotation_plan(
        plan, ratings, formation=TINY_FORMATION, n_scenarios=3,
        availability=availability) == []


def test_stage3_efficient_frontier_fc_5_infeasible_without_cover():
    ratings = _tiny_ratings()
    one_gk = ratings[ratings["player_id"] != 2]  # one GK, no reserve possible
    with pytest.raises(InfeasibleError):
        plan_rotation(one_gk, formation=TINY_FORMATION, n_scenarios=1)
    with pytest.raises(InfeasibleError):
        plan_rotation(
            ratings, formation=TINY_FORMATION, n_scenarios=3,
            availability={1: 0, 2: 0},  # no goalkeeper available at all
        )


def test_stage3_efficient_frontier_fc_5_full_instance_reports_bounds():
    ratings = pd.read_csv(os.path.join(REPO_ROOT, "demo", "players.csv"))
    plan = plan_rotation(
        ratings, formation="4-3-3", n_scenarios=3, reserve_weight=0.1)
    assert plan["total_minutes"] == 11 * 90 * 3
    assert validate_rotation_plan(
        plan, ratings, formation="4-3-3", n_scenarios=3) == []
    assert plan["mip_gap"] is not None
    assert plan["mip_gap"] <= 1e-6
    assert plan["mip_dual_bound"] is not None
    assert plan["mip_dual_bound"] >= plan["objective"] - 1e-6
