"""Stage 3 efficient-frontier-fc U11 part 1: joint squad and XI selection.

Part 1 only: source contract, baseline capture, fixture and independent
oracle. No performance promotion and no real-data improvement claim.
The fixture gap between joint and two-stage selection is a property of
the hand-built fixture below, where the highest-rated forward has low
past starter exposure; it shows the machinery can express the
deployment tradeoff, nothing more. Estimating exposure from past
panels and comparing the methods on real pools is part 2, and the
parent U11 item stays open until then.

The oracle enumerates every roster and every XI subset of it and
scores each feasible pair directly from the contract formula. It
shares no code with the MILP.
"""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from effc.portfolio.joint_selection import (
    compare_joint_vs_two_stage,
    describe_joint_objective,
    evaluate_deployment,
    select_joint_squad,
    two_stage_baseline,
    validate_joint_selection,
)
from effc.portfolio.portfolio import InfeasibleError, select_squad, select_xi

FORMATION = {"GK": 1, "DEF": 2, "MID": 2, "FWD": 1}
QUOTA = {"GK": 1, "DEF": 2, "MID": 2, "FWD": 1}
BENCH = {"GK": 1, "DEF": 1, "MID": 1, "FWD": 0}
SQUAD_SIZE = 10
BUDGET = 1_000_000.0


def _fixture():
    """14 players; player 12 is the trap for two-stage selection.

    Player 12 has the highest rating in the pool (0.50) but low past
    starter exposure (0.4 of a match) and low bench exposure (0.1).
    Players 13 and 14 are slightly lower-rated forwards who project a
    full match as starters. Two-stage selection maximizes the roster
    sum, so it rosters 12 and 13 and starts 12. Joint selection
    rosters 13 and 14 and starts 13: a lower roster sum, a higher
    deployment objective. All wages are equal and the budget does not
    bind, so exposure is the only force separating the methods.
    """
    rows = [
        (1, "GK", 0.10), (2, "GK", 0.09), (3, "GK", 0.01),
        (4, "DEF", 0.30), (5, "DEF", 0.29), (6, "DEF", 0.28),
        (7, "DEF", 0.05),
        (8, "MID", 0.30), (9, "MID", 0.29), (10, "MID", 0.28),
        (11, "MID", 0.05),
        (12, "FWD", 0.50), (13, "FWD", 0.45), (14, "FWD", 0.44),
    ]
    ratings = pd.DataFrame(
        rows, columns=["player_id", "pos_group", "vaep_per90"])
    ratings["wage_eur"] = 10_000.0
    starter_exposure = {pid: 1.0 for pid in ratings["player_id"]}
    bench_exposure = {pid: 0.25 for pid in ratings["player_id"]}
    starter_exposure[12] = 0.4
    bench_exposure[12] = 0.1
    return ratings, starter_exposure, bench_exposure


def _kwargs(starter_exposure, bench_exposure, **overrides):
    kwargs = {
        "formation": FORMATION,
        "squad_size": SQUAD_SIZE,
        "quota": QUOTA,
        "bench_minimum": BENCH,
        "starter_exposure": starter_exposure,
        "bench_exposure": bench_exposure,
    }
    kwargs.update(overrides)
    return kwargs


def _oracle(ratings, budget, formation, squad_size, quota, bench_minimum,
            starter_exposure, bench_exposure):
    """Exhaustive optimum of the contract, computed from first principles."""
    def exposure(values, pid):
        return values[pid] if isinstance(values, dict) else values

    rating_of = dict(zip(ratings["player_id"], ratings["vaep_per90"]))
    group_of = dict(zip(ratings["player_id"], ratings["pos_group"]))
    wage_of = dict(zip(ratings["player_id"], ratings["wage_eur"]))
    best = None
    for roster in itertools.combinations(ratings["player_id"], squad_size):
        if sum(wage_of[pid] for pid in roster) > budget:
            continue
        roster_counts = {}
        for pid in roster:
            roster_counts[group_of[pid]] = (
                roster_counts.get(group_of[pid], 0) + 1)
        if any(roster_counts.get(g, 0) < q for g, q in quota.items()):
            continue
        for xi in itertools.combinations(roster, sum(formation.values())):
            xi_counts = {}
            for pid in xi:
                xi_counts[group_of[pid]] = xi_counts.get(group_of[pid], 0) + 1
            if any(xi_counts.get(g, 0) != q for g, q in formation.items()):
                continue
            if any(roster_counts.get(g, 0) - xi_counts.get(g, 0) < q
                   for g, q in bench_minimum.items()):
                continue
            xi_set = set(xi)
            objective = sum(
                rating_of[pid]
                * exposure(
                    starter_exposure if pid in xi_set else bench_exposure,
                    pid)
                for pid in roster
            )
            if best is None or objective > best[0]:
                best = (objective, set(roster), set(xi))
    return best


def test_stage3_efficient_frontier_fc_11_part_1_joint_matches_oracle():
    ratings, starter_exp, bench_exp = _fixture()
    joint = select_joint_squad(
        ratings, BUDGET, **_kwargs(starter_exp, bench_exp))
    oracle_objective, oracle_roster, oracle_xi = _oracle(
        ratings, BUDGET, FORMATION, SQUAD_SIZE, QUOTA, BENCH,
        starter_exp, bench_exp)
    assert joint["objective"] == pytest.approx(oracle_objective, abs=1e-9)
    assert joint["objective"] == pytest.approx(2.0025, abs=1e-9)
    assert set(joint["squad"]["player_id"]) == oracle_roster
    assert set(joint["xi"]["player_id"]) == oracle_xi
    # The known answer: 13 starts, 14 covers, 12 is not rostered.
    assert 13 in set(joint["xi"]["player_id"])
    assert 14 in set(joint["bench"]["player_id"])
    assert 12 not in set(joint["squad"]["player_id"])
    assert joint["mip_gap"] == pytest.approx(0.0, abs=1e-9)
    assert joint["mip_dual_bound"] >= joint["objective"] - 1e-9


def test_stage3_efficient_frontier_fc_11_part_1_two_stage_baseline_fixture():
    ratings, starter_exp, bench_exp = _fixture()
    compared = compare_joint_vs_two_stage(
        ratings, BUDGET, **_kwargs(starter_exp, bench_exp))
    baseline = compared["two_stage"]
    joint = compared["joint"]
    # Baseline capture on the fixture, computed by hand: roster sum
    # 2.88 with 12 starting at 0.4 exposure scores 1.755 deployed.
    assert set(baseline["squad"]["player_id"]) == {
        1, 2, 4, 5, 6, 8, 9, 10, 12, 13}
    assert 12 in set(baseline["xi"]["player_id"])
    assert baseline["roster_rating_sum"] == pytest.approx(2.88, abs=1e-9)
    assert baseline["objective"] == pytest.approx(1.755, abs=1e-9)
    # Fixture property only: joint trades roster sum for deployment.
    assert joint["roster_rating_sum"] < baseline["roster_rating_sum"]
    assert compared["objective_difference"] == pytest.approx(
        0.2475, abs=1e-9)
    assert compared["joint_only"] == [14]
    assert compared["two_stage_only"] == [12]
    assert compared["roster_overlap"] == 9


def test_stage3_efficient_frontier_fc_11_part_1_every_selection_feasible():
    ratings, starter_exp, bench_exp = _fixture()
    kwargs = _kwargs(starter_exp, bench_exp)
    for result in (select_joint_squad(ratings, BUDGET, **kwargs),
                   two_stage_baseline(ratings, BUDGET, **kwargs)):
        assert validate_joint_selection(
            result, ratings, BUDGET, formation=FORMATION,
            squad_size=SQUAD_SIZE, quota=QUOTA, bench_minimum=BENCH) == []
        assert set(result["xi"]["player_id"]) <= set(
            result["squad"]["player_id"])
        assert result["xi"]["pos_group"].value_counts().to_dict() == FORMATION
        bench_counts = result["bench"]["pos_group"].value_counts().to_dict()
        for group, minimum in BENCH.items():
            assert bench_counts.get(group, 0) >= minimum
        assert len(result["squad"]) == SQUAD_SIZE
        assert result["wage_bill"] <= BUDGET
        # The reported objective is the shared yardstick, recomputed.
        rescored = evaluate_deployment(
            ratings, result["squad"]["player_id"], result["xi"]["player_id"],
            starter_exposure=starter_exp, bench_exposure=bench_exp)
        assert result["objective"] == pytest.approx(
            rescored["objective"], abs=1e-12)
        assert result["starter_value"] + result["bench_value"] == (
            pytest.approx(result["objective"], abs=1e-12))


def test_stage3_efficient_frontier_fc_11_part_1_scalar_exposure_oracle():
    ratings, _, _ = _fixture()
    kwargs = _kwargs(1.0, 0.25)
    joint = select_joint_squad(ratings, BUDGET, **kwargs)
    oracle_objective, _, _ = _oracle(
        ratings, BUDGET, FORMATION, SQUAD_SIZE, QUOTA, BENCH, 1.0, 0.25)
    assert joint["objective"] == pytest.approx(oracle_objective, abs=1e-9)
    baseline = two_stage_baseline(ratings, BUDGET, **kwargs)
    # The baseline is feasible in the joint problem, so the joint
    # optimum never scores below it on identical inputs.
    assert joint["objective"] >= baseline["objective"] - 1e-9


def test_stage3_efficient_frontier_fc_11_part_1_budget_binds_and_holds():
    ratings, starter_exp, bench_exp = _fixture()
    ratings.loc[ratings["player_id"] == 13, "wage_eur"] = 50_000.0
    kwargs = _kwargs(starter_exp, bench_exp)
    joint = select_joint_squad(ratings, 130_000.0, **kwargs)
    assert joint["wage_bill"] <= 130_000.0
    oracle_objective, _, _ = _oracle(
        ratings, 130_000.0, FORMATION, SQUAD_SIZE, QUOTA, BENCH,
        starter_exp, bench_exp)
    assert joint["objective"] == pytest.approx(oracle_objective, abs=1e-9)
    # Ten players at 10,000 minimum wage cannot fit 95,000.
    with pytest.raises(InfeasibleError):
        select_joint_squad(ratings, 95_000.0, **kwargs)


def test_stage3_efficient_frontier_fc_11_part_1_infeasible_inputs_raise():
    ratings, starter_exp, bench_exp = _fixture()
    # Formation plus bench coverage needs 9 places; 8 cannot hold it.
    with pytest.raises(InfeasibleError):
        select_joint_squad(
            ratings, BUDGET, **_kwargs(starter_exp, bench_exp,
                                       squad_size=8))
    # Roster minimums alone exceed the squad.
    with pytest.raises(InfeasibleError):
        select_joint_squad(
            ratings, BUDGET,
            **_kwargs(starter_exp, bench_exp,
                      quota={"GK": 3, "DEF": 4, "MID": 4, "FWD": 1}))
    # The pool has three goalkeepers; four are demanded.
    with pytest.raises(InfeasibleError):
        select_joint_squad(
            ratings, BUDGET,
            **_kwargs(starter_exp, bench_exp, squad_size=12,
                      bench_minimum={"GK": 3, "DEF": 1, "MID": 1,
                                     "FWD": 0}))
    # Squad larger than the pool.
    with pytest.raises(InfeasibleError):
        select_joint_squad(
            ratings, BUDGET, **_kwargs(starter_exp, bench_exp,
                                       squad_size=15))


def test_stage3_efficient_frontier_fc_11_part_1_invalid_inputs_raise():
    ratings, starter_exp, bench_exp = _fixture()
    kwargs = _kwargs(starter_exp, bench_exp)

    unknown_group = ratings.copy()
    unknown_group.loc[0, "pos_group"] = "WING"
    with pytest.raises(ValueError, match="WING"):
        select_joint_squad(unknown_group, BUDGET, **kwargs)
    with pytest.raises(ValueError, match="quota"):
        select_joint_squad(
            ratings, BUDGET,
            **_kwargs(starter_exp, bench_exp, quota={"WING": 1}))
    with pytest.raises(ValueError, match="formation"):
        select_joint_squad(
            ratings, BUDGET, **_kwargs(starter_exp, bench_exp,
                                       formation="5-5-0"))
    with pytest.raises(ValueError, match="whole number"):
        select_joint_squad(
            ratings, BUDGET,
            **_kwargs(starter_exp, bench_exp,
                      formation={"GK": 1.5, "DEF": 2, "MID": 2, "FWD": 1}))

    negative_wage = ratings.copy()
    negative_wage.loc[0, "wage_eur"] = -1.0
    with pytest.raises(ValueError, match="negative wage"):
        select_joint_squad(negative_wage, BUDGET, **kwargs)
    nan_rating = ratings.copy()
    nan_rating.loc[0, "vaep_per90"] = np.nan
    with pytest.raises(ValueError, match="vaep_per90"):
        select_joint_squad(nan_rating, BUDGET, **kwargs)
    inf_wage = ratings.copy()
    inf_wage.loc[0, "wage_eur"] = np.inf
    with pytest.raises(ValueError, match="wage_eur"):
        select_joint_squad(inf_wage, BUDGET, **kwargs)
    with pytest.raises(ValueError, match="budget"):
        select_joint_squad(ratings, np.inf, **kwargs)
    duplicated = pd.concat([ratings, ratings.head(1)], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        select_joint_squad(duplicated, BUDGET, **kwargs)
    with pytest.raises(ValueError, match="wage_eur"):
        select_joint_squad(ratings.drop(columns=["wage_eur"]), BUDGET,
                           **kwargs)


def test_stage3_efficient_frontier_fc_11_part_1_exposure_validation():
    ratings, starter_exp, bench_exp = _fixture()
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        select_joint_squad(ratings, BUDGET, **_kwargs(1.2, 0.25))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        select_joint_squad(ratings, BUDGET, **_kwargs(1.0, -0.1))
    with pytest.raises(ValueError, match="bench exposure exceeds"):
        select_joint_squad(ratings, BUDGET, **_kwargs(0.5, 0.75))
    per_player_bench = dict(bench_exp)
    per_player_bench[12] = 0.9
    with pytest.raises(ValueError, match="bench exposure exceeds"):
        select_joint_squad(
            ratings, BUDGET, **_kwargs(starter_exp, per_player_bench))
    missing = dict(starter_exp)
    del missing[7]
    with pytest.raises(ValueError, match="missing player_id 7"):
        select_joint_squad(ratings, BUDGET, **_kwargs(missing, bench_exp))
    nan_series = pd.Series(starter_exp, dtype=float)
    nan_series.loc[3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        select_joint_squad(
            ratings, BUDGET, **_kwargs(nan_series, bench_exp))


def test_stage3_efficient_frontier_fc_11_part_1_series_exposure_matches_dict():
    ratings, starter_exp, bench_exp = _fixture()
    by_dict = select_joint_squad(
        ratings, BUDGET, **_kwargs(starter_exp, bench_exp))
    by_series = select_joint_squad(
        ratings, BUDGET,
        **_kwargs(pd.Series(starter_exp), pd.Series(bench_exp)))
    assert by_series["objective"] == pytest.approx(
        by_dict["objective"], abs=1e-12)
    assert set(by_series["squad"]["player_id"]) == set(
        by_dict["squad"]["player_id"])


def test_stage3_efficient_frontier_fc_11_part_1_evaluate_deployment_contract():
    ratings, starter_exp, bench_exp = _fixture()
    scored = evaluate_deployment(
        ratings, [12, 13], [13], starter_exposure=starter_exp,
        bench_exposure=bench_exp)
    assert scored["starter_value"] == pytest.approx(0.45, abs=1e-12)
    assert scored["bench_value"] == pytest.approx(0.05, abs=1e-12)
    assert scored["objective"] == pytest.approx(0.50, abs=1e-12)
    with pytest.raises(ValueError, match="not in the squad"):
        evaluate_deployment(ratings, [13], [12],
                            starter_exposure=starter_exp,
                            bench_exposure=bench_exp)
    with pytest.raises(ValueError, match="duplicates"):
        evaluate_deployment(ratings, [13, 13], [13],
                            starter_exposure=starter_exp,
                            bench_exposure=bench_exp)
    with pytest.raises(ValueError, match="unknown player_id"):
        evaluate_deployment(ratings, [99], [],
                            starter_exposure=starter_exp,
                            bench_exposure=bench_exp)


def test_stage3_efficient_frontier_fc_11_part_1_validator_catches_tampering():
    ratings, starter_exp, bench_exp = _fixture()
    joint = select_joint_squad(
        ratings, BUDGET, **_kwargs(starter_exp, bench_exp))
    tampered = dict(joint)
    # Start a player who is not rostered and drop the bench goalkeeper.
    xi = joint["xi"].copy()
    xi.loc[xi["pos_group"] == "GK", "player_id"] = 3
    tampered["xi"] = xi
    violations = validate_joint_selection(
        tampered, ratings, BUDGET, formation=FORMATION,
        squad_size=SQUAD_SIZE, quota=QUOTA, bench_minimum=BENCH)
    assert any("not in the squad" in v for v in violations)
    short = dict(joint)
    short["squad"] = joint["squad"].iloc[:-1]
    violations = validate_joint_selection(
        short, ratings, BUDGET, formation=FORMATION,
        squad_size=SQUAD_SIZE, quota=QUOTA, bench_minimum=BENCH)
    assert any("squad has 9 players" in v for v in violations)


def test_stage3_efficient_frontier_fc_11_part_1_existing_baseline_unchanged():
    ratings, _, _ = _fixture()
    # The shipped two-stage functions on the fixture, captured as-is:
    # strengthened roster minimums, then the formation by rating.
    squad = select_squad(
        ratings, BUDGET, squad_size=SQUAD_SIZE,
        quota={"GK": 2, "DEF": 3, "MID": 3, "FWD": 1})
    assert set(squad["player_id"]) == {1, 2, 4, 5, 6, 8, 9, 10, 12, 13}
    xi = select_xi(ratings, "4-3-3")
    assert set(xi["player_id"]) == {1, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14}


def test_stage3_efficient_frontier_fc_11_part_1_negative_ratings_allowed():
    ratings, starter_exp, bench_exp = _fixture()
    ratings.loc[ratings["player_id"] == 2, "vaep_per90"] = -0.05
    joint = select_joint_squad(
        ratings, BUDGET, **_kwargs(starter_exp, bench_exp))
    oracle_objective, _, _ = _oracle(
        ratings, BUDGET, FORMATION, SQUAD_SIZE, QUOTA, BENCH,
        starter_exp, bench_exp)
    assert joint["objective"] == pytest.approx(oracle_objective, abs=1e-9)


def test_stage3_efficient_frontier_fc_11_part_1_zero_count_group_benches():
    ratings, starter_exp, bench_exp = _fixture()
    formation = {"GK": 1, "DEF": 2, "MID": 2, "FWD": 0}
    joint = select_joint_squad(
        ratings, BUDGET, formation=formation, squad_size=9, quota=QUOTA,
        bench_minimum={"GK": 1, "DEF": 1, "MID": 1, "FWD": 1},
        starter_exposure=starter_exp, bench_exposure=bench_exp)
    assert "FWD" not in set(joint["xi"]["pos_group"])
    assert (joint["bench"]["pos_group"] == "FWD").sum() >= 1
    assert validate_joint_selection(
        joint, ratings, BUDGET, formation=formation, squad_size=9,
        quota=QUOTA,
        bench_minimum={"GK": 1, "DEF": 1, "MID": 1, "FWD": 1}) == []


def test_stage3_efficient_frontier_fc_11_part_1_deterministic_repeat():
    ratings, starter_exp, bench_exp = _fixture()
    kwargs = _kwargs(starter_exp, bench_exp)
    first = select_joint_squad(ratings, BUDGET, **kwargs)
    second = select_joint_squad(ratings, BUDGET, **kwargs)
    assert list(first["squad"]["player_id"]) == list(
        second["squad"]["player_id"])
    assert list(first["xi"]["player_id"]) == list(second["xi"]["player_id"])
    assert first["objective"] == second["objective"]


def test_stage3_efficient_frontier_fc_11_part_1_objective_description():
    described = describe_joint_objective()
    assert described["starter_exposure"] == 1.0
    assert described["bench_exposure"] == 0.25
    assert described["chemistry_term"] == "none"
    assert "past data" in described["coefficients"]
    assert describe_joint_objective(
        starter_exposure={1: 0.5})["starter_exposure"] == "per_player"
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        describe_joint_objective(bench_exposure=1.5)


def test_stage3_efficient_frontier_fc_11_part_1_demo_baseline_capture():
    """Two-stage baseline captured on the committed demo pool.

    Baseline capture only, at the 500,000 headline budget with scalar
    exposures: no joint-versus-two-stage claim is made on real data in
    part 1. The joint selection is only checked feasible and, by
    optimality on identical inputs, not below the baseline objective.
    """
    demo = pd.read_csv(
        Path(__file__).resolve().parents[1] / "demo" / "players.csv")
    baseline = two_stage_baseline(demo, 500_000.0)
    assert len(baseline["squad"]) == 23
    assert len(baseline["xi"]) == 11
    assert baseline["xi"]["pos_group"].value_counts().to_dict() == {
        "GK": 1, "DEF": 4, "MID": 3, "FWD": 3}
    assert baseline["wage_bill"] <= 500_000.0
    # Captured baseline numbers on the committed demo pool.
    assert baseline["objective"] == pytest.approx(6.304940, abs=1e-6)
    assert baseline["roster_rating_sum"] == pytest.approx(9.660362, abs=1e-6)
    assert validate_joint_selection(baseline, demo, 500_000.0) == []
    joint = select_joint_squad(demo, 500_000.0)
    assert validate_joint_selection(joint, demo, 500_000.0) == []
    assert joint["objective"] >= baseline["objective"] - 1e-9
