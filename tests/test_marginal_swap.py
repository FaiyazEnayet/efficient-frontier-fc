"""Unit tests for marginal 1-for-1 squad swap analyzer."""

from __future__ import annotations

import math

import pytest

from effc.portfolio.marginal_swap import (
    PlayerCandidate,
    build_players_from_mappings,
    evaluate_single_swaps,
    pareto_swap_frontier,
    summarize_rejection_reasons,
)


def _sample_squad() -> list[PlayerCandidate]:
    return [
        PlayerCandidate("p1", "FWD", "A", 30.0, 10.0),
        PlayerCandidate("p2", "MID", "A", 20.0, 8.0),
        PlayerCandidate("p3", "DEF", "B", 15.0, 6.0),
    ]


def _sample_pool() -> list[PlayerCandidate]:
    return [
        PlayerCandidate("p4", "FWD", "C", 35.0, 13.0),
        PlayerCandidate("p5", "FWD", "A", 32.0, 12.0),
        PlayerCandidate("p6", "FWD", "D", 45.0, 16.0),
        PlayerCandidate("p7", "MID", "B", 18.0, 9.0),
    ]


def test_ranks_feasible_swaps_and_enforces_constraints() -> None:
    result = evaluate_single_swaps(
        _sample_squad(),
        _sample_pool(),
        budget=70.0,
        max_per_club=2,
        preserve_position=True,
        min_delta_utility=0.5,
    )
    assert math.isclose(result.base_cost, 65.0)
    assert math.isclose(result.base_utility, 24.0)

    feasible_pairs = [(s.out_id, s.in_id) for s in result.feasible_swaps]
    assert feasible_pairs == [("p1", "p4"), ("p1", "p5"), ("p2", "p7")]

    counts = summarize_rejection_reasons(result)
    assert counts["exceeds_budget"] == 1
    assert counts["position_mismatch"] > 0


def test_club_cap_allows_same_club_replacement_but_blocks_overflow() -> None:
    squad = _sample_squad()
    pool = [
        PlayerCandidate("same_club", "MID", "A", 20.0, 9.0),
        PlayerCandidate("overflow", "DEF", "A", 15.0, 9.0),
    ]
    result = evaluate_single_swaps(squad, pool, budget=70.0, max_per_club=2)
    assert [(s.out_id, s.in_id) for s in result.feasible_swaps] == [("p2", "same_club")]
    rejected_overflow = [s for s in result.rejected_swaps if s.in_id == "overflow" and s.out_id == "p3"]
    assert len(rejected_overflow) == 1
    assert rejected_overflow[0].reason == "exceeds_club_cap"


def test_pareto_frontier_drops_dominated_swaps() -> None:
    result = evaluate_single_swaps(_sample_squad(), _sample_pool(), budget=70.0, max_per_club=2)
    frontier = pareto_swap_frontier(result.feasible_swaps)
    assert [(s.out_id, s.in_id) for s in frontier] == [("p2", "p7"), ("p1", "p5"), ("p1", "p4")]


def test_validation_rejects_booleans_and_duplicates() -> None:
    with pytest.raises(TypeError, match="real number"):
        PlayerCandidate("bad", "FWD", "A", True, 5.0)  # type: ignore[arg-type]

    dup = PlayerCandidate("p1", "FWD", "A", 10.0, 5.0)
    with pytest.raises(ValueError, match="duplicate player_id"):
        evaluate_single_swaps([dup, dup], [], budget=50.0)

    loaded = build_players_from_mappings(
        [{"player_id": "x1", "position": "GK", "club": "Z", "cost": 12, "utility": 4.5}]
    )
    assert loaded[0].player_id == "x1"
