"""Marginal 1-for-1 squad swap and replacement frontier analyzer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence


def _require_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


@dataclass(frozen=True)
class PlayerCandidate:
    """Minimal player record for marginal swap evaluation."""

    player_id: str
    position: str
    club: str
    cost: float
    utility: float

    def __post_init__(self) -> None:
        if not self.player_id.strip():
            raise ValueError("player_id must be non-empty")
        if not self.position.strip():
            raise ValueError("position must be non-empty")
        if not self.club.strip():
            raise ValueError("club must be non-empty")
        cost = _require_finite(self.cost, "cost")
        if cost < 0.0:
            raise ValueError(f"cost must be non-negative, got {cost}")
        _require_finite(self.utility, "utility")


@dataclass(frozen=True)
class SwapEvaluation:
    """Result of evaluating replacing one squad member with one free agent."""

    out_id: str
    in_id: str
    position: str
    delta_utility: float
    delta_cost: float
    utility_per_cost: float | None
    feasible: bool
    reason: str | None


@dataclass(frozen=True)
class SwapFrontierResult:
    """Partitioned feasible and rejected swap evaluations."""

    base_cost: float
    base_utility: float
    budget: float
    feasible_swaps: tuple[SwapEvaluation, ...]
    rejected_swaps: tuple[SwapEvaluation, ...]


def _club_counts(players: Sequence[PlayerCandidate]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for player in players:
        counts[player.club] = counts.get(player.club, 0) + 1
    return counts


def evaluate_single_swaps(
    squad: Sequence[PlayerCandidate],
    pool: Sequence[PlayerCandidate],
    budget: float,
    *,
    max_per_club: int | None = None,
    preserve_position: bool = True,
    min_delta_utility: float = 0.0,
) -> SwapFrontierResult:
    """Evaluate all 1-for-1 swaps from squad members to non-squad pool players."""
    cap = _require_finite(budget, "budget")
    if cap < 0.0:
        raise ValueError(f"budget must be non-negative, got {cap}")
    if max_per_club is not None and (isinstance(max_per_club, bool) or max_per_club < 1):
        raise ValueError("max_per_club must be a positive integer or None")
    min_gain = _require_finite(min_delta_utility, "min_delta_utility")

    squad_ids = {p.player_id for p in squad}
    if len(squad_ids) != len(squad):
        raise ValueError("squad contains duplicate player_id values")

    seen_pool: set[str] = set()
    for p in pool:
        if p.player_id in seen_pool:
            raise ValueError(f"pool contains duplicate player_id: {p.player_id}")
        seen_pool.add(p.player_id)

    base_cost = sum(p.cost for p in squad)
    base_utility = sum(p.utility for p in squad)
    club_counts = _club_counts(squad)

    feasible: list[SwapEvaluation] = []
    rejected: list[SwapEvaluation] = []

    for out_player in squad:
        for in_player in pool:
            if in_player.player_id in squad_ids:
                continue

            delta_cost = in_player.cost - out_player.cost
            delta_utility = in_player.utility - out_player.utility
            new_cost = base_cost + delta_cost

            reason: str | None = None
            if preserve_position and in_player.position != out_player.position:
                reason = "position_mismatch"
            elif new_cost > cap + 1e-9:
                reason = "exceeds_budget"
            elif max_per_club is not None:
                projected = club_counts.get(in_player.club, 0) + (
                    0 if in_player.club == out_player.club else 1
                )
                if projected > max_per_club:
                    reason = "exceeds_club_cap"
            if reason is None and delta_utility < min_gain:
                reason = "below_min_utility_gain"

            if delta_cost > 0.0:
                upc: float | None = delta_utility / delta_cost
            else:
                upc = None

            ev = SwapEvaluation(
                out_id=out_player.player_id,
                in_id=in_player.player_id,
                position=out_player.position,
                delta_utility=delta_utility,
                delta_cost=delta_cost,
                utility_per_cost=upc,
                feasible=reason is None,
                reason=reason,
            )
            if ev.feasible:
                feasible.append(ev)
            else:
                rejected.append(ev)

    feasible.sort(key=lambda s: (-s.delta_utility, s.delta_cost, s.out_id, s.in_id))
    rejected.sort(key=lambda s: (s.reason or "", -s.delta_utility, s.out_id, s.in_id))

    return SwapFrontierResult(
        base_cost=base_cost,
        base_utility=base_utility,
        budget=cap,
        feasible_swaps=tuple(feasible),
        rejected_swaps=tuple(rejected),
    )


def pareto_swap_frontier(swaps: Sequence[SwapEvaluation]) -> list[SwapEvaluation]:
    """Return non-dominated feasible swaps maximizing delta_utility and minimizing delta_cost."""
    feasible = [s for s in swaps if s.feasible]
    feasible.sort(key=lambda s: (s.delta_cost, -s.delta_utility, s.out_id, s.in_id))
    frontier: list[SwapEvaluation] = []
    best_utility = -math.inf
    for swap in feasible:
        if swap.delta_utility > best_utility + 1e-12:
            frontier.append(swap)
            best_utility = swap.delta_utility
    return frontier


def summarize_rejection_reasons(result: SwapFrontierResult) -> dict[str, int]:
    """Count rejected swaps grouped by constraint reason."""
    counts: dict[str, int] = {}
    for swap in result.rejected_swaps:
        key = swap.reason or "unknown"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def build_players_from_mappings(records: Sequence[Mapping[str, object]]) -> list[PlayerCandidate]:
    """Convert raw dict records into validated PlayerCandidate instances."""
    out: list[PlayerCandidate] = []
    for rec in records:
        out.append(
            PlayerCandidate(
                player_id=str(rec["player_id"]),
                position=str(rec["position"]),
                club=str(rec["club"]),
                cost=float(rec["cost"]),  # type: ignore[arg-type]
                utility=float(rec["utility"]),  # type: ignore[arg-type]
            )
        )
    return out
