"""Budget sensitivity planner: what a bigger or smaller wage budget buys.

``budget_sensitivity`` re-solves the squad problem at every budget on a
grid and reports how the optimum moves: the expected points (the summed
``value_col``), the gamma and kappa adjusted objective the optimizer
actually maximizes, the wage bill and slack, which constraints bind,
and, between consecutive grid points, the objective gained per extra
budget unit plus the players who enter and leave. It is a what-if
planner, not a selector: it never changes a chosen squad, it only
shows what each budget would choose.

Every grid point is solved through ``explain_squad``, so the selection,
the objective, and the binding-constraint names are exactly the ones
the squad explanation reports for that budget, under the same optional
formation, per-club cap, and gamma/kappa adjustment. A budget too
small for any feasible squad is recorded as infeasible instead of
raising, because finding where feasibility starts is part of the plan;
genuinely invalid inputs (an empty grid, a negative or non-finite
budget, a formation passed with a quota) still raise before any
planning happens.

The report is deterministic and read-only. Budgets are sorted and
deduplicated, so the order they are passed in cannot change the
result, ties for the best marginal segment go to the lowest budget,
and the input frame is never mutated. Each grid point costs one full
explanation solve (the optimum plus its resolve-based marginals), so
grids are meant to stay modest: a handful of what-if budgets, not a
fine sweep.
"""

from __future__ import annotations

import math

import pandas as pd

from effc.portfolio.explain import explain_squad
from effc.portfolio.portfolio import InfeasibleError

_TOL = 1e-9


def _budget_value(value, label):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{label} must be a number, got {value!r}"
        ) from None
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite, got {value!r}")
    if number < 0:
        raise ValueError(f"{label} must be nonnegative, got {value!r}")
    return number


def _sorted_ids(ids):
    try:
        return sorted(ids)
    except TypeError:
        return sorted(ids, key=str)


def _clean_grid(budgets):
    if budgets is None or isinstance(budgets, (str, bytes)):
        raise ValueError("budgets must be an iterable of numbers")
    try:
        values = [_budget_value(b, "budget") for b in budgets]
    except TypeError:
        raise ValueError(
            "budgets must be an iterable of numbers"
        ) from None
    if not values:
        raise ValueError("budgets must contain at least one budget")
    return sorted(set(values))


def make_budget_grid(base_budget, fractions=(-0.2, -0.1, 0.0, 0.1, 0.2)):
    """A sorted what-if grid around ``base_budget``.

    Each fraction shifts the base multiplicatively, so the default
    grid asks what 20 and 10 percent less or more budget would buy.
    Fractions must be finite and greater than -1 (a budget cannot go
    below zero); duplicate results are removed.
    """
    base = _budget_value(base_budget, "base_budget")
    if fractions is None or isinstance(fractions, (str, bytes)):
        raise ValueError("fractions must be an iterable of numbers")
    try:
        shifts = list(fractions)
    except TypeError:
        raise ValueError(
            "fractions must be an iterable of numbers"
        ) from None
    if not shifts:
        raise ValueError("fractions must contain at least one fraction")
    grid = []
    for fraction in shifts:
        if isinstance(fraction, bool):
            raise ValueError(
                f"fraction must be a number, got {fraction!r}"
            )
        try:
            shift = float(fraction)
        except (TypeError, ValueError):
            raise ValueError(
                f"fraction must be a number, got {fraction!r}"
            ) from None
        if not math.isfinite(shift) or shift <= -1.0:
            raise ValueError(
                f"fraction must be finite and above -1, got {fraction!r}"
            )
        grid.append(base * (1.0 + shift))
    return sorted(set(grid))


def budget_sensitivity(
    ratings: pd.DataFrame,
    budgets,
    squad_size: int | None = None,
    quota: dict[str, int] | None = None,
    formation: str | dict[str, int] | None = None,
    max_per_club: int | None = None,
    club_col: str = "team",
    gamma: float = 0.0,
    idio_var: pd.Series | None = None,
    value_col: str = "vaep_per90",
    kappa: float = 0.0,
    uncertainty: pd.Series | None = None,
    reference_budget: float | None = None,
    include_marginals: bool = False,
) -> dict:
    """Plan across a budget grid: optimum and binding constraints per budget.

    ``budgets`` is any iterable of nonnegative budgets; it is sorted
    and deduplicated. The remaining selection arguments mirror
    ``explain_squad`` exactly. ``reference_budget`` picks the grid
    point every other point is compared against (it must be on the
    grid and feasible); by default the smallest feasible budget is the
    reference. ``include_marginals`` attaches each point's
    resolve-based player marginals and best rejected swap from the
    explanation; they are computed either way and only reported on
    request, to keep the default report compact.

    Returns a dict with one row per budget (feasible rows carry the
    selected ids, expected points, adjusted objective, wage bill,
    slack, every constraint with its binding flag, and deltas against
    the reference; infeasible rows carry the reason), the segments
    between consecutive feasible points (objective and expected-points
    gain, gain per budget unit, players entering and leaving, binding
    constraints gained and lost), highlights (first feasible budget,
    the plateau budget past which extra money buys no more objective
    on this grid, the best marginal segment, and how often each
    constraint binds), and a plain-text summary. The input frame is
    not mutated and no selection is changed: this only reports what
    each budget would select.
    """
    grid = _clean_grid(budgets)
    if reference_budget is not None:
        reference_budget = _budget_value(
            reference_budget, "reference_budget"
        )
        if reference_budget not in grid:
            raise ValueError(
                "reference_budget must be one of the grid budgets, "
                f"got {reference_budget} for grid {grid}"
            )

    rows = []
    for budget in grid:
        try:
            report = explain_squad(
                ratings,
                budget=budget,
                squad_size=squad_size,
                quota=quota,
                formation=formation,
                max_per_club=max_per_club,
                club_col=club_col,
                gamma=gamma,
                idio_var=idio_var,
                value_col=value_col,
                kappa=kappa,
                uncertainty=uncertainty,
            )
        except InfeasibleError as exc:
            rows.append(
                {
                    "budget": budget,
                    "feasible": False,
                    "reason": exc.reason,
                    "selected_player_ids": [],
                    "expected_points": None,
                    "objective_value": None,
                    "wage_bill": None,
                    "budget_slack": None,
                    "binding_constraints": [],
                    "constraints": [],
                }
            )
            continue
        row = {
            "budget": budget,
            "feasible": True,
            "reason": None,
            "selected_player_ids": report["selected_player_ids"],
            "expected_points": report["raw_value_total"],
            "objective_value": report["objective_value"],
            "wage_bill": report["wage_bill"],
            "budget_slack": report["budget_slack"],
            "binding_constraints": report["binding_constraints"],
            "constraints": report["constraints"],
        }
        if include_marginals:
            row["player_marginals"] = report["player_marginals"]
            row["best_rejected_swap"] = report["best_rejected_swap"]
        rows.append(row)

    feasible = [r for r in rows if r["feasible"]]
    if reference_budget is None:
        reference = feasible[0] if feasible else None
    else:
        reference = next(r for r in rows if r["budget"] == reference_budget)
        if not reference["feasible"]:
            raise ValueError(
                "reference_budget must be feasible on this grid, "
                f"got infeasible budget {reference_budget}"
            )
    for row in rows:
        if row["feasible"] and reference is not None:
            row["budget_delta_vs_reference"] = (
                row["budget"] - reference["budget"]
            )
            row["objective_delta_vs_reference"] = (
                row["objective_value"] - reference["objective_value"]
            )
            row["expected_points_delta_vs_reference"] = (
                row["expected_points"] - reference["expected_points"]
            )
        else:
            row["budget_delta_vs_reference"] = None
            row["objective_delta_vs_reference"] = None
            row["expected_points_delta_vs_reference"] = None

    segments = []
    for lower, upper in zip(rows, rows[1:]):
        if not (lower["feasible"] and upper["feasible"]):
            continue
        budget_increase = upper["budget"] - lower["budget"]
        objective_gain = (
            upper["objective_value"] - lower["objective_value"]
        )
        if -_TOL < objective_gain < 0.0:
            objective_gain = 0.0
        lower_ids = set(lower["selected_player_ids"])
        upper_ids = set(upper["selected_player_ids"])
        segments.append(
            {
                "from_budget": lower["budget"],
                "to_budget": upper["budget"],
                "budget_increase": budget_increase,
                "objective_gain": objective_gain,
                "expected_points_gain": (
                    upper["expected_points"] - lower["expected_points"]
                ),
                "objective_gain_per_budget_unit": (
                    objective_gain / budget_increase
                    if budget_increase > 0
                    else None
                ),
                "entered_player_ids": _sorted_ids(
                    upper_ids - lower_ids
                ),
                "exited_player_ids": _sorted_ids(
                    lower_ids - upper_ids
                ),
                "binding_added": [
                    name
                    for name in upper["binding_constraints"]
                    if name not in lower["binding_constraints"]
                ],
                "binding_removed": [
                    name
                    for name in lower["binding_constraints"]
                    if name not in upper["binding_constraints"]
                ],
            }
        )

    plateau_budget = None
    if feasible:
        best_objective = max(r["objective_value"] for r in feasible)
        plateau_budget = next(
            r["budget"]
            for r in feasible
            if r["objective_value"] >= best_objective - _TOL
        )
    best_segment = None
    for segment in segments:
        rate = segment["objective_gain_per_budget_unit"]
        if rate is None:
            continue
        if (
            best_segment is None
            or rate > best_segment["objective_gain_per_budget_unit"]
        ):
            best_segment = segment
    binding_counts = {}
    for row in feasible:
        for name in row["binding_constraints"]:
            binding_counts[name] = binding_counts.get(name, 0) + 1

    highlights = {
        "first_feasible_budget": (
            feasible[0]["budget"] if feasible else None
        ),
        "plateau_budget": plateau_budget,
        "best_marginal_segment": best_segment,
        "binding_constraint_counts": dict(
            sorted(binding_counts.items())
        ),
    }

    lines = []
    if not feasible:
        lines.append(
            "No budget on the grid admits a feasible squad "
            f"(grid {grid[0]:,.0f} to {grid[-1]:,.0f})."
        )
    else:
        lines.append(
            f"Feasible from a budget of "
            f"{highlights['first_feasible_budget']:,.0f}; expected "
            f"points rise from {feasible[0]['expected_points']:.4f} "
            f"to {feasible[-1]['expected_points']:.4f} across the grid."
        )
        if plateau_budget is not None and plateau_budget < grid[-1]:
            lines.append(
                f"Plateau at a budget of {plateau_budget:,.0f}: extra "
                "budget past it buys no more objective on this grid."
            )
        if best_segment is not None:
            lines.append(
                "Best marginal return: "
                f"{best_segment['from_budget']:,.0f} to "
                f"{best_segment['to_budget']:,.0f} gains "
                f"{best_segment['objective_gain']:.4f} of objective "
                f"({best_segment['objective_gain_per_budget_unit']:.6f} "
                "per budget unit)."
            )
        for row in rows:
            if not row["feasible"]:
                lines.append(
                    f"  budget {row['budget']:,.0f}: infeasible "
                    f"({row['reason']})."
                )
            else:
                binding = (
                    ", ".join(row["binding_constraints"])
                    if row["binding_constraints"]
                    else "none"
                )
                lines.append(
                    f"  budget {row['budget']:,.0f}: expected points "
                    f"{row['expected_points']:.4f}, wage bill "
                    f"{row['wage_bill']:,.0f} (slack "
                    f"{row['budget_slack']:,.0f}), binding: {binding}."
                )

    return {
        "budgets": grid,
        "reference_budget": (
            reference["budget"] if reference is not None else None
        ),
        "rows": rows,
        "segments": segments,
        "highlights": highlights,
        "method": {
            "solver": "explain_squad per grid point",
            "note": (
                "Read-only what-if planning. Each budget is solved "
                "with the identical objective and constraints the "
                "squad explanation uses, so binding constraints are "
                "reported, never assumed. Infeasible budgets are "
                "recorded, not raised."
            ),
        },
        "summary": "\n".join(lines),
    }


def budget_sensitivity_table(report: dict) -> pd.DataFrame:
    """The planner report as a flat table, one row per budget.

    Binding constraints and selected ids are joined with semicolons so
    the table round-trips through CSV; infeasible budgets keep their
    row with empty result columns and the infeasibility reason.
    """
    records = []
    for row in report["rows"]:
        records.append(
            {
                "budget": row["budget"],
                "feasible": row["feasible"],
                "reason": row["reason"],
                "expected_points": row["expected_points"],
                "objective_value": row["objective_value"],
                "wage_bill": row["wage_bill"],
                "budget_slack": row["budget_slack"],
                "objective_delta_vs_reference": row[
                    "objective_delta_vs_reference"
                ],
                "binding_constraints": ";".join(
                    row["binding_constraints"]
                ),
                "selected_player_ids": ";".join(
                    str(pid) for pid in row["selected_player_ids"]
                ),
            }
        )
    return pd.DataFrame.from_records(records)
