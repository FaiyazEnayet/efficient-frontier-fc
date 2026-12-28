"""Scenario-robust squad selection with an exact CVaR objective.

The nominal optimizer trusts one rating per player. Ratings are
estimates, so a squad that wins on point estimates can be fragile:
one player's true value landing at the low end of his range can erase
the edge. This module selects the squad that maximizes

    expected value - risk_aversion * CVaR_alpha(loss)

over user-supplied rating scenarios, where loss is negative squad
value in a scenario and CVaR_alpha is the probability-weighted mean
loss in the worst ``1 - alpha`` tail. The Rockafellar-Uryasev
formulation keeps the problem a MILP: binary selection variables,
one free threshold variable, and one nonnegative excess variable per
scenario. Budget, squad size and positional minimums are exactly the
constraints ``select_squad`` enforces, validated by the same code.

Scenarios are inputs, never invented here. Callers build them from
prior panels only (for example bootstrap resamples of past matches),
so no future information enters selection. ``risk_aversion=0``
recovers the expected-value squad; large values approach worst-tail
maximization. The report also evaluates the nominal point-estimate
squad under the same scenarios, so the price of robustness (expected
value given up) and what it buys (tail improvement) are both explicit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from effc.portfolio.portfolio import (
    POS_QUOTA,
    SQUAD_SIZE,
    InfeasibleError,
    _validate_inputs,
    _validate_player_ids,
    _validate_scalar,
    select_squad,
)


def _to_float_array(values, name):
    """Convert numeric array-like or DataFrame to a float ndarray.

    Rejects booleans, strings, bytes, complex numbers, and other
    non-numeric objects instead of silently coercing them with
    ``dtype=float``.
    """
    if isinstance(values, pd.DataFrame):
        for col, dtype in values.dtypes.items():
            if pd.api.types.is_bool_dtype(dtype):
                raise ValueError(
                    f"{name} column {col!r} must be numeric, not boolean"
                )
            if pd.api.types.is_string_dtype(dtype) and not (
                pd.api.types.is_object_dtype(dtype)
            ):
                raise ValueError(
                    f"{name} column {col!r} must be numeric, not string"
                )
        raw = values.to_numpy()
    else:
        if not isinstance(values, np.ndarray):
            def _reject_non_numeric(obj):
                if isinstance(obj, (bool, np.bool_)):
                    raise ValueError(
                        f"{name} must contain numeric values, not booleans"
                    )
                if isinstance(obj, (str, bytes, np.str_, np.bytes_)):
                    raise ValueError(
                        f"{name} must contain numeric values, not strings"
                    )
                if isinstance(obj, (complex, np.complexfloating)):
                    raise ValueError(
                        f"{name} must contain real numeric values, "
                        "not complex numbers"
                    )
                if isinstance(obj, (list, tuple)):
                    for item in obj:
                        _reject_non_numeric(item)
            _reject_non_numeric(values)
        raw = np.asarray(values)
    if raw.dtype.kind == "b":
        raise ValueError(f"{name} must contain numeric values, not booleans")
    if raw.dtype.kind in ("U", "S"):
        raise ValueError(f"{name} must contain numeric values, not strings")
    if raw.dtype.kind == "c":
        raise ValueError(
            f"{name} must contain real numeric values, not complex numbers"
        )
    if raw.dtype.kind == "O":
        for item in raw.flat:
            if isinstance(item, (bool, np.bool_)):
                raise ValueError(
                    f"{name} must contain numeric values, not booleans"
                )
            if isinstance(item, (str, bytes, np.str_, np.bytes_)):
                raise ValueError(
                    f"{name} must contain numeric values, not strings"
                )
            if isinstance(item, (complex, np.complexfloating)):
                raise ValueError(
                    f"{name} must contain real numeric values, "
                    "not complex numbers"
                )
    if raw.dtype.kind not in ("i", "u", "f", "O"):
        raise ValueError(
            f"{name} must contain real numeric values, got dtype {raw.dtype}"
        )
    try:
        return raw.astype(float)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must contain real numeric values") from None


def _scenario_matrix(scenarios, ratings, value_col):
    """Validated (players x scenarios) float matrix aligned to ratings.

    Accepts a DataFrame indexed by player_id (columns are scenarios)
    or a 2D array-like with one row per ratings row. Missing players,
    duplicate ids, non-finite values and shape mismatches raise;
    nothing is silently filled or dropped.
    """
    n = len(ratings)
    if isinstance(scenarios, pd.DataFrame):
        if "player_id" not in ratings.columns:
            raise ValueError(
                "scenario DataFrame is indexed by player_id but ratings "
                "has no player_id column"
            )
        if scenarios.index.has_duplicates:
            raise ValueError("duplicate player_id values in scenarios")
        aligned = scenarios.reindex(ratings["player_id"])
        if aligned.isna().to_numpy().any():
            raise ValueError(
                "scenarios missing players present in ratings; "
                "every player needs a scenario row"
            )
        matrix = _to_float_array(aligned, "scenarios")
    else:
        matrix = _to_float_array(scenarios, "scenarios")
        if matrix.ndim != 2:
            raise ValueError(
                f"scenarios must be 2D (players x scenarios), "
                f"got shape {matrix.shape}"
            )
        if matrix.shape[0] != n:
            raise ValueError(
                f"scenarios has {matrix.shape[0]} rows but ratings "
                f"has {n} players"
            )
    if matrix.shape[1] == 0:
        raise ValueError("scenarios must contain at least one scenario")
    if not np.isfinite(matrix).all():
        raise ValueError("scenarios contain NaN or infinite values")
    return matrix


def _probabilities(probabilities, n_scenarios):
    if probabilities is None:
        return np.full(n_scenarios, 1.0 / n_scenarios)
    p = _to_float_array(probabilities, "probabilities")
    if p.shape != (n_scenarios,):
        raise ValueError(
            f"probabilities must have one entry per scenario "
            f"({n_scenarios}), got shape {p.shape}"
        )
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("probabilities must be finite and nonnegative")
    total = p.sum()
    if total <= 0:
        raise ValueError("probabilities must sum to a positive value")
    return p / total


def _cvar(losses, probabilities, alpha):
    """Exact discrete CVaR_alpha of a loss distribution."""
    order = np.argsort(losses)[::-1]
    tail_mass = 1.0 - alpha
    remaining = tail_mass
    total = 0.0
    for idx in order:
        take = min(probabilities[idx], remaining)
        total += take * losses[idx]
        remaining -= take
        if remaining <= 1e-15:
            break
    return total / tail_mass


def _evaluate(mask, matrix, probabilities, alpha, risk_aversion):
    values = matrix[mask].sum(axis=0)
    expected = float(probabilities @ values)
    cvar = float(_cvar(-values, probabilities, alpha))
    return {
        "expected_value": expected,
        "cvar_loss": cvar,
        "worst_value": float(values.min()),
        "best_value": float(values.max()),
        "objective": expected - risk_aversion * cvar,
        "scenario_values": [float(v) for v in values],
    }


def select_robust_squad(
    ratings: pd.DataFrame,
    scenarios,
    budget: float,
    squad_size: int = SQUAD_SIZE,
    quota: dict[str, int] | None = None,
    alpha: float = 0.9,
    risk_aversion: float = 1.0,
    probabilities=None,
    value_col: str = "vaep_per90",
) -> dict:
    """Squad maximizing expected value minus risk-averse CVaR loss.

    ``scenarios`` is a players-by-scenarios matrix of rating outcomes
    (DataFrame indexed by player_id, or array aligned to ``ratings``
    rows), built by the caller from prior data only. ``alpha`` in
    [0, 1) sets the tail: 0.9 prices the worst 10% of scenarios.
    Returns the selected rows plus a report comparing the robust
    squad with the nominal point-estimate squad under the scenarios.
    """
    if isinstance(alpha, bool):
        raise ValueError(f"alpha must be in [0, 1), got {alpha}")
    try:
        alpha = float(alpha)
    except (TypeError, ValueError):
        raise ValueError(f"alpha must be in [0, 1), got {alpha}") from None
    if not np.isfinite(alpha) or not 0.0 <= alpha < 1.0:
        raise ValueError(f"alpha must be in [0, 1), got {alpha}")
    risk_aversion = _validate_scalar(risk_aversion, "risk_aversion")
    quota = POS_QUOTA if quota is None else quota
    _validate_player_ids(ratings)
    matrix = _scenario_matrix(scenarios, ratings, value_col)
    probs = _probabilities(probabilities, matrix.shape[1])
    wage = ratings["wage_eur"].to_numpy(dtype=float)
    groups = ratings["pos_group"].to_numpy()
    expected_ratings = matrix @ probs
    squad_size, quota = _validate_inputs(
        expected_ratings, wage, groups, budget, squad_size, quota,
        np.zeros(len(ratings)),
        player_ids=(
            ratings["player_id"] if "player_id" in ratings.columns else None
        ),
        value_name=value_col,
    )

    n, n_scenarios = matrix.shape
    # Variables: x (n binary), eta (free), u (n_scenarios nonnegative).
    # Minimize -E[value] + risk_aversion * (eta + sum p_s u_s/(1-alpha))
    # subject to u_s >= -value_s(x) - eta for every scenario s.
    c = np.concatenate([
        -expected_ratings,
        [risk_aversion],
        risk_aversion * probs / (1.0 - alpha),
    ])
    rows, lb, ub = [], [], []

    def add(row_x, eta_coef, u_coefs, low, high):
        rows.append(np.concatenate([row_x, [eta_coef], u_coefs]))
        lb.append(low)
        ub.append(high)

    zeros_u = np.zeros(n_scenarios)
    add(wage, 0.0, zeros_u, 0.0, float(budget))
    add(np.ones(n), 0.0, zeros_u, squad_size, squad_size)
    for group, minimum in quota.items():
        add((groups == group).astype(float), 0.0, zeros_u,
            minimum, squad_size)
    for s in range(n_scenarios):
        u = np.zeros(n_scenarios)
        u[s] = 1.0
        # u_s + eta + value_s(x) >= 0
        add(matrix[:, s], 1.0, u, 0.0, np.inf)

    integrality = np.concatenate([np.ones(n), np.zeros(1 + n_scenarios)])
    bounds = Bounds(
        np.concatenate([np.zeros(n), [-np.inf], np.zeros(n_scenarios)]),
        np.concatenate([np.ones(n), [np.inf], np.full(n_scenarios, np.inf)]),
    )
    res = milp(
        c,
        constraints=LinearConstraint(
            np.vstack(rows), np.array(lb, dtype=float),
            np.array(ub, dtype=float),
        ),
        integrality=integrality,
        bounds=bounds,
    )
    if not res.success:
        raise InfeasibleError(
            InfeasibleError.MILP_INFEASIBLE,
            f"{res.message} (budget={budget}, squad_size={squad_size})",
        )
    mask = (res.x[:n] > 0.5)
    robust = _evaluate(mask, matrix, probs, alpha, risk_aversion)

    nominal = select_squad(
        ratings, budget, squad_size=squad_size, quota=quota,
        value_col=value_col,
    )
    nominal_mask = np.zeros(n, dtype=bool)
    nominal_mask[ratings.index.get_indexer(nominal.index)] = True
    nominal_eval = _evaluate(
        nominal_mask, matrix, probs, alpha, risk_aversion
    )
    selected = ratings[mask].copy()
    return {
        "squad": selected,
        "selected_ids": (
            selected["player_id"].tolist()
            if "player_id" in selected.columns else None
        ),
        "alpha": alpha,
        "risk_aversion": risk_aversion,
        "n_scenarios": int(n_scenarios),
        "wage_bill": float(selected["wage_eur"].sum()),
        "robust": robust,
        "nominal": nominal_eval,
        "nominal_ids": (
            nominal["player_id"].tolist()
            if "player_id" in nominal.columns else None
        ),
        "price_of_robustness": (
            nominal_eval["expected_value"] - robust["expected_value"]
        ),
        "tail_improvement": (
            nominal_eval["cvar_loss"] - robust["cvar_loss"]
        ),
        "solver_objective": float(-res.fun),
    }
