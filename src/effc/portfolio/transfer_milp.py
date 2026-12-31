"""Two-stage stochastic transfer MILP with starting-XI recourse.

A transfer window commits a squad before the next phase's player form
and availability resolve. This module models that decision directly as
a two-stage stochastic mixed-integer linear program on the existing
SciPy HiGHS solver:

First stage (before uncertainty resolves):
    binary x_i in {0, 1} selects the roster of size ``squad_size``
    subject to the weekly wage budget, positional minimums, and an
    optional cap on outgoing transfers relative to ``current_squad_ids``.

Second stage (recourse in each scenario s = 1..S with probability p_s):
    binary z_{s,i} in {0, 1} chooses an exact-formation starting XI
    inside the first-stage roster (z_{s,i} <= x_i for all s, i)
    to maximize expected deployed value per match:

        maximize  sum_s p_s sum_i (r_{s,i} * a_{s,i}) * z_{s,i}

where r_{s,i} is player i's per-90 rating in scenario s and a_{s,i} in
[0, 1] is player i's availability or starter exposure in scenario s.

Scenarios and availabilities are caller-supplied inputs, never invented
here. The deterministic baseline (``deterministic_transfer_baseline``)
picks the first-stage roster on the probability-weighted mean value per
player, then evaluates the optimal recourse XI in every scenario. The
value of the stochastic solution (VSS) is the stochastic objective
minus the baseline objective evaluated under the exact same scenarios.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from effc.portfolio.joint_selection import _count, _formation_counts
from effc.portfolio.portfolio import (
    POS_QUOTA,
    SQUAD_SIZE,
    InfeasibleError,
    _validate_inputs,
    _validate_player_ids,
    _validate_scalar,
)


def _validate_scenario_matrix(matrix, player_ids, label):
    """Return a finite (n_scenarios, n_players) float array aligned to ids."""
    if isinstance(matrix, pd.DataFrame):
        missing = [pid for pid in player_ids if pid not in matrix.columns]
        if missing:
            raise ValueError(
                f"{label} is missing {len(missing)} player id(s): "
                f"{missing[:5]}"
            )
        arr = matrix.loc[:, player_ids].to_numpy(dtype=float)
    else:
        arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"{label} must be 2-D (n_scenarios, n_players)")
    if arr.shape[0] < 1:
        raise ValueError(f"{label} must contain at least one scenario")
    if arr.shape[1] != len(player_ids):
        raise ValueError(
            f"{label} has {arr.shape[1]} player column(s), expected "
            f"{len(player_ids)}"
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"{label} contains non-finite values")
    return arr


def _validate_probabilities(probabilities, n_scenarios):
    """Validate and return scenario probabilities summing to 1."""
    if probabilities is None:
        return np.full(n_scenarios, 1.0 / n_scenarios, dtype=float)
    probs = np.asarray(probabilities, dtype=float)
    if probs.ndim != 1 or len(probs) != n_scenarios:
        raise ValueError(
            f"probabilities must have length {n_scenarios}, got {probs.shape}"
        )
    if not np.isfinite(probs).all() or (probs < 0.0).any():
        raise ValueError("probabilities must be finite and nonnegative")
    total = float(probs.sum())
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"probabilities must sum to 1.0, got {total}")
    return probs / total


def _validate_transfer_constraints(current_squad_ids, max_transfers, player_ids):
    """Return (current_mask, max_transfers) or (None, None) when unused."""
    if max_transfers is None and current_squad_ids is None:
        return None, None
    if current_squad_ids is None or max_transfers is None:
        raise ValueError(
            "current_squad_ids and max_transfers must be supplied together"
        )
    max_t = _count(max_transfers, "max_transfers")
    current_set = set(current_squad_ids)
    unknown = sorted(current_set.difference(player_ids))
    if unknown:
        raise ValueError(
            f"current_squad_ids contains unknown player id(s): {unknown[:5]}"
        )
    mask = np.array([pid in current_set for pid in player_ids], dtype=bool)
    return mask, max_t


def _solve_recourse_xi(values, groups, squad_mask, form_counts):
    """Solve the second-stage starting-XI MILP for one scenario."""
    n = len(values)
    A_rows = []
    lb = []
    ub = []

    for group, count in form_counts.items():
        row = np.zeros(n, dtype=float)
        for i in range(n):
            if groups[i] == group:
                row[i] = 1.0
        A_rows.append(row)
        lb.append(float(count))
        ub.append(float(count))

    total_row = np.ones(n, dtype=float)
    total_xi = float(sum(form_counts.values()))
    A_rows.append(total_row)
    lb.append(total_xi)
    ub.append(total_xi)

    constraints = LinearConstraint(np.vstack(A_rows), lb, ub)
    bounds = Bounds(
        lb=np.zeros(n, dtype=float),
        ub=squad_mask.astype(float),
    )
    res = milp(
        c=-values,
        integrality=np.ones(n, dtype=int),
        bounds=bounds,
        constraints=constraints,
    )
    if not res.success or res.x is None:
        raise InfeasibleError(
            InfeasibleError.MILP_INFEASIBLE,
            f"recourse XI infeasible: {res.message}",
        )
    xi_mask = res.x > 0.5
    return xi_mask, float(values[xi_mask].sum())


def _build_and_solve_transfer_milp(
    eff_values,
    probs,
    wages,
    groups,
    budget,
    squad_size,
    pos_quota,
    form_counts,
    current_mask,
    max_transfers,
):
    """Build and solve the extensive-form two-stage transfer MILP."""
    n_scenarios, n_players = eff_values.shape
    n_vars = n_players + n_scenarios * n_players

    c = np.zeros(n_vars, dtype=float)
    for s in range(n_scenarios):
        start = n_players + s * n_players
        c[start : start + n_players] = -probs[s] * eff_values[s]

    rows = []
    lb = []
    ub = []

    # 1. Wage budget on first-stage roster.
    wage_row = np.zeros(n_vars, dtype=float)
    wage_row[:n_players] = wages
    rows.append(wage_row)
    lb.append(-np.inf)
    ub.append(float(budget))

    # 2. Exact first-stage squad size.
    size_row = np.zeros(n_vars, dtype=float)
    size_row[:n_players] = 1.0
    rows.append(size_row)
    lb.append(float(squad_size))
    ub.append(float(squad_size))

    # 3. Positional minimums on first-stage roster.
    for group, minimum in pos_quota.items():
        if minimum <= 0:
            continue
        row = np.zeros(n_vars, dtype=float)
        for i in range(n_players):
            if groups[i] == group:
                row[i] = 1.0
        rows.append(row)
        lb.append(float(minimum))
        ub.append(np.inf)

    # 4. Optional cap on outgoing transfers relative to current_squad_ids.
    #    sum_{i in current} (1 - x_i) <= max_transfers
    #    <=> -sum_{i in current} x_i <= max_transfers - |current|
    if current_mask is not None and max_transfers is not None:
        stay_row = np.zeros(n_vars, dtype=float)
        stay_row[:n_players] = current_mask.astype(float)
        rows.append(stay_row)
        min_keep = float(max(0, int(current_mask.sum()) - max_transfers))
        lb.append(min_keep)
        ub.append(np.inf)

    # 5. Linking constraints: z_{s,i} <= x_i for every scenario s and player i.
    for s in range(n_scenarios):
        offset = n_players + s * n_players
        for i in range(n_players):
            row = np.zeros(n_vars, dtype=float)
            row[i] = -1.0
            row[offset + i] = 1.0
            rows.append(row)
            lb.append(-np.inf)
            ub.append(0.0)

    # 6. Second-stage formation counts in every scenario.
    for s in range(n_scenarios):
        offset = n_players + s * n_players
        for group, count in form_counts.items():
            row = np.zeros(n_vars, dtype=float)
            for i in range(n_players):
                if groups[i] == group:
                    row[offset + i] = 1.0
            rows.append(row)
            lb.append(float(count))
            ub.append(float(count))

    constraints = LinearConstraint(np.vstack(rows), lb, ub)
    bounds = Bounds(
        lb=np.zeros(n_vars, dtype=float),
        ub=np.ones(n_vars, dtype=float),
    )
    res = milp(
        c=c,
        integrality=np.ones(n_vars, dtype=int),
        bounds=bounds,
        constraints=constraints,
    )
    if not res.success or res.x is None:
        raise InfeasibleError(
            InfeasibleError.MILP_INFEASIBLE,
            f"two-stage transfer MILP infeasible: {res.message}",
        )

    squad_mask = res.x[:n_players] > 0.5
    xi_masks = [
        res.x[n_players + s * n_players : n_players + (s + 1) * n_players] > 0.5
        for s in range(n_scenarios)
    ]
    scenario_values = [
        float(eff_values[s, xi_masks[s]].sum()) for s in range(n_scenarios)
    ]
    expected_obj = float(np.dot(probs, scenario_values))
    return squad_mask, xi_masks, scenario_values, expected_obj


def solve_two_stage_transfer(
    players: pd.DataFrame,
    scenario_ratings,
    budget: float,
    scenario_availability=None,
    probabilities=None,
    formation="4-3-3",
    squad_size: int = SQUAD_SIZE,
    quota=None,
    current_squad_ids=None,
    max_transfers=None,
    wage_col: str = "wage_eur",
    pos_col: str = "pos_group",
    id_col: str = "player_id",
) -> dict:
    """Solve the two-stage stochastic transfer MILP.

    Parameters
    ----------
    players:
        DataFrame with ``id_col``, ``wage_col``, and ``pos_col``.
    scenario_ratings:
        2-D array-like or DataFrame of shape (n_scenarios, n_players)
        containing caller-supplied per-90 player ratings per scenario.
    budget:
        Maximum weekly wage bill of the first-stage squad.
    scenario_availability:
        Optional 2-D array-like or DataFrame in [0, 1] giving starter
        exposure or availability per scenario. Defaults to all 1.0.
    probabilities:
        Optional 1-D scenario probabilities summing to 1.0. Defaults to
        uniform 1 / n_scenarios.
    formation:
        Formation name from ``FORMATIONS`` or mapping of group to exact
        starter count.
    squad_size:
        Exact first-stage squad size.
    quota:
        Positional roster minimums. Defaults to ``POS_QUOTA`` tightened
        so every formation slot has at least one eligible player.
    current_squad_ids:
        Optional iterable of player IDs already at the club.
    max_transfers:
        Optional maximum number of outgoing transfers from
        ``current_squad_ids``.
    """
    player_ids = players[id_col].tolist()
    _validate_player_ids(player_ids)
    wages = players[wage_col].to_numpy(dtype=float)
    groups = players[pos_col].astype(str).to_numpy()
    budget = _validate_scalar(budget, "budget")
    squad_size = _count(squad_size, "squad_size")
    form_counts = _formation_counts(formation)

    base_quota = POS_QUOTA if quota is None else dict(quota)
    eff_quota = {
        g: max(int(base_quota.get(g, 0)), int(form_counts.get(g, 0)))
        for g in set(base_quota) | set(form_counts)
    }

    dummy_mu = np.zeros(len(player_ids), dtype=float)
    _validate_inputs(
        dummy_mu,
        wages,
        groups,
        budget,
        squad_size,
        eff_quota,
        gamma=0.0,
        idio_var=dummy_mu,
        kappa=0.0,
    )

    ratings = _validate_scenario_matrix(
        scenario_ratings, player_ids, "scenario_ratings"
    )
    n_scenarios, n_players = ratings.shape
    if scenario_availability is None:
        availability = np.ones((n_scenarios, n_players), dtype=float)
    else:
        availability = _validate_scenario_matrix(
            scenario_availability, player_ids, "scenario_availability"
        )
        if availability.shape[0] != n_scenarios:
            raise ValueError(
                "scenario_availability and scenario_ratings must have the "
                "same number of scenarios"
            )
        if (availability < 0.0).any() or (availability > 1.0).any():
            raise ValueError("scenario_availability values must lie in [0, 1]")

    probs = _validate_probabilities(probabilities, n_scenarios)
    current_mask, max_t = _validate_transfer_constraints(
        current_squad_ids, max_transfers, player_ids
    )

    eff_values = ratings * availability
    squad_mask, xi_masks, scenario_values, expected_obj = (
        _build_and_solve_transfer_milp(
            eff_values=eff_values,
            probs=probs,
            wages=wages,
            groups=groups,
            budget=budget,
            squad_size=squad_size,
            pos_quota=eff_quota,
            form_counts=form_counts,
            current_mask=current_mask,
            max_transfers=max_t,
        )
    )

    selected_ids = [player_ids[i] for i in range(n_players) if squad_mask[i]]
    n_outgoing = (
        int((current_mask & ~squad_mask).sum())
        if current_mask is not None
        else None
    )
    return {
        "squad_ids": selected_ids,
        "wage_bill": float(wages[squad_mask].sum()),
        "squad_size": len(selected_ids),
        "expected_objective": expected_obj,
        "scenario_objectives": scenario_values,
        "scenario_xi_ids": [
            [player_ids[i] for i in range(n_players) if xi_masks[s][i]]
            for s in range(n_scenarios)
        ],
        "n_outgoing": n_outgoing,
        "formation": dict(form_counts),
        "probabilities": probs.tolist(),
    }


def deterministic_transfer_baseline(
    players: pd.DataFrame,
    scenario_ratings,
    budget: float,
    scenario_availability=None,
    probabilities=None,
    formation="4-3-3",
    squad_size: int = SQUAD_SIZE,
    quota=None,
    current_squad_ids=None,
    max_transfers=None,
    wage_col: str = "wage_eur",
    pos_col: str = "pos_group",
    id_col: str = "player_id",
) -> dict:
    """Mean-value first-stage roster evaluated with optimal XI recourse."""
    player_ids = players[id_col].tolist()
    _validate_player_ids(player_ids)
    wages = players[wage_col].to_numpy(dtype=float)
    groups = players[pos_col].astype(str).to_numpy()
    budget = _validate_scalar(budget, "budget")
    squad_size = _count(squad_size, "squad_size")
    form_counts = _formation_counts(formation)

    base_quota = POS_QUOTA if quota is None else dict(quota)
    eff_quota = {
        g: max(int(base_quota.get(g, 0)), int(form_counts.get(g, 0)))
        for g in set(base_quota) | set(form_counts)
    }

    ratings = _validate_scenario_matrix(
        scenario_ratings, player_ids, "scenario_ratings"
    )
    n_scenarios, n_players = ratings.shape
    if scenario_availability is None:
        availability = np.ones((n_scenarios, n_players), dtype=float)
    else:
        availability = _validate_scenario_matrix(
            scenario_availability, player_ids, "scenario_availability"
        )
        if availability.shape[0] != n_scenarios:
            raise ValueError(
                "scenario_availability and scenario_ratings must have the "
                "same number of scenarios"
            )
        if (availability < 0.0).any() or (availability > 1.0).any():
            raise ValueError("scenario_availability values must lie in [0, 1]")

    probs = _validate_probabilities(probabilities, n_scenarios)
    current_mask, max_t = _validate_transfer_constraints(
        current_squad_ids, max_transfers, player_ids
    )

    eff_values = ratings * availability
    mean_eff = (probs[:, None] * eff_values).sum(axis=0, keepdims=True)
    squad_mask, _, _, _ = _build_and_solve_transfer_milp(
        eff_values=mean_eff,
        probs=np.array([1.0], dtype=float),
        wages=wages,
        groups=groups,
        budget=budget,
        squad_size=squad_size,
        pos_quota=eff_quota,
        form_counts=form_counts,
        current_mask=current_mask,
        max_transfers=max_t,
    )

    scenario_values = []
    scenario_xi_ids = []
    for s in range(n_scenarios):
        xi_mask, obj = _solve_recourse_xi(
            eff_values[s], groups, squad_mask, form_counts
        )
        scenario_values.append(obj)
        scenario_xi_ids.append(
            [player_ids[i] for i in range(n_players) if xi_mask[i]]
        )

    selected_ids = [player_ids[i] for i in range(n_players) if squad_mask[i]]
    n_outgoing = (
        int((current_mask & ~squad_mask).sum())
        if current_mask is not None
        else None
    )
    return {
        "squad_ids": selected_ids,
        "wage_bill": float(wages[squad_mask].sum()),
        "squad_size": len(selected_ids),
        "expected_objective": float(np.dot(probs, scenario_values)),
        "scenario_objectives": scenario_values,
        "scenario_xi_ids": scenario_xi_ids,
        "n_outgoing": n_outgoing,
        "formation": dict(form_counts),
        "probabilities": probs.tolist(),
    }


def compare_transfer_vs_baseline(
    players: pd.DataFrame,
    scenario_ratings,
    budget: float,
    scenario_availability=None,
    probabilities=None,
    formation="4-3-3",
    squad_size: int = SQUAD_SIZE,
    quota=None,
    current_squad_ids=None,
    max_transfers=None,
    wage_col: str = "wage_eur",
    pos_col: str = "pos_group",
    id_col: str = "player_id",
) -> dict:
    """Compare two-stage stochastic transfer MILP against mean baseline."""
    kwargs = dict(
        players=players,
        scenario_ratings=scenario_ratings,
        budget=budget,
        scenario_availability=scenario_availability,
        probabilities=probabilities,
        formation=formation,
        squad_size=squad_size,
        quota=quota,
        current_squad_ids=current_squad_ids,
        max_transfers=max_transfers,
        wage_col=wage_col,
        pos_col=pos_col,
        id_col=id_col,
    )
    stochastic = solve_two_stage_transfer(**kwargs)
    baseline = deterministic_transfer_baseline(**kwargs)
    vss = stochastic["expected_objective"] - baseline["expected_objective"]
    overlap = len(set(stochastic["squad_ids"]) & set(baseline["squad_ids"]))
    return {
        "stochastic": stochastic,
        "baseline": baseline,
        "vss": float(vss),
        "roster_overlap": overlap,
    }
