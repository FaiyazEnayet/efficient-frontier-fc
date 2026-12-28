"""Squad construction as constrained selection (the quant core).

A squad is a binary portfolio: x_i = 1 if the player is signed. The
efficient frontier traces max expected VAEP against the wage budget.
Risk enters as a penalty on idiosyncratic variance (linear, so the
problem stays a MILP); the full factor-model risk is reported ex post.

Risk objective, stated plainly: the MILP maximizes summed value minus
gamma times summed idiosyncratic variance, where idiosyncratic
variance is the factor fit's own residual variance per player (see
effc.ratings.covariance.fit_factor_model). It does NOT penalize full
covariance: the covariance diagonal is total variance, not
idiosyncratic variance, and must never be passed as idio_var. Full
factor covariance is reported ex post by squad_risk.

Uncertainty objective (Stage 3 U10 part 1): selection can instead
maximize the lower confidence bound, summed value minus kappa times
summed per-player uncertainty, where uncertainty is the standard error
of the player's VAEP/90 estimated from prior real-match panels only
(see effc.ratings.covariance.estimate_player_uncertainty). kappa = 0
recovers the nominal result exactly. The two penalties compose: the
objective is mu - gamma * idio_var - kappa * uncertainty.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from effc.analysis.profiling import stage_timer

SQUAD_SIZE = 23
POS_QUOTA = {"GK": 2, "DEF": 6, "MID": 6, "FWD": 4}  # minimums; sum = 18 < 23

FORMATIONS = {
    "4-3-3": {"GK": 1, "DEF": 4, "MID": 3, "FWD": 3},
    "4-2-3-1": {"GK": 1, "DEF": 4, "MID": 5, "FWD": 1},
    "3-5-2": {"GK": 1, "DEF": 3, "MID": 5, "FWD": 2},
}


class InfeasibleError(RuntimeError):
    """The requested squad cannot be built.

    `reason` is a short machine-readable code; the message explains it.
    Subclasses RuntimeError so existing `except RuntimeError` handlers
    (e.g. the frontier's skip-on-infeasible-budget) keep working.
    """

    EMPTY_GROUP = "empty_group"
    QUOTA_EXCEEDS_SQUAD = "quota_exceeds_squad"
    QUOTAS_EXCEED_SQUAD = "quotas_exceed_squad"
    POOL_TOO_SMALL = "pool_too_small"
    MILP_INFEASIBLE = "milp_infeasible"
    ROTATION_NO_RESERVE = "rotation_no_reserve"
    ROTATION_AVAILABILITY = "rotation_availability"

    def __init__(self, reason: str, detail: str = ""):
        self.reason = reason
        self.detail = detail
        msg = f"infeasible squad ({reason})"
        if detail:
            msg += f": {detail}"
        super().__init__(msg)


def _count(value, label):
    """A whole, nonnegative count, mirroring joint_selection._count.

    Integral floats (5.0) are counts; fractional, boolean, NaN and
    infinite values are not, and never reach the solver as bounds.
    """
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a whole number, got {value}")
    try:
        whole = int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            f"{label} must be a whole number, got {value}"
        ) from None
    if whole != value:
        raise ValueError(f"{label} must be a whole number, got {value}")
    if whole < 0:
        raise ValueError(f"{label} must be nonnegative, got {value}")
    return whole


def _validate_scalar(value, label):
    """A finite, nonnegative penalty weight (gamma, kappa, ...)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{label} must be finite and nonnegative, got {value}"
        ) from None
    if isinstance(value, bool) or not np.isfinite(number):
        raise ValueError(
            f"{label} must be finite and nonnegative, got {value}"
        )
    if number < 0:
        raise ValueError(f"{label} must be nonnegative, got {value}")
    return number


def _validate_budget(budget, allow_negative=False):
    """A finite wage budget; NaN keeps its long-standing message.

    ``allow_negative`` is the frontier sweep, where a finite negative
    budget is simply a budget no squad fits and is skipped like any
    other infeasible budget. A NaN or infinite budget is corrupt
    input and raises everywhere.
    """
    try:
        number = float(budget)
    except (TypeError, ValueError):
        raise ValueError(
            f"budget must be finite and nonnegative, got {budget}"
        ) from None
    if np.isnan(number):
        raise ValueError("NaN budget")
    if isinstance(budget, bool):
        raise ValueError(
            f"budget must be finite and nonnegative, got {budget}"
        )
    if not np.isfinite(number) or (number < 0 and not allow_negative):
        raise ValueError(
            f"budget must be finite and nonnegative, got {budget}"
        )
    return number


def _validate_array(values, name, nonnegative_detail=None):
    """Finite values for every player, nonnegative where required.

    NaN keeps the established "NaN in <name>" message. Infinity is
    rejected the same way: an infinite rating, wage, variance or
    uncertainty can never describe a real player, and at kappa = 0 an
    infinite uncertainty would still poison the objective with NaN.
    Ratings may be negative; wages, variances and standard errors
    pass ``nonnegative_detail`` and may not.
    """
    arr = np.asarray(values, dtype=float)
    if np.isnan(arr).any():
        raise ValueError(f"NaN in {name}: cannot optimize on missing values")
    if not np.isfinite(arr).all():
        raise ValueError(
            f"infinite {name}: cannot optimize on missing values"
        )
    if nonnegative_detail is not None and (arr < 0).any():
        raise ValueError(nonnegative_detail)
    return arr


def _validate_player_ids(frame_or_ids):
    """One row per player, whenever the frame carries player ids.

    Frames without a player_id column keep working (generic pools);
    with the column present, a missing or duplicate id raises, so
    one player can never be signed, started or counted twice. A bare
    id sequence is checked the same way.
    """
    if isinstance(frame_or_ids, pd.DataFrame):
        if "player_id" not in frame_or_ids.columns:
            return
        ids = frame_or_ids["player_id"]
    else:
        ids = pd.Series(list(frame_or_ids))
    if ids.isna().any():
        raise ValueError(
            "missing player_id values: every player needs an id"
        )
    if ids.duplicated().any():
        raise ValueError(
            "duplicate player_id values: one player cannot be signed twice"
        )


def _validate_inputs(mu, wage, groups, budget, n_pick, quota, idio_var,
                     uncertainty=None, gamma=0.0, kappa=0.0,
                     player_ids=None, value_name="vaep_per90"):
    """Fail fast on inputs that can never yield a valid squad.

    Every requested quota is enforced: a quota on an empty group is an
    error, never a silently skipped constraint. Wages, variances and
    uncertainties are finite and nonnegative, ratings finite (they
    may be negative), the budget finite and nonnegative, counts
    whole, and player ids unique when supplied. Returns the
    normalized (squad size, quota) counts for the solver.
    """
    _validate_scalar(gamma, "gamma")
    _validate_scalar(kappa, "kappa")
    if player_ids is not None:
        _validate_player_ids(player_ids)
    n_pick = _count(n_pick, "squad size")
    if n_pick <= 0:
        raise ValueError(f"squad size must be positive, got {n_pick}")
    n = len(mu)
    # Every per-player array must describe the same pool. A shorter
    # wage or group array previously passed validation and reached
    # the solver with mismatched constraint rows.
    for label, values in (
        ("wage_eur", wage), ("pos_group", groups),
        ("idio_var", idio_var), ("uncertainty", uncertainty),
    ):
        if values is not None and len(values) != n:
            raise ValueError(
                f"{label} has {len(values)} entries but the player "
                f"pool has {n}"
            )
    if n_pick > n:
        raise InfeasibleError(
            InfeasibleError.POOL_TOO_SMALL,
            f"need {n_pick} players from a pool of {n}",
        )
    _validate_array(mu, value_name)
    _validate_array(
        wage, "wage_eur",
        nonnegative_detail="negative wage_eur: wages cannot be negative",
    )
    _validate_array(
        idio_var, "idio_var",
        nonnegative_detail=(
            "negative idio_var: variances cannot be negative"
        ),
    )
    if uncertainty is not None:
        _validate_array(
            uncertainty, "uncertainty",
            nonnegative_detail=(
                "negative uncertainty: standard errors cannot be negative"
            ),
        )
    _validate_budget(budget)
    quota = {g: _count(q, f"quota for {g}") for g, q in quota.items()}
    total_min = 0
    for g, q in quota.items():
        if q > n_pick:
            raise InfeasibleError(
                InfeasibleError.QUOTA_EXCEEDS_SQUAD,
                f"{g} minimum {q} exceeds squad size {n_pick}",
            )
        n_group = int((groups == g).sum())
        if q > 0 and n_group == 0:
            raise InfeasibleError(
                InfeasibleError.EMPTY_GROUP,
                f"quota needs {q} {g} but the pool has no {g} players",
            )
        total_min += q
    if total_min > n_pick:
        raise InfeasibleError(
            InfeasibleError.QUOTAS_EXCEED_SQUAD,
            f"positional minima sum to {total_min} but squad size is {n_pick}",
        )
    return n_pick, quota


def _build_milp_problem(
    mu: np.ndarray,
    wage: np.ndarray,
    groups: np.ndarray,
    n_pick: int,
    quota: dict[str, int],
    gamma: float,
    idio_var: np.ndarray,
    kappa: float = 0.0,
    uncertainty: np.ndarray | None = None,
) -> dict:
    """Objective and constraint coefficients for squad selection.

    Everything except the wage budget: the first constraint row is
    the wage row and its upper bound is filled in per solve by
    ``_solve_milp_problem``. Building once and re-solving across
    budgets (the efficient frontier sweep) therefore reuses the
    identical coefficient matrices; only one bound changes. Inputs
    must already have passed ``_validate_inputs``.
    """
    n = len(mu)
    unc = (
        np.asarray(uncertainty, dtype=float)
        if uncertainty is not None
        else np.zeros(n)
    )
    # Lower confidence bound: kappa = 0 subtracts exactly 0, so the
    # nominal objective (and therefore the nominal squad) is recovered
    # exactly, not approximately.
    c = -(mu - gamma * idio_var - kappa * unc)  # minimize negative utility
    A_rows, lb, ub = [], [], []
    A_rows.append(wage)
    lb.append(0.0)
    ub.append(np.inf)  # wage budget, set per solve
    ones = np.ones(n)
    A_rows.append(ones)
    lb.append(n_pick)
    ub.append(n_pick)
    for g, q in quota.items():
        # Every quota is enforced. Validation guarantees a positive
        # quota always has candidates; nothing is skipped.
        row = (groups == g).astype(float)
        A_rows.append(row)
        lb.append(q)
        ub.append(n_pick)
    return {
        "c": c,
        "A": np.vstack(A_rows),
        "lb": np.array(lb, dtype=float),
        "ub": np.array(ub, dtype=float),
        "n": n,
    }


def _solve_milp_problem(problem: dict, budget: float, n_pick: int):
    """Solve a built problem at one wage budget.

    Returns (selection mask, solver result). The result carries the
    solver statistics (status, mip gap, node count, dual bound) for
    callers that profile the sweep.
    """
    ub = problem["ub"].copy()
    ub[0] = budget
    n = problem["n"]
    res = milp(
        problem["c"],
        constraints=LinearConstraint(problem["A"], problem["lb"], ub),
        integrality=np.ones(n),
        bounds=Bounds(np.zeros(n), np.ones(n)),
    )
    if not res.success:
        raise InfeasibleError(
            InfeasibleError.MILP_INFEASIBLE,
            f"{res.message} (budget={budget}, squad_size={n_pick})",
        )
    return (res.x > 0.5).astype(bool), res


def _solver_stats(res) -> dict:
    return {
        "status": int(res.status),
        "mip_gap": None if res.mip_gap is None else float(res.mip_gap),
        "mip_node_count": (
            None if res.mip_node_count is None else int(res.mip_node_count)
        ),
        "mip_dual_bound": (
            None if res.mip_dual_bound is None else float(-res.mip_dual_bound)
        ),
        "objective": float(-res.fun),
    }


def _milp_select(
    mu: np.ndarray,
    wage: np.ndarray,
    groups: np.ndarray,
    budget: float,
    n_pick: int,
    quota: dict[str, int],
    gamma: float,
    idio_var: np.ndarray,
    kappa: float = 0.0,
    uncertainty: np.ndarray | None = None,
    player_ids=None,
    value_name: str = "vaep_per90",
) -> np.ndarray:
    n_pick, quota = _validate_inputs(
        mu, wage, groups, budget, n_pick, quota, idio_var,
        uncertainty=uncertainty, gamma=gamma, kappa=kappa,
        player_ids=player_ids, value_name=value_name,
    )
    problem = _build_milp_problem(
        mu, wage, groups, n_pick, quota, gamma, idio_var,
        kappa=kappa, uncertainty=uncertainty,
    )
    sel, _res = _solve_milp_problem(problem, budget, n_pick)
    return sel


def select_squad(
    ratings: pd.DataFrame,
    budget: float,
    squad_size: int = SQUAD_SIZE,
    quota: dict[str, int] | None = None,
    gamma: float = 0.0,
    idio_var: pd.Series | None = None,
    value_col: str = "vaep_per90",
    kappa: float = 0.0,
    uncertainty: pd.Series | None = None,
) -> pd.DataFrame:
    """Optimal squad under a wage budget. Returns selected rows.

    Maximizes the summed ``value_col``. The default (``vaep_per90``) is the
    per-90 rate objective used by the efficient frontier. The backtest
    (FC3) passes an exposure-weighted column so selection and evaluation
    share one objective: expected total VAEP.

    ``kappa`` applies the lower-confidence-bound objective: each
    player's value is reduced by ``kappa`` times their uncertainty
    (see ``effc.ratings.covariance.estimate_player_uncertainty``).
    ``kappa = 0`` recovers the nominal squad exactly. Uncertainty is a
    Series indexed by player_id; players missing from it raise, they
    are never silently treated as certain.

    ``quota=None`` uses the default positional minimums; an explicit
    empty dict means no minimums at all. Impossible inputs raise
    before any solve: negative or infinite wages, infinite ratings,
    variances or uncertainties, a NaN, infinite or negative budget,
    negative or non-finite gamma/kappa, fractional counts, and
    missing or duplicate player ids when the frame carries them.
    Zero wages and negative ratings are real and stay selectable.
    """
    quota = POS_QUOTA if quota is None else quota
    _validate_player_ids(ratings)
    mu = ratings[value_col].to_numpy(dtype=float)
    wage = ratings["wage_eur"].to_numpy()
    groups = ratings["pos_group"].to_numpy()
    iv = (
        idio_var.reindex(ratings["player_id"]).to_numpy()
        if idio_var is not None
        else np.zeros(len(mu))
    )
    unc = (
        uncertainty.reindex(ratings["player_id"]).to_numpy(dtype=float)
        if uncertainty is not None
        else None
    )
    sel = _milp_select(
        mu, wage, groups, budget, squad_size, quota, gamma, iv,
        kappa=kappa, uncertainty=unc,
        player_ids=(
            ratings["player_id"] if "player_id" in ratings.columns else None
        ),
        value_name=value_col,
    )
    return ratings[sel].copy()


@contextmanager
def _budget_stage(profile_records, budget):
    """Profile one frontier budget only when records were requested.

    With no records list this is a no-op handle, so the default
    frontier path pays no profiling cost and changes no behavior.
    """
    if profile_records is None:
        class _Noop:
            def set_solver_stats(self, stats):
                pass

            def set_metadata(self, **items):
                pass

        yield _Noop()
        return
    with stage_timer("frontier_budget", profile_records) as handle:
        handle.set_metadata(budget=float(budget))
        yield handle


def _frontier_row(squad, budget, kappa, uncertainty) -> dict:
    mu = squad["vaep_per90"].to_numpy(dtype=float)
    unc = (
        uncertainty.reindex(squad["player_id"]).to_numpy(dtype=float)
        if uncertainty is not None
        else np.zeros(len(mu))
    )
    return {
        "budget": budget,
        "exp_vaep_per90": squad["vaep_per90"].sum(),
        "wage_bill": squad["wage_eur"].sum(),
        "n_players": len(squad),
        "kappa": float(kappa),
        "lcb_value": float((mu - kappa * unc).sum()),
    }


def efficient_frontier(
    ratings: pd.DataFrame,
    budgets: np.ndarray,
    gamma: float = 0.0,
    idio_var: pd.Series | None = None,
    squad_size: int = SQUAD_SIZE,
    kappa: float = 0.0,
    uncertainty: pd.Series | None = None,
    quota: dict[str, int] | None = None,
    reuse_coefficients: bool = False,
    profile_records: list | None = None,
) -> pd.DataFrame:
    """Max expected squad VAEP/90 at each wage budget.

    Finite budgets with no feasible squad are skipped, negative
    budgets included; a NaN or infinite budget is corrupt input and
    raises before any solve, on both paths. ``quota=None`` uses the
    default positional minimums and an explicit empty dict means no
    minimums. By default each budget goes through ``select_squad``,
    which validates inputs and rebuilds the MILP coefficients every
    time. With ``reuse_coefficients=True`` (opt-in, Stage 3 U14)
    inputs are validated once, the coefficient matrices are built
    once, and each budget re-solves with only the wage bound
    changed; the selections and frontier values are identical to
    the default path. ``profile_records``, when a list is given,
    collects one stage record per budget attempt (see
    ``effc.analysis.profiling.stage_timer``); solver statistics are
    attached on the reuse path, where the solver result is in hand.
    """
    budgets = list(budgets)
    for b in budgets:
        _validate_budget(b, allow_negative=True)
    if budgets:
        _validate_scalar(gamma, "gamma")
        _validate_scalar(kappa, "kappa")
    rows = []
    if reuse_coefficients and budgets:
        quota = POS_QUOTA if quota is None else quota
        _validate_player_ids(ratings)
        mu = ratings["vaep_per90"].to_numpy(dtype=float)
        wage = ratings["wage_eur"].to_numpy()
        groups = ratings["pos_group"].to_numpy()
        iv = (
            idio_var.reindex(ratings["player_id"]).to_numpy()
            if idio_var is not None
            else np.zeros(len(mu))
        )
        unc = (
            uncertainty.reindex(ratings["player_id"]).to_numpy(dtype=float)
            if uncertainty is not None
            else None
        )
        squad_size, quota = _validate_inputs(
            mu, wage, groups, max(float(budgets[0]), 0.0), squad_size,
            quota, iv, uncertainty=unc, gamma=gamma, kappa=kappa,
            player_ids=(
                ratings["player_id"]
                if "player_id" in ratings.columns else None
            ),
        )
        problem = _build_milp_problem(
            mu, wage, groups, squad_size, quota, gamma, iv,
            kappa=kappa, uncertainty=unc,
        )
        for b in budgets:
            try:
                with _budget_stage(profile_records, b) as handle:
                    if float(b) < 0:
                        continue
                    sel, res = _solve_milp_problem(
                        problem, float(b), squad_size
                    )
                    handle.set_solver_stats(_solver_stats(res))
            except RuntimeError:
                continue
            squad = ratings[sel].copy()
            rows.append(_frontier_row(squad, b, kappa, uncertainty))
        return pd.DataFrame(rows)
    for b in budgets:
        try:
            with _budget_stage(profile_records, b) as handle:
                # A negative budget fits no squad and is skipped, but
                # the inputs still validate exactly as on the reuse
                # path: solve at zero and discard the result.
                squad = select_squad(
                    ratings, max(float(b), 0.0), squad_size, quota,
                    gamma=gamma, idio_var=idio_var, kappa=kappa,
                    uncertainty=uncertainty,
                )
                if float(b) < 0:
                    continue
        except RuntimeError:
            continue
        rows.append(_frontier_row(squad, b, kappa, uncertainty))
    return pd.DataFrame(rows)


def select_xi(
    ratings: pd.DataFrame, formation: str = "4-3-3", gamma: float = 0.0,
    idio_var: pd.Series | None = None,
    kappa: float = 0.0,
    uncertainty: pd.Series | None = None,
) -> pd.DataFrame:
    """Best XI for a formation: exact position counts, max expected VAEP.

    An unknown formation raises a clear ValueError, and impossible
    inputs fail closed exactly as in select_squad: finite ratings,
    finite nonnegative variances and uncertainties, finite
    nonnegative gamma/kappa, and unique player ids when present.
    """
    if formation not in FORMATIONS:
        raise ValueError(f"unknown formation: {formation}")
    quota = FORMATIONS[formation]
    _validate_scalar(gamma, "gamma")
    _validate_scalar(kappa, "kappa")
    _validate_player_ids(ratings)
    mu = ratings["vaep_per90"].to_numpy(dtype=float)
    groups = ratings["pos_group"].to_numpy()
    iv = (
        idio_var.reindex(ratings["player_id"]).to_numpy(dtype=float)
        if idio_var is not None
        else np.zeros(len(mu))
    )
    unc = (
        uncertainty.reindex(ratings["player_id"]).to_numpy(dtype=float)
        if uncertainty is not None
        else np.zeros(len(mu))
    )
    n = len(mu)
    _validate_array(mu, "vaep_per90")
    _validate_array(
        iv, "idio_var",
        nonnegative_detail=(
            "negative idio_var: variances cannot be negative"
        ),
    )
    if uncertainty is not None:
        _validate_array(
            unc, "uncertainty",
            nonnegative_detail=(
                "negative uncertainty: standard errors cannot be negative"
            ),
        )
    for g, q in quota.items():
        if q > 0 and int((groups == g).sum()) == 0:
            raise InfeasibleError(
                InfeasibleError.EMPTY_GROUP,
                f"formation needs {q} {g} but the pool has no {g} players",
            )
    c = -(mu - gamma * iv - kappa * unc)
    A_rows, lb, ub = [], [], []
    for g, q in quota.items():
        A_rows.append((groups == g).astype(float))
        lb.append(q)
        ub.append(q)
    A = np.vstack(A_rows)
    res = milp(
        c,
        constraints=LinearConstraint(A, np.array(lb), np.array(ub)),
        integrality=np.ones(n),
        bounds=Bounds(np.zeros(n), np.ones(n)),
    )
    if not res.success:
        raise InfeasibleError(InfeasibleError.MILP_INFEASIBLE, f"XI: {res.message}")
    return ratings[res.x > 0.5].copy()


def _rotation_roles(formation):
    """Expand a formation into named role slots.

    ``formation`` is a key of FORMATIONS or a dict mapping position
    group to role count. Returns a list of (role, group) pairs, one
    per XI slot, in group order. Roles in the same group are
    interchangeable slots; the names only exist so a player can hold
    at most one of them in a scenario.
    """
    if isinstance(formation, str):
        if formation not in FORMATIONS:
            raise ValueError(f"unknown formation: {formation}")
        counts = FORMATIONS[formation]
    else:
        counts = dict(formation)
    roles = []
    for group, count in counts.items():
        count = _count(count, f"role count for {group}")
        roles.extend((f"{group}{k + 1}", group) for k in range(count))
    if not roles:
        raise ValueError("formation has no roles")
    return roles


def plan_rotation(
    ratings: pd.DataFrame,
    formation: str | dict[str, int] = "4-3-3",
    n_scenarios: int = 1,
    availability: pd.Series | dict | None = None,
    reserve_weight: float = 0.1,
    gamma: float = 0.0,
    idio_var: pd.Series | None = None,
    value_col: str = "vaep_per90",
    minutes_per_match: int = 90,
) -> dict:
    """Rotation-aware tactical squad: who plays which role, each match.

    A scenario is one match. For every scenario the plan names a
    starter for each role of the formation and one reserve per
    position group: the best non-starting player in that group. A
    player holds at most one role per scenario, so nobody is credited
    with two jobs at once, and a reserve never starts in the scenario
    it covers.

    Minutes are whole matches: a starter plays ``minutes_per_match``
    in that scenario. Total XI minutes are therefore conserved
    exactly at ``len(roles) * minutes_per_match * n_scenarios``.
    ``availability`` caps a player's total minutes across the plan
    (a Series or dict keyed by player_id); a player with fewer than
    one match of availability can still be a reserve, never a starter.

    The objective maximizes summed starter value plus
    ``reserve_weight`` times summed reserve value, where value is
    ``value_col`` minus ``gamma`` times idiosyncratic variance, the
    same adjusted value select_squad and select_xi use. Chemistry
    effects are deliberately out: no measured chemistry term exists.

    Returns a dict with the assignments and reserves DataFrames,
    per-player minutes, totals, the maximized objective, and the
    solver's mip gap and dual bound (the dual bound restated on the
    maximization scale, so it bounds the objective from above).
    """
    n_scenarios = _count(n_scenarios, "n_scenarios")
    if n_scenarios < 1:
        raise ValueError(f"n_scenarios must be positive, got {n_scenarios}")
    reserve_weight = _validate_scalar(reserve_weight, "reserve_weight")
    _validate_scalar(gamma, "gamma")
    minutes_per_match = _count(minutes_per_match, "minutes_per_match")
    if minutes_per_match <= 0:
        raise ValueError(f"minutes_per_match must be positive, got {minutes_per_match}")
    if "player_id" not in ratings.columns:
        raise ValueError("plan_rotation needs a player_id column")
    _validate_player_ids(ratings)
    roles = _rotation_roles(formation)
    n_roles = len(roles)
    role_groups = [g for _, g in roles]
    groups = list(dict.fromkeys(role_groups))
    group_index = {g: k for k, g in enumerate(groups)}
    n_groups = len(groups)

    mu = ratings[value_col].to_numpy(dtype=float)
    _validate_array(mu, value_col)
    player_groups = ratings["pos_group"].to_numpy()
    player_ids = ratings["player_id"].to_numpy()
    n = len(mu)
    iv = (
        idio_var.reindex(ratings["player_id"]).to_numpy(dtype=float)
        if idio_var is not None
        else np.zeros(n)
    )
    _validate_array(
        iv, "idio_var",
        nonnegative_detail=(
            "negative idio_var: variances cannot be negative"
        ),
    )
    u = mu - gamma * iv

    avail = {}
    if availability is not None:
        if isinstance(availability, pd.Series) and (
            availability.index.duplicated().any()
        ):
            raise ValueError(
                "duplicate player_id values in availability"
            )
        items = availability.items() if hasattr(availability, "items") else availability
        for pid, minutes in dict(items).items():
            if pid not in set(player_ids.tolist()):
                raise ValueError(f"availability names unknown player_id {pid}")
            if not np.isfinite(float(minutes)):
                raise ValueError(
                    f"availability for player {pid} must be finite, "
                    f"got {minutes}"
                )
            if minutes < 0:
                raise ValueError(f"negative availability for player {pid}: {minutes}")
            avail[pid] = float(minutes)
    max_minutes = n_scenarios * minutes_per_match
    avail_minutes = np.array(
        [avail.get(pid, max_minutes) for pid in player_ids], dtype=float
    )
    avail_starts = np.floor(avail_minutes / minutes_per_match).astype(int)

    # A group needs one more eligible player than its role count, or
    # no reserve exists for it, and enough available starts to fill
    # its roles in every scenario.
    for g in groups:
        need = role_groups.count(g)
        eligible = np.where(player_groups == g)[0]
        if len(eligible) < need + 1:
            raise InfeasibleError(
                InfeasibleError.ROTATION_NO_RESERVE,
                f"{g} has {len(eligible)} players for {need} roles plus a reserve",
            )
        if int(avail_starts[eligible].sum()) < need * n_scenarios:
            raise InfeasibleError(
                InfeasibleError.ROTATION_AVAILABILITY,
                f"{g} has {int(avail_starts[eligible].sum())} available starts "
                f"for {need * n_scenarios} role slots",
            )

    # Variables: x[i, r, s] starter, z[i, g, s] designated reserve.
    n_x = n * n_roles * n_scenarios
    n_z = n * n_groups * n_scenarios

    def x_idx(i, r, s):
        return (i * n_roles + r) * n_scenarios + s

    def z_idx(i, gi, s):
        return n_x + (i * n_groups + gi) * n_scenarios + s

    c = np.zeros(n_x + n_z)
    lb = np.zeros(n_x + n_z)
    ub = np.zeros(n_x + n_z)
    for i in range(n):
        for r, (role, g) in enumerate(roles):
            for s in range(n_scenarios):
                j = x_idx(i, r, s)
                if player_groups[i] == g:
                    ub[j] = 1.0
                    c[j] = -u[i]
        for gi, g in enumerate(groups):
            for s in range(n_scenarios):
                j = z_idx(i, gi, s)
                if player_groups[i] == g:
                    ub[j] = 1.0
                    c[j] = -reserve_weight * u[i]

    row_idx, col_idx, data = [], [], []
    lb_rows, ub_rows = [], []
    n_rows = [0]

    def add_row(entries, lo, hi):
        r = n_rows[0]
        n_rows[0] += 1
        for j, coef in entries:
            row_idx.append(r)
            col_idx.append(j)
            data.append(coef)
        lb_rows.append(lo)
        ub_rows.append(hi)

    # Each role filled exactly once per scenario.
    for r in range(n_roles):
        for s in range(n_scenarios):
            add_row([(x_idx(i, r, s), 1.0) for i in range(n)], 1.0, 1.0)
    # Each player at most one role per scenario.
    for i in range(n):
        for s in range(n_scenarios):
            add_row([(x_idx(i, r, s), 1.0) for r in range(n_roles)], 0.0, 1.0)
    # One designated reserve per group per scenario.
    for gi in range(n_groups):
        for s in range(n_scenarios):
            add_row([(z_idx(i, gi, s), 1.0) for i in range(n)], 1.0, 1.0)
    # A reserve does not start in the scenario it covers.
    for gi, g in enumerate(groups):
        group_roles = [r for r, (_, rg) in enumerate(roles) if rg == g]
        for i in np.where(player_groups == g)[0]:
            for s in range(n_scenarios):
                entries = [(z_idx(i, gi, s), 1.0)]
                entries += [(x_idx(i, r, s), 1.0) for r in group_roles]
                add_row(entries, 0.0, 1.0)
    # Availability: minutes played stay within the cap.
    for i in range(n):
        entries = [
            (x_idx(i, r, s), float(minutes_per_match))
            for r in range(n_roles)
            for s in range(n_scenarios)
        ]
        add_row(entries, 0.0, float(avail_minutes[i]))

    from scipy.sparse import coo_matrix

    A = coo_matrix(
        (data, (row_idx, col_idx)), shape=(n_rows[0], n_x + n_z)
    ).tocsc()
    res = milp(
        c,
        constraints=LinearConstraint(A, np.array(lb_rows), np.array(ub_rows)),
        integrality=np.ones(n_x + n_z),
        bounds=Bounds(lb, ub),
    )
    if not res.success:
        raise InfeasibleError(
            InfeasibleError.MILP_INFEASIBLE,
            f"rotation: {res.message} (formation={formation}, "
            f"scenarios={n_scenarios})",
        )
    x = (res.x[:n_x] > 0.5).reshape(n, n_roles, n_scenarios)
    z = (res.x[n_x:] > 0.5).reshape(n, n_groups, n_scenarios)

    assignments = []
    for s in range(n_scenarios):
        for r, (role, g) in enumerate(roles):
            starters = np.where(x[:, r, s])[0]
            i = int(starters[0])
            assignments.append(
                {
                    "scenario": s + 1,
                    "role": role,
                    "pos_group": g,
                    "player_id": player_ids[i],
                    "minutes": minutes_per_match,
                    "value": float(mu[i]),
                }
            )
    reserves = []
    for s in range(n_scenarios):
        for gi, g in enumerate(groups):
            picked = np.where(z[:, gi, s])[0]
            i = int(picked[0])
            reserves.append(
                {
                    "scenario": s + 1,
                    "pos_group": g,
                    "player_id": player_ids[i],
                    "value": float(mu[i]),
                }
            )
    assignments_df = pd.DataFrame(assignments)
    reserves_df = pd.DataFrame(reserves)
    starts = x.sum(axis=(1, 2)).astype(int)
    player_minutes = pd.Series(
        starts * minutes_per_match, index=pd.Index(player_ids, name="player_id"),
        name="minutes",
    )
    total_value = float(assignments_df["value"].sum())
    reserve_value = float(reserve_weight * reserves_df["value"].sum())
    objective = float(-res.fun)
    mip_gap = getattr(res, "mip_gap", None)
    dual = getattr(res, "mip_dual_bound", None)
    return {
        "assignments": assignments_df,
        "reserves": reserves_df,
        "player_minutes": player_minutes,
        "total_minutes": int(n_roles * minutes_per_match * n_scenarios),
        "total_value": total_value,
        "reserve_value": reserve_value,
        "objective": objective,
        "mip_gap": None if mip_gap is None else float(mip_gap),
        "mip_dual_bound": None if dual is None else float(-dual),
        "formation": formation,
        "n_scenarios": n_scenarios,
        "minutes_per_match": minutes_per_match,
        "reserve_weight": float(reserve_weight),
        "solver_status": int(res.status),
        "solver_message": str(res.message),
    }


def validate_rotation_plan(
    plan: dict,
    ratings: pd.DataFrame,
    formation: str | dict[str, int] = "4-3-3",
    n_scenarios: int | None = None,
    availability: pd.Series | dict | None = None,
    minutes_per_match: int = 90,
) -> list[str]:
    """Check a rotation plan against the FC5 acceptance conditions.

    Returns a list of violation strings; empty means the plan is
    valid: every role filled once per scenario, no player in two
    roles in one scenario, reserves never starting in the scenario
    they cover, total XI minutes conserved, and availability limits
    respected.
    """
    violations = []
    roles = _rotation_roles(formation)
    n_scenarios = n_scenarios if n_scenarios is not None else plan["n_scenarios"]
    expected_minutes = len(roles) * minutes_per_match * n_scenarios
    if plan["total_minutes"] != expected_minutes:
        violations.append(
            f"total minutes {plan['total_minutes']} != {expected_minutes}"
        )
    assignments = plan["assignments"]
    reserves = plan["reserves"]
    group_of = dict(zip(ratings["player_id"], ratings["pos_group"]))
    for s in range(1, n_scenarios + 1):
        block = assignments[assignments["scenario"] == s]
        if len(block) != len(roles):
            violations.append(f"scenario {s} has {len(block)} starters, not {len(roles)}")
        if not block["player_id"].is_unique:
            violations.append(f"scenario {s} assigns a player to two roles")
        for _, row in block.iterrows():
            role_group = dict(roles)[row["role"]]
            if group_of.get(row["player_id"]) != role_group:
                violations.append(
                    f"scenario {s} role {row['role']} filled by a "
                    f"{group_of.get(row['player_id'])} player"
                )
        starters = set(block["player_id"])
        for _, res in reserves[reserves["scenario"] == s].iterrows():
            if res["player_id"] in starters:
                violations.append(
                    f"scenario {s} reserve {res['player_id']} also starts"
                )
            if group_of.get(res["player_id"]) != res["pos_group"]:
                violations.append(
                    f"scenario {s} reserve {res['player_id']} is not "
                    f"a {res['pos_group']}"
                )
    if int(assignments["minutes"].sum()) != expected_minutes:
        violations.append("assigned minutes do not sum to the conserved total")
    if availability is not None:
        items = availability.items() if hasattr(availability, "items") else availability
        for pid, cap in dict(items).items():
            played = int(plan["player_minutes"].get(pid, 0))
            if played > cap + 1e-9:
                violations.append(
                    f"player {pid} plays {played} minutes, over the {cap} cap"
                )
    return violations


def squad_risk(selection: pd.DataFrame, Sigma: pd.DataFrame) -> float:
    """Ex-post squad risk from the full factor covariance: sqrt(w' Sigma w)
    with equal weights over selected players."""
    ids = selection["player_id"].to_numpy()
    ids = [i for i in ids if i in Sigma.index]
    if not ids:
        return float("nan")
    w = np.ones(len(ids)) / len(ids)
    S = Sigma.loc[ids, ids].to_numpy()
    return float(np.sqrt(w @ S @ w))


def describe_lcb_objective(kappa: float) -> dict:
    """Name the lower-confidence-bound objective the MILP optimizes.

    The MILP maximizes summed (value minus kappa times per-player
    uncertainty), where uncertainty is the standard error of the
    player's VAEP/90 estimated from prior real-match panels only.
    kappa = 0 is the nominal objective. Callers record this dict
    alongside results so a reader never mistakes the LCB penalty for
    a covariance objective or for the gamma variance penalty.
    """
    _validate_scalar(kappa, "kappa")
    return {
        "objective": (
            "maximize summed lower confidence bound (value minus "
            "kappa times per-player uncertainty); uncertainty is the "
            "standard error of VAEP/90 from prior real-match panels"
        ),
        "risk_term": "linear_uncertainty_penalty",
        "full_covariance": "ex_post_squad_risk",
        "kappa": float(kappa),
    }


def describe_risk_objective(gamma: float) -> dict:
    """Name the risk objective the MILP optimizes, in plain terms.

    The MILP maximizes summed value minus gamma times summed
    idiosyncratic variance (a linear penalty, so the problem stays a
    MILP). Full factor covariance is not optimized; it is reported
    ex post by squad_risk. Callers record this dict alongside results
    so a reader never mistakes the penalty for a covariance objective.
    """
    _validate_scalar(gamma, "gamma")
    return {
        "objective": (
            "maximize summed value minus gamma times summed "
            "idiosyncratic variance (linear penalty); full factor "
            "covariance reported ex post via squad_risk"
        ),
        "risk_term": "linear_idio_var_penalty",
        "full_covariance": "ex_post_squad_risk",
        "gamma": float(gamma),
    }


def build_wage_scenarios(ratings: pd.DataFrame) -> dict[str, pd.Series]:
    """Predeclared wage scenarios, as wage series indexed by player_id.

    base: point wages. high: every wage at its interval high. fuzzy_high:
    only fuzzy matches at their high, the rest at point wages. proxy_high:
    only proxy wages at their high, the rest at point wages. A roster
    that fits base but not high is exposed to wage uncertainty, not
    feasible under stress.
    """
    for col in ("wage_eur", "wage_low", "wage_high", "match_type"):
        if col not in ratings.columns:
            raise ValueError(f"build_wage_scenarios needs a {col} column")
    if "player_id" not in ratings.columns:
        raise ValueError("build_wage_scenarios needs a player_id column")
    _validate_player_ids(ratings)
    by_id = ratings.set_index("player_id")
    base = by_id["wage_eur"]
    high = by_id["wage_high"]
    fuzzy_high = base.where(by_id["match_type"] != "fuzzy", high)
    proxy_high = base.where(by_id["match_type"] != "proxy", high)
    return {
        "base": base,
        "high": high,
        "fuzzy_high": fuzzy_high,
        "proxy_high": proxy_high,
    }


def check_roster_feasibility(
    selection: pd.DataFrame,
    budget: float,
    scenarios: dict[str, pd.Series],
    quota: dict[str, int] | None = None,
) -> dict[str, dict]:
    """Check a selected roster against every predeclared wage scenario.

    Returns, per scenario, the wage bill, whether it fits the budget,
    whether every positional minimum is met, and whether the roster is
    feasible overall (both conditions). Selection rows need player_id
    and pos_group; scenario series are indexed by player_id.

    ``quota=None`` uses the default positional minimums and an
    explicit empty dict means no minimums. A selected player with
    no wage in a scenario raises: a missing wage is unknown, never
    a free signing that makes a roster look feasible under stress.
    Duplicate selection ids and negative, NaN or infinite scenario
    wages or budgets raise the same way.
    """
    quota = POS_QUOTA if quota is None else quota
    quota = {g: _count(q, f"quota for {g}") for g, q in quota.items()}
    _validate_budget(budget)
    _validate_player_ids(selection)
    ids = selection["player_id"].to_numpy()
    counts = selection["pos_group"].value_counts().to_dict()
    meets_quotas = all(counts.get(g, 0) >= q for g, q in quota.items())
    report = {}
    for name, wages in scenarios.items():
        if wages.index.duplicated().any():
            raise ValueError(
                f"scenario {name} has duplicate player_id values"
            )
        scenario_wages = wages.reindex(ids)
        if scenario_wages.isna().any():
            missing = ids[int(np.argmax(scenario_wages.isna().to_numpy()))]
            raise ValueError(
                f"scenario {name} is missing a wage for player_id "
                f"{missing}: a missing wage cannot count as zero"
            )
        _validate_array(
            scenario_wages.to_numpy(dtype=float), "wage_eur",
            nonnegative_detail=(
                "negative wage_eur: wages cannot be negative"
            ),
        )
        bill = float(scenario_wages.sum())
        within = bill <= budget + 1e-6
        report[name] = {
            "wage_bill": bill,
            "within_budget": bool(within),
            "meets_quotas": bool(meets_quotas),
            "feasible": bool(within and meets_quotas),
        }
    return report
