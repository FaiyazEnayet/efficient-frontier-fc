"""Joint squad and starting-XI selection (Stage 3 U11 part 1).

The shipped selection is two-stage: ``select_squad`` maximizes the
summed rating of the whole roster, then ``select_xi`` picks the
formation counts out of that roster. A roster player who cannot enter
the formation still contributes his full rating to the roster
objective, and the roster stage never sees who will actually play.

This module adds the joint alternative alongside the baseline, which
is retained unchanged. One MILP chooses the roster (binary ``x_i``)
and the starting role (binary ``z_i``) together:

    maximize  sum_i rating_i * (starter_exposure_i * z_i
                                + bench_exposure_i * (x_i - z_i))

subject to an exact squad size, exact formation counts per position
group, positional roster minimums (the same minimum semantics as
``select_squad``), a minimum bench count per position group, the wage
budget, and ``z_i <= x_i`` for every player, so nobody starts from
outside the roster.

The coefficients are interpretable by construction. A rating is a
per-90 value; an exposure is the projected share of a match the player
plays in that role, so rating times exposure is projected value per
match in that role. Exposures are explicit inputs: the caller supplies
them from past data only (for example a player's past minutes share
when starting and when named on the bench). This module estimates no
exposure itself and invents none; part 1 is the source contract, the
baseline capture, the fixture and the independent oracle, with no
performance claim. Estimating exposure from past panels and comparing
joint against two-stage selection on real pools is part 2, and the
parent U11 item stays open until then.

Chemistry, substitution order and multi-match rotation are not modeled
here. ``plan_rotation`` already covers scenario rotation; this module
answers the narrower question of which roster and which XI to name
together for one formation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from effc.portfolio.portfolio import (
    FORMATIONS,
    POS_QUOTA,
    SQUAD_SIZE,
    InfeasibleError,
    select_squad,
    select_xi,
)

DEFAULT_STARTER_EXPOSURE = 1.0
DEFAULT_BENCH_EXPOSURE = 0.25


def _formation_counts(formation):
    """Formation as a dict of exact counts per position group."""
    if isinstance(formation, str):
        if formation not in FORMATIONS:
            raise ValueError(f"unknown formation: {formation}")
        return dict(FORMATIONS[formation])
    counts = {}
    for group, count in dict(formation).items():
        counts[group] = _count(count, f"formation count for {group}")
    if not counts or sum(counts.values()) <= 0:
        raise ValueError("formation has no starting roles")
    return counts


def _count(value, label):
    if isinstance(value, bool) or int(value) != value:
        raise ValueError(f"{label} must be a whole number, got {value}")
    value = int(value)
    if value < 0:
        raise ValueError(f"{label} must be nonnegative, got {value}")
    return value


def _group_counts(values, label, formation):
    counts = {}
    for group, count in dict(values).items():
        if group not in formation:
            raise ValueError(
                f"{label} names position group {group}, which is not "
                f"in the formation {sorted(formation)}"
            )
        counts[group] = _count(count, f"{label} for {group}")
    return counts


def _exposure_array(exposure, player_ids, label):
    """Exposure as a per-player array, from a scalar, Series or dict.

    A Series or dict is keyed by player_id and must cover every player
    in the pool; a missing player raises rather than silently taking a
    default, because an invented exposure would move the selection.
    """
    if isinstance(exposure, pd.Series):
        values = exposure.reindex(player_ids).to_numpy(dtype=float)
    elif isinstance(exposure, dict):
        missing = [pid for pid in player_ids if pid not in exposure]
        if missing:
            raise ValueError(
                f"{label} is missing player_id {missing[0]}: per-player "
                "exposure must cover the whole pool"
            )
        values = np.array([exposure[pid] for pid in player_ids], dtype=float)
    else:
        values = np.full(len(player_ids), float(exposure), dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{label} must be finite for every player")
    if (values < 0).any() or (values > 1).any():
        raise ValueError(
            f"{label} is a projected share of a match and must lie in "
            "[0, 1] for every player"
        )
    return values


def _prepare(ratings, budget, formation, squad_size, quota, bench_minimum,
             starter_exposure, bench_exposure, value_col):
    """Validate every input and return the arrays both selectors share.

    Fails closed: unknown position groups, inconsistent quotas,
    non-finite or negative wages, a non-finite budget and exposures
    outside [0, 1] or with bench above starter all raise before any
    solver runs. Ratings may be negative; a per-90 value below zero is
    a real measurement, not bad input.
    """
    for col in ("player_id", "pos_group", "wage_eur", value_col):
        if col not in ratings.columns:
            raise ValueError(f"ratings needs a {col} column")
    if ratings["player_id"].duplicated().any():
        raise ValueError("ratings has duplicate player_id values")
    counts = _formation_counts(formation)
    squad_size = _count(squad_size, "squad size")
    if squad_size <= 0:
        raise ValueError(f"squad size must be positive, got {squad_size}")
    quota = _group_counts(
        POS_QUOTA if quota is None else quota, "quota", counts
    )
    if bench_minimum is None:
        bench = {g: 1 for g, q in counts.items() if q > 0}
    else:
        bench = _group_counts(bench_minimum, "bench minimum", counts)
    for group in counts:
        quota.setdefault(group, 0)
        bench.setdefault(group, 0)

    player_ids = ratings["player_id"].to_numpy()
    groups = ratings["pos_group"].to_numpy()
    unknown = sorted(set(groups) - set(counts))
    if unknown:
        raise ValueError(
            f"pool has position group {unknown[0]}, which is not in "
            f"the formation {sorted(counts)}: name it in the formation "
            "(a zero count benches the whole group) or drop those rows"
        )
    rating = ratings[value_col].to_numpy(dtype=float)
    wage = ratings["wage_eur"].to_numpy(dtype=float)
    if not np.isfinite(rating).all():
        raise ValueError(
            f"NaN or infinite {value_col}: cannot optimize on missing values"
        )
    if not np.isfinite(wage).all():
        raise ValueError("NaN or infinite wage_eur: cannot optimize on "
                         "missing values")
    if (wage < 0).any():
        raise ValueError("negative wage_eur: wages cannot be negative")
    budget = float(budget)
    if not np.isfinite(budget) or budget < 0:
        raise ValueError(f"budget must be finite and nonnegative, got {budget}")

    starter_exp = _exposure_array(starter_exposure, player_ids,
                                  "starter_exposure")
    bench_exp = _exposure_array(bench_exposure, player_ids, "bench_exposure")
    if (bench_exp > starter_exp).any():
        bad = player_ids[int(np.argmax(bench_exp > starter_exp))]
        raise ValueError(
            f"bench exposure exceeds starter exposure for player_id "
            f"{bad}: a bench role cannot project more minutes than a "
            "starting role for the same player"
        )

    xi_size = sum(counts.values())
    if xi_size > squad_size:
        raise InfeasibleError(
            InfeasibleError.QUOTAS_EXCEED_SQUAD,
            f"formation needs {xi_size} starters but squad size is "
            f"{squad_size}",
        )
    roster_minimum = {
        g: max(quota[g], counts[g] + bench[g]) for g in counts
    }
    if sum(roster_minimum.values()) > squad_size:
        raise InfeasibleError(
            InfeasibleError.QUOTAS_EXCEED_SQUAD,
            f"formation, bench coverage and roster minimums need at "
            f"least {sum(roster_minimum.values())} roster places but "
            f"squad size is {squad_size}",
        )
    if squad_size > len(ratings):
        raise InfeasibleError(
            InfeasibleError.POOL_TOO_SMALL,
            f"need {squad_size} players from a pool of {len(ratings)}",
        )
    for group in counts:
        available = int((groups == group).sum())
        if available < roster_minimum[group]:
            raise InfeasibleError(
                InfeasibleError.EMPTY_GROUP
                if available == 0 else InfeasibleError.MILP_INFEASIBLE,
                f"{group} needs {roster_minimum[group]} roster players "
                f"({counts[group]} starters plus {bench[group]} bench, "
                f"roster minimum {quota[group]}) but the pool has "
                f"{available}",
            )
    return {
        "formation": counts,
        "squad_size": squad_size,
        "quota": quota,
        "bench_minimum": bench,
        "roster_minimum": roster_minimum,
        "budget": budget,
        "player_ids": player_ids,
        "groups": groups,
        "rating": rating,
        "wage": wage,
        "starter_exposure": starter_exp,
        "bench_exposure": bench_exp,
        "value_col": value_col,
    }


def deployment_objective(rating, starter_exposure, bench_exposure,
                         is_starter):
    """Projected value per match of one roster player in his role."""
    exposure = starter_exposure if is_starter else bench_exposure
    return float(rating * exposure)


def evaluate_deployment(ratings, squad_ids, xi_ids,
                        starter_exposure=DEFAULT_STARTER_EXPOSURE,
                        bench_exposure=DEFAULT_BENCH_EXPOSURE,
                        value_col="vaep_per90"):
    """Score a named roster and XI under the joint deployment objective.

    This is the shared yardstick: the joint selection and the
    two-stage baseline are both scored here, so a comparison never
    mixes the roster-sum objective with the deployment objective.
    """
    squad_ids = list(squad_ids)
    xi_ids = list(xi_ids)
    if len(set(squad_ids)) != len(squad_ids):
        raise ValueError("squad_ids has duplicates")
    if len(set(xi_ids)) != len(xi_ids):
        raise ValueError("xi_ids has duplicates")
    outside = [pid for pid in xi_ids if pid not in set(squad_ids)]
    if outside:
        raise ValueError(
            f"starting player_id {outside[0]} is not in the squad: "
            "z_i <= x_i is part of the deployment contract"
        )
    by_id = ratings.set_index("player_id")
    unknown = [pid for pid in squad_ids if pid not in by_id.index]
    if unknown:
        raise ValueError(f"squad names unknown player_id {unknown[0]}")
    player_ids = ratings["player_id"].to_numpy()
    starter_exp = _exposure_array(starter_exposure, player_ids,
                                  "starter_exposure")
    bench_exp = _exposure_array(bench_exposure, player_ids, "bench_exposure")
    if (bench_exp > starter_exp).any():
        raise ValueError(
            "bench exposure exceeds starter exposure for a pool player"
        )
    exposure_of = {
        pid: (float(s), float(b))
        for pid, s, b in zip(player_ids, starter_exp, bench_exp)
    }
    starter_value = 0.0
    bench_value = 0.0
    for pid in squad_ids:
        rating = float(by_id.loc[pid, value_col])
        if not np.isfinite(rating):
            raise ValueError(f"NaN or infinite {value_col} for {pid}")
        s_exp, b_exp = exposure_of[pid]
        if pid in set(xi_ids):
            starter_value += deployment_objective(rating, s_exp, b_exp, True)
        else:
            bench_value += deployment_objective(rating, s_exp, b_exp, False)
    return {
        "objective": float(starter_value + bench_value),
        "starter_value": float(starter_value),
        "bench_value": float(bench_value),
        "roster_rating_sum": float(by_id.loc[squad_ids, value_col].sum()),
        "wage_bill": float(by_id.loc[squad_ids, "wage_eur"].sum()),
    }


def _result(ratings, prep, squad_mask, starter_mask, method, solver=None):
    squad = ratings[squad_mask].copy()
    starter_of = dict(zip(prep["player_ids"], starter_mask))
    squad["is_starter"] = [bool(starter_of[pid])
                           for pid in squad["player_id"]]
    exposure_of = {
        pid: (float(s), float(b))
        for pid, s, b in zip(prep["player_ids"], prep["starter_exposure"],
                             prep["bench_exposure"])
    }
    squad["exposure"] = [
        exposure_of[pid][0] if starter else exposure_of[pid][1]
        for pid, starter in zip(squad["player_id"], squad["is_starter"])
    ]
    squad["deployment_value"] = squad[prep["value_col"]] * squad["exposure"]
    xi = squad[squad["is_starter"]].copy()
    bench = squad[~squad["is_starter"]].copy()
    scored = evaluate_deployment(
        ratings, squad["player_id"].tolist(), xi["player_id"].tolist(),
        starter_exposure=dict(
            zip(prep["player_ids"], prep["starter_exposure"])),
        bench_exposure=dict(
            zip(prep["player_ids"], prep["bench_exposure"])),
        value_col=prep["value_col"],
    )
    result = {
        "method": method,
        "squad": squad,
        "xi": xi,
        "bench": bench,
        "formation": dict(prep["formation"]),
        "squad_size": prep["squad_size"],
        "quota": dict(prep["quota"]),
        "bench_minimum": dict(prep["bench_minimum"]),
        "budget": prep["budget"],
        **scored,
    }
    if solver is not None:
        result.update(solver)
    return result


def select_joint_squad(ratings, budget, formation="4-3-3",
                       squad_size=SQUAD_SIZE, quota=None,
                       bench_minimum=None,
                       starter_exposure=DEFAULT_STARTER_EXPOSURE,
                       bench_exposure=DEFAULT_BENCH_EXPOSURE,
                       value_col="vaep_per90"):
    """Choose the roster and the starting XI in one MILP.

    Maximizes projected deployment value per match: each starter
    contributes rating times starter exposure, each bench player rating
    times bench exposure. Exposures are projected shares of a match in
    [0, 1], supplied by the caller from past data (a scalar for the
    whole pool, or a Series or dict keyed by player_id covering the
    pool); bench exposure above starter exposure for a player raises.

    ``quota`` keeps the ``select_squad`` semantics: positional roster
    minimums, defaulting to ``POS_QUOTA``. ``bench_minimum`` is the
    minimum bench count per position group, defaulting to one cover
    player per group that fields a starter. The formation counts are
    exact, the squad size is exact, the wage bill stays within
    ``budget``, and ``z_i <= x_i`` holds for every player.

    Returns a dict with the squad, XI and bench frames (the squad
    carries ``is_starter``, ``exposure`` and ``deployment_value``
    columns), the objective split into starter and bench value, the
    roster rating sum for comparison with the two-stage objective, the
    wage bill, and the solver status, gap and dual bound on the
    maximization scale.
    """
    prep = _prepare(ratings, budget, formation, squad_size, quota,
                    bench_minimum, starter_exposure, bench_exposure,
                    value_col)
    n = len(ratings)
    groups = prep["groups"]
    # Variables are [x (roster), z (starter)]. The objective rewrites
    # rating * (bench_exp * x + (starter_exp - bench_exp) * z), which
    # is rating * starter_exp for a starter and rating * bench_exp for
    # a bench player, exactly as stated in the module contract.
    c = np.concatenate([
        -(prep["rating"] * prep["bench_exposure"]),
        -(prep["rating"]
          * (prep["starter_exposure"] - prep["bench_exposure"])),
    ])
    rows, lb, ub = [], [], []

    def add_row(x_part, z_part, lo, hi):
        rows.append(np.concatenate([x_part, z_part]))
        lb.append(lo)
        ub.append(hi)

    zeros = np.zeros(n)
    ones = np.ones(n)
    add_row(ones, zeros, prep["squad_size"], prep["squad_size"])
    add_row(prep["wage"], zeros, 0.0, prep["budget"])
    for group, count in prep["formation"].items():
        in_group = (groups == group).astype(float)
        add_row(zeros, in_group, count, count)
        add_row(in_group, zeros, prep["quota"][group], prep["squad_size"])
        # Bench coverage: roster minus starters in the group.
        add_row(in_group, -in_group, prep["bench_minimum"][group],
                prep["squad_size"])
    for i in range(n):
        z_minus_x = np.zeros(n)
        z_minus_x[i] = 1.0
        x_part = np.zeros(n)
        x_part[i] = -1.0
        add_row(x_part, z_minus_x, -1.0, 0.0)
    res = milp(
        c,
        constraints=LinearConstraint(
            np.vstack(rows), np.array(lb, dtype=float),
            np.array(ub, dtype=float),
        ),
        integrality=np.ones(2 * n),
        bounds=Bounds(np.zeros(2 * n), np.ones(2 * n)),
    )
    if not res.success:
        raise InfeasibleError(
            InfeasibleError.MILP_INFEASIBLE,
            f"joint selection: {res.message} (budget={prep['budget']}, "
            f"squad_size={prep['squad_size']}, "
            f"formation={prep['formation']})",
        )
    squad_mask = res.x[:n] > 0.5
    starter_mask = res.x[n:] > 0.5
    dual = getattr(res, "mip_dual_bound", None)
    gap = getattr(res, "mip_gap", None)
    return _result(
        ratings, prep, squad_mask, starter_mask, "joint",
        solver={
            "solver_status": int(res.status),
            "solver_message": str(res.message),
            "mip_gap": None if gap is None else float(gap),
            "mip_dual_bound": None if dual is None else float(-dual),
        },
    )


def two_stage_baseline(ratings, budget, formation="4-3-3",
                       squad_size=SQUAD_SIZE, quota=None,
                       bench_minimum=None,
                       starter_exposure=DEFAULT_STARTER_EXPOSURE,
                       bench_exposure=DEFAULT_BENCH_EXPOSURE,
                       value_col="vaep_per90"):
    """The retained baseline, scored under the deployment objective.

    Runs the shipped two-stage path: ``select_squad`` maximizes the
    summed roster rating under the budget, then ``select_xi`` picks the
    formation out of that roster (for a formation dict, the same exact
    formation counts are picked by rating, which is what ``select_xi``
    solves for a named formation).

    The roster minimums handed to ``select_squad`` are strengthened to
    formation plus bench coverage per group, so the baseline roster is
    feasible in the joint problem and the comparison is like for like:
    the joint optimum can then never score below this baseline on the
    same inputs, by optimality alone. Any gap on a given pool is a
    property of that pool and those exposures, not a general claim.
    """
    prep = _prepare(ratings, budget, formation, squad_size, quota,
                    bench_minimum, starter_exposure, bench_exposure,
                    value_col)
    squad = select_squad(
        ratings, prep["budget"], squad_size=prep["squad_size"],
        quota=prep["roster_minimum"], value_col=value_col,
    )
    if isinstance(formation, str) and value_col == "vaep_per90":
        # select_xi ranks by vaep_per90; a custom value column takes
        # the exact-count path below so both stages rank by one value.
        xi = select_xi(squad, formation)
        xi_ids = set(xi["player_id"])
    else:
        xi_ids = set()
        for group, count in prep["formation"].items():
            in_group = squad[squad["pos_group"] == group].sort_values(
                value_col, ascending=False, kind="mergesort")
            xi_ids.update(in_group["player_id"].head(count))
    squad_mask = ratings["player_id"].isin(squad["player_id"]).to_numpy()
    starter_mask = ratings["player_id"].isin(xi_ids).to_numpy()
    return _result(ratings, prep, squad_mask, starter_mask, "two_stage")


def compare_joint_vs_two_stage(ratings, budget, **kwargs):
    """Joint and two-stage selections on identical inputs, one yardstick.

    Returns both results, the objective difference (joint minus
    two-stage, nonnegative by optimality on these inputs) and the
    roster overlap. This is a measurement harness for part 2; a
    difference measured here describes the pool and exposures passed
    in and promotes nothing by itself.
    """
    joint = select_joint_squad(ratings, budget, **kwargs)
    baseline = two_stage_baseline(ratings, budget, **kwargs)
    joint_ids = set(joint["squad"]["player_id"])
    baseline_ids = set(baseline["squad"]["player_id"])
    return {
        "joint": joint,
        "two_stage": baseline,
        "objective_difference": float(
            joint["objective"] - baseline["objective"]),
        "roster_overlap": len(joint_ids & baseline_ids),
        "joint_only": sorted(joint_ids - baseline_ids),
        "two_stage_only": sorted(baseline_ids - joint_ids),
    }


def validate_joint_selection(result, ratings, budget, formation="4-3-3",
                             squad_size=SQUAD_SIZE, quota=None,
                             bench_minimum=None):
    """Check a joint or two-stage result against the contract.

    Returns a list of violation strings; empty means the roster and XI
    are feasible: exact squad size, exact formation counts, roster
    minimums, bench coverage, every starter inside the roster, no
    duplicates, and the wage bill within budget.
    """
    counts = _formation_counts(formation)
    quota = _group_counts(POS_QUOTA if quota is None else quota,
                          "quota", counts)
    if bench_minimum is None:
        bench = {g: 1 for g, q in counts.items() if q > 0}
    else:
        bench = _group_counts(bench_minimum, "bench minimum", counts)
    violations = []
    squad = result["squad"]
    xi = result["xi"]
    if len(squad) != squad_size:
        violations.append(f"squad has {len(squad)} players, not {squad_size}")
    if not squad["player_id"].is_unique:
        violations.append("squad has duplicate player_id values")
    if not xi["player_id"].is_unique:
        violations.append("XI has duplicate player_id values")
    outside = sorted(set(xi["player_id"]) - set(squad["player_id"]))
    if outside:
        violations.append(f"starter {outside[0]} is not in the squad")
    known = set(ratings["player_id"])
    unknown = sorted(set(squad["player_id"]) - known)
    if unknown:
        violations.append(f"squad names unknown player_id {unknown[0]}")
    squad_counts = squad["pos_group"].value_counts().to_dict()
    xi_counts = xi["pos_group"].value_counts().to_dict()
    for group, count in counts.items():
        if xi_counts.get(group, 0) != count:
            violations.append(
                f"XI fields {xi_counts.get(group, 0)} {group}, "
                f"formation needs {count}"
            )
        if squad_counts.get(group, 0) < quota.get(group, 0):
            violations.append(
                f"squad has {squad_counts.get(group, 0)} {group}, "
                f"roster minimum is {quota.get(group, 0)}"
            )
        bench_count = squad_counts.get(group, 0) - xi_counts.get(group, 0)
        if bench_count < bench.get(group, 0):
            violations.append(
                f"bench covers {group} with {bench_count} players, "
                f"minimum is {bench.get(group, 0)}"
            )
    wage_bill = float(squad["wage_eur"].sum())
    if wage_bill > float(budget) + 1e-6:
        violations.append(
            f"wage bill {wage_bill} exceeds budget {float(budget)}"
        )
    return violations


def describe_joint_objective(starter_exposure=DEFAULT_STARTER_EXPOSURE,
                             bench_exposure=DEFAULT_BENCH_EXPOSURE):
    """Name the joint objective and its coefficients, in plain terms.

    Callers record this dict alongside results so a reader can see that
    the objective is projected deployment value per match, that the
    exposures are caller-supplied projections from past data, and that
    no chemistry or rotation term is hidden inside it.
    """
    for label, value in (("starter_exposure", starter_exposure),
                         ("bench_exposure", bench_exposure)):
        if isinstance(value, (pd.Series, dict)):
            continue
        if not np.isfinite(float(value)) or not 0 <= float(value) <= 1:
            raise ValueError(f"{label} must lie in [0, 1], got {value}")
    return {
        "objective": (
            "maximize projected deployment value per match: summed "
            "rating times starter exposure over starters plus summed "
            "rating times bench exposure over bench players, choosing "
            "the roster and the starting XI in one MILP with every "
            "starter inside the roster"
        ),
        "coefficients": (
            "rating is per-90 value; exposure is the projected share "
            "of a match played in the role, supplied by the caller "
            "from past data only"
        ),
        "starter_exposure": (
            "per_player" if isinstance(starter_exposure, (pd.Series, dict))
            else float(starter_exposure)
        ),
        "bench_exposure": (
            "per_player" if isinstance(bench_exposure, (pd.Series, dict))
            else float(bench_exposure)
        ),
        "chemistry_term": "none",
        "rotation_term": "none; see plan_rotation for scenario rotation",
        "baseline": (
            "two-stage select_squad then select_xi, scored under the "
            "same deployment objective"
        ),
    }
