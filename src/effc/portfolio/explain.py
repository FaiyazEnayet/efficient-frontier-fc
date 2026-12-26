"""Explain a chosen squad: what binds, what each player is worth at
the margin, and how close the best rejected swap came.

The explanation is read-only with respect to selection. ``explain_squad``
solves the same objective ``select_squad`` solves (summed value minus
gamma times idiosyncratic variance minus kappa times uncertainty),
optionally under two extra constraint families the plain selector does
not carry: an exact formation and a per-club cap. It then reports on
that optimum; nothing in the reporting step can change the squad.

Marginal values are resolve-based, and are labeled as such. A MILP has
no usable dual prices for individual binary choices, so no dual is
reported or implied. Instead, each selected player's marginal value is
the objective loss when that player is forbidden and the whole problem
is re-solved under identical constraints. That is the exact cost of
losing the player, given that the rest of the squad may rearrange.

The best rejected swap is the best feasible one-for-one exchange of a
selected player for an unselected one, with its margin: how much
objective the chosen squad keeps over that swap. For an optimal squad
the margin is nonnegative; a margin of zero means an equally good
squad was available through that single swap.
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
    _count,
    _validate_inputs,
    _validate_player_ids,
    _validate_scalar,
)


def _plain(value):
    """A JSON-friendly scalar: numpy types become Python types."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def _formation_counts(formation):
    if isinstance(formation, str):
        if formation not in FORMATIONS:
            raise ValueError(f"unknown formation: {formation}")
        counts = dict(FORMATIONS[formation])
    else:
        counts = {
            g: _count(q, f"formation count for {g}")
            for g, q in dict(formation).items()
        }
    if not counts or sum(counts.values()) <= 0:
        raise ValueError("formation has no slots")
    return counts


def explain_squad(
    ratings: pd.DataFrame,
    budget: float,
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
) -> dict:
    """Solve for the optimal squad and explain why it is the choice.

    Constraints mirror ``select_squad``: wage ``budget``, ``squad_size``
    (default 23, or the formation total), positional minimums ``quota``
    (default the usual minimums; an explicit empty dict means none),
    and the gamma/kappa adjusted objective. Two optional constraint
    families can be added for the explanation solve: ``formation``
    (a FORMATIONS key or a position-group count dict, enforced exactly,
    with unlisted groups at zero) and ``max_per_club`` (a cap on
    selected players sharing the ``club_col`` value). ``formation`` and
    ``quota`` are alternatives; passing both raises.

    Returns a dict with the selected player ids, the objective and wage
    bill, every constraint with its slack and whether it binds, a
    resolve-based marginal value per selected player (None when no
    feasible squad exists without that player), the best rejected
    one-for-one swap with its margin (None when no feasible swap
    exists), and a plain-text summary. The input frame is not mutated
    and the explanation never changes the selected squad: with no
    formation or club cap, the selection is exactly ``select_squad``'s.
    """
    if formation is not None and quota is not None:
        raise ValueError(
            "pass formation or quota, not both: a formation already "
            "fixes the position counts exactly"
        )
    _validate_scalar(gamma, "gamma")
    _validate_scalar(kappa, "kappa")
    _validate_player_ids(ratings)
    if "player_id" not in ratings.columns:
        raise ValueError("explain_squad needs a player_id column")

    counts_exact = None
    if formation is not None:
        counts_exact = _formation_counts(formation)
        formation_size = sum(counts_exact.values())
        if squad_size is None:
            squad_size = formation_size
        elif _count(squad_size, "squad size") != formation_size:
            raise ValueError(
                f"squad size {squad_size} does not match formation "
                f"total {formation_size}"
            )
        quota = counts_exact
    elif quota is None:
        quota = POS_QUOTA
    if squad_size is None:
        squad_size = SQUAD_SIZE

    if max_per_club is not None:
        max_per_club = _count(max_per_club, "max_per_club")
        if max_per_club <= 0:
            raise ValueError(
                f"max_per_club must be positive, got {max_per_club}"
            )
        if club_col not in ratings.columns:
            raise ValueError(
                f"max_per_club needs a {club_col} column to cap"
            )
        if ratings[club_col].isna().any():
            raise ValueError(
                f"missing {club_col} values: every player needs a club "
                "before a club cap can be enforced"
            )

    mu = ratings[value_col].to_numpy(dtype=float)
    wage = ratings["wage_eur"].to_numpy(dtype=float)
    groups = ratings["pos_group"].to_numpy()
    player_ids = ratings["player_id"].to_numpy()
    iv = (
        idio_var.reindex(ratings["player_id"]).to_numpy(dtype=float)
        if idio_var is not None
        else np.zeros(len(mu))
    )
    unc = (
        uncertainty.reindex(ratings["player_id"]).to_numpy(dtype=float)
        if uncertainty is not None
        else None
    )
    squad_size, quota = _validate_inputs(
        mu, wage, groups, budget, squad_size, quota, iv,
        uncertainty=unc, gamma=gamma, kappa=kappa,
        player_ids=ratings["player_id"], value_name=value_col,
    )
    budget = float(budget)
    adjusted = mu - gamma * iv - kappa * (
        unc if unc is not None else np.zeros(len(mu))
    )
    clubs = (
        ratings[club_col].to_numpy() if max_per_club is not None else None
    )
    club_values = (
        list(dict.fromkeys(clubs.tolist())) if clubs is not None else []
    )

    # Constraint rows, built once and reused by every re-solve. Only the
    # variable bounds change when a player is forbidden.
    n = len(mu)
    rows, lb, ub = [], [], []

    def add_row(row, lo, hi):
        rows.append(np.asarray(row, dtype=float))
        lb.append(float(lo))
        ub.append(float(hi))

    add_row(wage, 0.0, budget)
    add_row(np.ones(n), squad_size, squad_size)
    if counts_exact is not None:
        for g in dict.fromkeys([*counts_exact, *groups.tolist()]):
            add_row((groups == g).astype(float),
                    counts_exact.get(g, 0), counts_exact.get(g, 0))
    else:
        for g, q in quota.items():
            add_row((groups == g).astype(float), q, squad_size)
    for club in club_values:
        add_row((clubs == club).astype(float), 0, max_per_club)
    constraint = LinearConstraint(
        np.vstack(rows), np.array(lb), np.array(ub)
    )

    def solve(forbidden=None):
        upper = np.ones(n)
        if forbidden is not None:
            upper[forbidden] = 0.0
        res = milp(
            -adjusted,
            constraints=constraint,
            integrality=np.ones(n),
            bounds=Bounds(np.zeros(n), upper),
        )
        if not res.success:
            return None, None
        mask = res.x > 0.5
        return mask, float(adjusted[mask].sum())

    selected_mask, objective = solve()
    if selected_mask is None:
        raise InfeasibleError(
            InfeasibleError.MILP_INFEASIBLE,
            f"no feasible squad (budget={budget}, "
            f"squad_size={squad_size})",
        )
    selected_idx = [int(i) for i in np.where(selected_mask)[0]]
    wage_bill = float(wage[selected_mask].sum())

    def binding(slack, limit):
        return bool(abs(slack) <= 1e-6 * max(1.0, abs(float(limit))))

    constraints = []

    def record(name, kind, limit, actual, slack):
        constraints.append(
            {
                "name": name,
                "kind": kind,
                "limit": _plain(limit),
                "actual": _plain(actual),
                "slack": float(slack),
                "binding": binding(slack, limit),
            }
        )

    record("budget", "budget", budget, wage_bill, budget - wage_bill)
    record(
        "squad_size", "squad_size", squad_size, len(selected_idx), 0
    )
    group_counts = {
        g: int((groups[selected_mask] == g).sum())
        for g in dict.fromkeys(groups.tolist())
    }
    if counts_exact is not None:
        for g in dict.fromkeys([*counts_exact, *group_counts]):
            limit = counts_exact.get(g, 0)
            record(
                f"formation:{g}", "formation", limit,
                group_counts.get(g, 0), group_counts.get(g, 0) - limit,
            )
    else:
        for g, q in quota.items():
            record(
                f"quota:{g}", "quota", q, group_counts.get(g, 0),
                group_counts.get(g, 0) - q,
            )
    if clubs is not None:
        for club in club_values:
            actual = int((clubs[selected_mask] == club).sum())
            record(
                f"club:{club}", "club_limit", max_per_club, actual,
                max_per_club - actual,
            )

    # Resolve-based marginals: forbid one selected player, re-solve the
    # identical problem, and report the objective that is lost.
    marginals = []
    for i in selected_idx:
        _mask, without = solve(forbidden=i)
        if without is None:
            value = None
            note = (
                "no feasible squad without this player; the marginal "
                "value is not finite"
            )
        else:
            value = objective - without
            if -1e-9 < value < 0.0:
                value = 0.0
            note = (
                "resolve-based: objective lost when this player is "
                "forbidden and the squad is re-solved"
            )
        marginals.append(
            {
                "player_id": _plain(player_ids[i]),
                "pos_group": _plain(groups[i]),
                "club": (
                    _plain(clubs[i]) if clubs is not None
                    else _plain(ratings[club_col].iloc[i])
                    if club_col in ratings.columns else None
                ),
                "value": float(mu[i]),
                "adjusted_value": float(adjusted[i]),
                "wage_eur": float(wage[i]),
                "resolve_based_marginal_value": (
                    None if value is None else float(value)
                ),
                "marginal_note": note,
            }
        )

    # Best rejected one-for-one swap, checked against every constraint.
    club_counts = {}
    if clubs is not None:
        for club in club_values:
            club_counts[club] = int((clubs[selected_mask] == club).sum())

    def swap_feasible(out_i, in_i):
        if wage_bill - wage[out_i] + wage[in_i] > budget + 1e-6 * max(
            1.0, budget
        ):
            return False
        new_counts = dict(group_counts)
        new_counts[groups[out_i]] = new_counts.get(groups[out_i], 0) - 1
        new_counts[groups[in_i]] = new_counts.get(groups[in_i], 0) + 1
        if counts_exact is not None:
            for g in dict.fromkeys([*counts_exact, *new_counts]):
                if new_counts.get(g, 0) != counts_exact.get(g, 0):
                    return False
        else:
            for g, q in quota.items():
                if new_counts.get(g, 0) < q:
                    return False
        if clubs is not None and clubs[out_i] != clubs[in_i]:
            if club_counts.get(clubs[in_i], 0) + 1 > max_per_club:
                return False
        return True

    best_swap = None
    for out_i in selected_idx:
        for in_i in range(n):
            if selected_mask[in_i] or not swap_feasible(out_i, in_i):
                continue
            delta = float(adjusted[in_i] - adjusted[out_i])
            if best_swap is None or delta > best_swap["objective_delta"]:
                best_swap = {
                    "out_player_id": _plain(player_ids[out_i]),
                    "in_player_id": _plain(player_ids[in_i]),
                    "objective_delta": delta,
                    "margin": float(-delta),
                    "wage_bill_after": float(
                        wage_bill - wage[out_i] + wage[in_i]
                    ),
                    "note": (
                        "best feasible one-for-one swap the optimizer "
                        "rejected; margin is the objective the chosen "
                        "squad keeps over it"
                    ),
                }

    binding_names = [c["name"] for c in constraints if c["binding"]]
    lines = [
        f"Selected {len(selected_idx)} players for a wage bill of "
        f"{wage_bill:,.0f} against a budget of {budget:,.0f} "
        f"(slack {budget - wage_bill:,.0f}); objective "
        f"{objective:.4f}.",
        "Binding constraints: "
        + (", ".join(binding_names) if binding_names else "none")
        + ".",
        "Marginal values are resolve-based (re-solve with the player "
        "forbidden), not MILP duals.",
    ]
    for m in marginals:
        value = m["resolve_based_marginal_value"]
        shown = "not finite (no feasible squad without them)" \
            if value is None else f"{value:.4f}"
        lines.append(
            f"  player {m['player_id']} ({m['pos_group']}): "
            f"resolve-based marginal value {shown}."
        )
    if best_swap is None:
        lines.append("No feasible one-for-one swap was rejected.")
    else:
        lines.append(
            f"Best rejected swap: player {best_swap['in_player_id']} "
            f"for player {best_swap['out_player_id']}, margin "
            f"{best_swap['margin']:.4f} of objective."
        )

    return {
        "selected_player_ids": [
            _plain(player_ids[i]) for i in selected_idx
        ],
        "objective_value": float(objective),
        "raw_value_total": float(mu[selected_mask].sum()),
        "wage_bill": wage_bill,
        "budget": budget,
        "budget_slack": float(budget - wage_bill),
        "squad_size": int(squad_size),
        "formation": (
            dict(counts_exact) if counts_exact is not None else None
        ),
        "max_per_club": max_per_club,
        "method": {
            "marginal_values": "resolve_based",
            "note": (
                "MILP duals are not used. Each marginal value is the "
                "objective lost when that player is forbidden and the "
                "identical problem is re-solved, so the rest of the "
                "squad may rearrange."
            ),
        },
        "constraints": constraints,
        "binding_constraints": binding_names,
        "player_marginals": marginals,
        "best_rejected_swap": best_swap,
        "summary": "\n".join(lines),
    }
