"""Robust evaluation for uncertainty-aware selection (U10 part 2).

Part 1 built the machinery: per-player uncertainty from prior
real-match panels, the lower-confidence-bound objective and the kappa
comparison harness. This module runs the robust evaluation on top of
it and reports the verdict, improvements and costs together.

Three robust levers, all decided on training data only:

* a budget reserve: select under a reduced budget so a slice of the
  wage budget stays held back against wages coming in high;
* bounded adverse-value scenarios: resample training-side real match
  blocks, take a low quantile of each player's bootstrapped value,
  bounded by what that player actually produced in training, and
  select against that adverse value instead of the point estimate;
* the LCB objective from part 1 (kappa times per-player uncertainty).

The evaluation scores every method on held-out match blocks it never
saw: realised total VAEP, lower-tail realised value (mean of the
worst quarter of held-out matches), unavailable players, churn
against the nominal squad, regret against the held-out oracle, cost
of conservatism and solver time. The tight-budget question -- does
robust selection actually help at a 500k-like budget -- is answered
from the numbers, either way. Estimation windows and the scenario
bootstrap sample training-side real match blocks only; the leakage
gate is the caller's choice of panels, stated at each function.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from effc.portfolio.portfolio import (
    POS_QUOTA,
    SQUAD_SIZE,
    select_squad,
)
from effc.ratings.covariance import estimate_player_uncertainty
from effc.research.kappa_comparison import (
    select_kappa_block_cv,
    selection_churn,
)


def bootstrap_block_values(
    panel: pd.DataFrame,
    minutes_panel: pd.DataFrame,
    n_boot: int = 200,
    block_size: int = 5,
    seed: int = 0,
) -> pd.DataFrame:
    """Bootstrapped per-player mean VAEP/90 from resampled match blocks.

    The panel's matches are cut into contiguous blocks of
    ``block_size`` matches in panel order. Each replicate draws blocks
    with replacement until it covers as many matches as the panel has,
    then takes the minutes-weighted mean VAEP/90 per player over the
    resampled matches. A player with no resampled minutes in a
    replicate gets NaN there, never a filled-in zero.

    Only the panel passed in is used. Callers must pass a
    training-side panel; nothing here reaches into held-out matches.
    """
    if panel.empty or panel.shape[1] == 0:
        raise ValueError("bootstrap_block_values needs a non-empty panel")
    if not panel.index.equals(minutes_panel.index) or not panel.columns.equals(
        minutes_panel.columns
    ):
        raise ValueError("panel and minutes_panel must share index and columns")
    if int(n_boot) < 1:
        raise ValueError(f"n_boot must be at least 1, got {n_boot}")
    if int(block_size) < 1:
        raise ValueError(f"block_size must be at least 1, got {block_size}")
    n_boot = int(n_boot)
    block_size = int(block_size)
    rng = np.random.default_rng(seed)
    n_matches = panel.shape[0]
    blocks = [
        list(panel.index[i : i + block_size])
        for i in range(0, n_matches, block_size)
    ]
    n_blocks = len(blocks)
    rows = []
    for _ in range(n_boot):
        picked: list = []
        while len(picked) < n_matches:
            picked.extend(blocks[int(rng.integers(n_blocks))])
        picked = picked[:n_matches]
        resampled = panel.loc[picked]
        resampled_minutes = minutes_panel.loc[picked]
        weighted = resampled * resampled_minutes
        denom = resampled_minutes.where(resampled.notna()).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = weighted.sum(axis=0, skipna=True) / denom
        rows.append(mean)
    boot = pd.DataFrame(rows)
    boot.index.name = "replicate"
    return boot


def adverse_player_values(
    boot_values: pd.DataFrame,
    panel: pd.DataFrame,
    train_mean: pd.Series,
    lower_quantile: float = 0.10,
) -> tuple[pd.Series, dict]:
    """Bounded adverse value per player from bootstrapped values.

    The adverse value is the ``lower_quantile`` quantile of the
    player's bootstrapped mean VAEP/90, bounded on both sides by what
    the player actually did in training: never below the player's
    worst single training match, never above the player's training
    mean. The bound is the point: an adverse scenario is a bad draw
    from the player's own observed range, not an unbounded worst
    case, so selecting against it cannot be driven by a value the
    player never produced.

    Returns (adverse, info). ``info`` records how many players hit
    each bound.
    """
    if not 0.0 < float(lower_quantile) < 1.0:
        raise ValueError(
            f"lower_quantile must be strictly between 0 and 1, "
            f"got {lower_quantile}"
        )
    if boot_values.empty:
        raise ValueError("adverse_player_values needs non-empty boot_values")
    players = [p for p in train_mean.index if p in boot_values.columns]
    if not players:
        raise ValueError("boot_values and train_mean share no players")
    missing_panel = [p for p in players if p not in panel.columns]
    if missing_panel:
        raise ValueError(
            f"panel is missing {len(missing_panel)} players, e.g. "
            f"{missing_panel[:3]}"
        )
    raw = boot_values[players].quantile(float(lower_quantile))
    lo = panel[players].min(skipna=True)
    hi = train_mean.reindex(players)
    adverse = raw.clip(lower=lo, upper=hi)
    adverse = adverse.rename("adverse_value")
    info = {
        "lower_quantile": float(lower_quantile),
        "n_players": len(players),
        "n_bounded_below": int((raw < lo).sum()),
        "n_bounded_above": int((raw > hi).sum()),
        "n_boot": int(boot_values.shape[0]),
    }
    return adverse, info


def select_robust_squad(
    ratings: pd.DataFrame,
    budget: float,
    reserve_frac: float = 0.0,
    kappa: float = 0.0,
    uncertainty: pd.Series | None = None,
    adverse_values: pd.Series | None = None,
    value_col: str = "vaep_per90",
    squad_size: int = SQUAD_SIZE,
    quota: dict[str, int] | None = None,
    gamma: float = 0.0,
    idio_var: pd.Series | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Select a squad under a budget reserve and/or adverse values.

    The effective budget is ``budget * (1 - reserve_frac)``: the
    reserve is money held back, never spent, so the squad must fit
    the smaller budget. The objective value per player is the adverse
    value when given, else the point value, minus ``kappa`` times
    per-player uncertainty (the part-1 LCB term). With
    ``reserve_frac = 0``, ``kappa = 0`` and no adverse values this is
    exactly the nominal selection: same budget, same objective, same
    squad.

    Returns (squad, info) with the effective budget, the reserve in
    euros, the wage bill, the objective used and the solver time in
    seconds.
    """
    if not 0.0 <= float(reserve_frac) < 1.0:
        raise ValueError(
            f"reserve_frac must be in [0, 1), got {reserve_frac}"
        )
    if kappa < 0:
        raise ValueError(f"kappa must be nonnegative, got {kappa}")
    effective_budget = float(budget) * (1.0 - float(reserve_frac))
    work = ratings
    objective = "nominal"
    if adverse_values is not None:
        missing = set(ratings["player_id"]) - set(adverse_values.index)
        if missing:
            raise ValueError(
                f"adverse_values is missing {len(missing)} pool players, "
                f"e.g. {sorted(missing)[:3]}"
            )
        work = ratings.copy()
        work[value_col] = adverse_values.reindex(
            ratings["player_id"]
        ).to_numpy(dtype=float)
        objective = "adverse"
    if kappa > 0:
        objective = f"{objective}+lcb" if objective != "nominal" else "lcb"
    start = time.perf_counter()
    squad = select_squad(
        work, effective_budget, squad_size, quota, gamma=gamma,
        idio_var=idio_var, value_col=value_col, kappa=kappa,
        uncertainty=uncertainty,
    )
    solver_time = time.perf_counter() - start
    info = {
        "budget": float(budget),
        "effective_budget": effective_budget,
        "reserve_eur": float(budget) - effective_budget,
        "reserve_frac": float(reserve_frac),
        "wage_bill": float(squad["wage_eur"].sum()),
        "objective": objective,
        "kappa": float(kappa),
        "use_adverse": adverse_values is not None,
        "solver_time_s": float(solver_time),
        "n_players": len(squad),
    }
    return squad, info


def score_squad_held_out(
    selected_ids,
    held_panel: pd.DataFrame,
    held_minutes: pd.DataFrame,
    lower_tail_frac: float = 0.25,
) -> dict:
    """Score a selected squad on held-out matches only.

    Realised total VAEP is the sum over selected players of VAEP/90
    times minutes over 90, across held-out matches. The lower tail
    is the mean realised VAEP of the worst quarter of held-out
    matches: the weeks the squad actually hurt. Unavailable players
    are selected players with no held-out minutes at all; they
    contribute zero and are counted, not silently dropped.

    Returns realised total, lower-tail value, per-match realised
    values, the unavailable count and the unavailable ids.
    """
    if not 0.0 < float(lower_tail_frac) <= 1.0:
        raise ValueError(
            f"lower_tail_frac must be in (0, 1], got {lower_tail_frac}"
        )
    ids = list(selected_ids)
    if not ids:
        raise ValueError("score_squad_held_out needs a non-empty squad")
    if not held_panel.index.equals(held_minutes.index):
        raise ValueError("held_panel and held_minutes must share matches")
    panel = held_panel.reindex(columns=ids)
    minutes = held_minutes.reindex(
        index=held_panel.index, columns=ids
    ).fillna(0.0)
    played_minutes = minutes.sum(axis=0)
    unavailable = [pid for pid in ids if played_minutes.get(pid, 0.0) <= 0]
    per_match = (panel * minutes / 90.0).sum(axis=1, skipna=True)
    realised_total = float(per_match.sum())
    n_tail = max(1, int(np.ceil(float(lower_tail_frac) * len(per_match))))
    worst = np.sort(per_match.to_numpy())[:n_tail]
    lower_tail = float(np.mean(worst)) if len(worst) else float("nan")
    return {
        "realised_total_vaep": realised_total,
        "lower_tail_vaep": lower_tail,
        "per_match_realised": per_match,
        "n_unavailable": len(unavailable),
        "unavailable_ids": unavailable,
        "n_held_matches": int(len(per_match)),
    }


def default_robust_methods(kappa: float = 1.0, reserve_frac: float = 0.10):
    """The method set the evaluation compares, in plain terms.

    nominal: the part-1 baseline, no penalty, full budget. lcb: the
    LCB objective at the given kappa. reserve: nominal values under
    the reduced budget. adverse: selection against the bounded
    adverse value at the full budget. robust: all three levers at
    once -- adverse values, the LCB term and the budget reserve.
    """
    return [
        {"name": "nominal", "kappa": 0.0, "reserve_frac": 0.0,
         "use_adverse": False},
        {"name": "lcb", "kappa": float(kappa), "reserve_frac": 0.0,
         "use_adverse": False},
        {"name": "reserve", "kappa": 0.0, "reserve_frac": float(reserve_frac),
         "use_adverse": False},
        {"name": "adverse", "kappa": 0.0, "reserve_frac": 0.0,
         "use_adverse": True},
        {"name": "robust", "kappa": float(kappa),
         "reserve_frac": float(reserve_frac), "use_adverse": True},
    ]


def robust_evaluation(
    panel_train: pd.DataFrame,
    minutes_train: pd.DataFrame,
    panel_test: pd.DataFrame,
    minutes_test: pd.DataFrame,
    wages: pd.Series,
    groups: pd.Series,
    budgets,
    methods=None,
    kappa_grid=(0.0, 0.5, 1.0, 2.0),
    n_boot: int = 200,
    block_size: int = 5,
    seed: int = 0,
    squad_size: int = SQUAD_SIZE,
    quota: dict[str, int] | None = None,
    lower_quantile: float = 0.10,
    lower_tail_frac: float = 0.25,
) -> pd.DataFrame:
    """Compare nominal and robust selection on held-out match blocks.

    Player means and uncertainties are estimated from the training
    panel only; the bootstrap scenarios resample training match
    blocks only; kappa is selected by block cross-validation over
    training blocks only when the caller leaves ``methods`` unset.
    Held-out blocks are scored, never fitted or selected on. The
    oracle squad for regret is selected on held-out realised totals
    under the same budget and quotas: it is the benchmark the
    methods are measured against, not a method itself.

    One row per (budget, method). A method that cannot field a squad
    at a budget (the reserve can do this at a tight budget) is
    recorded as an infeasible row with missing metrics, not skipped:
    the failure is part of the cost of conservatism.
    """
    budgets = [float(b) for b in budgets]
    if not budgets:
        raise ValueError("robust_evaluation needs at least one budget")
    if panel_train.empty or panel_test.empty:
        raise ValueError("robust_evaluation needs non-empty train/test panels")
    if not panel_train.index.equals(minutes_train.index) or not panel_train.columns.equals(
        minutes_train.columns
    ):
        raise ValueError("panel_train and minutes_train must share index and columns")
    if not panel_test.index.equals(minutes_test.index) or not panel_test.columns.equals(
        minutes_test.columns
    ):
        raise ValueError("panel_test and minutes_test must share index and columns")
    quota = quota or POS_QUOTA
    missing_wages = set(panel_train.columns) - set(wages.index)
    missing_groups = set(panel_train.columns) - set(groups.index)
    if missing_wages or missing_groups:
        raise ValueError(
            "wages/groups must cover every training player; missing wages "
            f"for {sorted(missing_wages)[:3]}, missing groups for "
            f"{sorted(missing_groups)[:3]}"
        )
    # Training-side estimates only.
    weighted = panel_train * minutes_train
    mu_train = (
        weighted.sum(axis=0, skipna=True)
        / minutes_train.where(panel_train.notna()).sum(axis=0)
    ).dropna()
    uncertainty, _ = estimate_player_uncertainty(panel_train)
    pool = [p for p in mu_train.index if p in wages.index]
    ratings = pd.DataFrame(
        {
            "player_id": pool,
            "pos_group": groups.reindex(pool).to_numpy(),
            "wage_eur": wages.reindex(pool).to_numpy(dtype=float),
            "vaep_per90": mu_train.reindex(pool).to_numpy(dtype=float),
        }
    )
    unc_pool = uncertainty.reindex(pool)
    boot = bootstrap_block_values(
        panel_train, minutes_train, n_boot=n_boot, block_size=block_size,
        seed=seed,
    )
    adverse, adverse_info = adverse_player_values(
        boot, panel_train, mu_train, lower_quantile=lower_quantile
    )
    if methods is None:
        _, best_kappa = select_kappa_block_cv(
            panel_train, minutes_train, wages, groups, list(kappa_grid),
            budgets[0], squad_size=squad_size, quota=quota,
        )
        methods = default_robust_methods(kappa=best_kappa)
    # Held-out realised totals per player, for the oracle only.
    held_totals = (
        panel_test * minutes_test / 90.0
    ).sum(axis=0, skipna=True)
    oracle_ratings = pd.DataFrame(
        {
            "player_id": pool,
            "pos_group": groups.reindex(pool).to_numpy(),
            "wage_eur": wages.reindex(pool).to_numpy(dtype=float),
            "realized_total": held_totals.reindex(pool)
            .fillna(0.0).to_numpy(dtype=float),
        }
    )
    rows = []
    selected_ids_by_budget: dict[float, dict[str, list]] = {}
    for budget in budgets:
        nominal_ids: list | None = None
        nominal_realised: float = float("nan")
        oracle_realised: float = float("nan")
        selected_ids_by_budget[budget] = {}
        try:
            oracle = select_squad(
                oracle_ratings, budget, squad_size, quota,
                value_col="realized_total",
            )
            oracle_scored = score_squad_held_out(
                oracle["player_id"].to_numpy(), panel_test, minutes_test,
                lower_tail_frac=lower_tail_frac,
            )
            oracle_realised = oracle_scored["realised_total_vaep"]
        except RuntimeError:
            oracle = None
        for method in methods:
            row = {
                "budget": budget,
                "method": method["name"],
                "kappa": float(method.get("kappa", 0.0)),
                "reserve_frac": float(method.get("reserve_frac", 0.0)),
                "use_adverse": bool(method.get("use_adverse", False)),
                "n_boot": int(n_boot),
                "adverse_bounded_below": adverse_info["n_bounded_below"],
                "adverse_bounded_above": adverse_info["n_bounded_above"],
                "feasible": False,
            }
            try:
                squad, info = select_robust_squad(
                    ratings, budget,
                    reserve_frac=method.get("reserve_frac", 0.0),
                    kappa=method.get("kappa", 0.0),
                    uncertainty=unc_pool,
                    adverse_values=(
                        adverse if method.get("use_adverse", False) else None
                    ),
                    squad_size=squad_size, quota=quota,
                )
            except RuntimeError:
                rows.append(row)
                continue
            ids = squad["player_id"].to_numpy()
            selected_ids_by_budget[budget][method["name"]] = list(ids)
            scored = score_squad_held_out(
                ids, panel_test, minutes_test,
                lower_tail_frac=lower_tail_frac,
            )
            mu = squad["vaep_per90"].to_numpy(dtype=float)
            row.update(
                {
                    "feasible": True,
                    "n_players": len(squad),
                    "wage_bill": info["wage_bill"],
                    "effective_budget": info["effective_budget"],
                    "reserve_eur": info["reserve_eur"],
                    "nominal_value": float(mu.sum()),
                    "realised_total_vaep": scored["realised_total_vaep"],
                    "lower_tail_vaep": scored["lower_tail_vaep"],
                    "n_unavailable": scored["n_unavailable"],
                    "solver_time_s": info["solver_time_s"],
                    "oracle_realised_vaep": oracle_realised,
                }
            )
            if method["name"] == "nominal":
                nominal_ids = list(ids)
                nominal_realised = scored["realised_total_vaep"]
            rows.append(row)
        # Churn, regret and cost need the nominal squad for this
        # budget, which only exists once the nominal row is in.
        for r in [r for r in rows if r["budget"] == budget]:
            if not r["feasible"] or nominal_ids is None:
                r.update(
                    {
                        "churn_vs_nominal": float("nan"),
                        "regret": float("nan"),
                        "cost_of_conservatism": float("nan"),
                    }
                )
                continue
            r["churn_vs_nominal"] = selection_churn(
                selected_ids_by_budget[budget][r["method"]], nominal_ids
            )
            r["regret"] = (
                float(r["oracle_realised_vaep"] - r["realised_total_vaep"])
                if np.isfinite(r["oracle_realised_vaep"]) else float("nan")
            )
            r["cost_of_conservatism"] = float(
                nominal_realised - r["realised_total_vaep"]
            )
    return pd.DataFrame(rows)


def tight_budget_verdict(results: pd.DataFrame, tight_budget: float) -> dict:
    """The tight-budget answer, from the evaluation table alone.

    Compares the best robust method (highest realised total VAEP
    among the non-nominal feasible methods) against the nominal squad
    at ``tight_budget``. ``helps`` is True only when robust realised
    more. The lower-tail comparison and the cost of conservatism are
    reported alongside so a mean gain that buys a worse tail, or a
    tail gain bought with a large mean cost, is visible, not hidden.
    """
    if results.empty:
        raise ValueError("tight_budget_verdict needs a non-empty results table")
    sub = results[results["budget"] == float(tight_budget)]
    if sub.empty:
        raise ValueError(f"no rows at budget {tight_budget}")
    nominal = sub[sub["method"] == "nominal"]
    if nominal.empty or not bool(nominal.iloc[0]["feasible"]):
        raise ValueError(f"no feasible nominal squad at budget {tight_budget}")
    nominal_row = nominal.iloc[0]
    robust = sub[(sub["method"] != "nominal") & (sub["feasible"] == True)]
    if robust.empty:
        return {
            "tight_budget": float(tight_budget),
            "nominal_realised_vaep": float(nominal_row["realised_total_vaep"]),
            "best_robust_method": None,
            "best_robust_realised_vaep": float("nan"),
            "robust_minus_nominal": float("nan"),
            "helps": False,
            "note": "no robust method fielded a squad at the tight budget",
        }
    best_idx = robust["realised_total_vaep"].idxmax()
    best = robust.loc[best_idx]
    return {
        "tight_budget": float(tight_budget),
        "nominal_realised_vaep": float(nominal_row["realised_total_vaep"]),
        "nominal_lower_tail_vaep": float(nominal_row["lower_tail_vaep"]),
        "best_robust_method": str(best["method"]),
        "best_robust_realised_vaep": float(best["realised_total_vaep"]),
        "best_robust_lower_tail_vaep": float(best["lower_tail_vaep"]),
        "robust_minus_nominal": float(
            best["realised_total_vaep"]
            - nominal_row["realised_total_vaep"]
        ),
        "lower_tail_difference": float(
            best["lower_tail_vaep"] - nominal_row["lower_tail_vaep"]
        ),
        "best_robust_cost_of_conservatism": float(
            best["cost_of_conservatism"]
        ),
        "best_robust_churn_vs_nominal": float(best["churn_vs_nominal"]),
        "helps": bool(
            best["realised_total_vaep"]
            > nominal_row["realised_total_vaep"]
        ),
    }


def export_robust_results(results: pd.DataFrame, path: str | Path) -> Path:
    """Export the evaluation table as raw CSV data (no plots).

    Plots, if anyone wants them, are built from this file; no
    dashboard code or figure is produced here.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out, index=False)
    return out
