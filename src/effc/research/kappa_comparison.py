"""Kappa comparison for the lower-confidence-bound objective (U10 part 1).

The LCB objective maximises sum_i (mu_i - kappa * uncertainty_i) x_i.
This module compares squads across kappa values and selects kappa on
training data only, by block cross-validation over training match
blocks. Nothing here touches held-out evaluation data: the held-out
fold in the cross-validation is scored, never fitted or selected on,
and the robust evaluation (budget reserve, bootstrapped adverse-value
scenarios, tight-budget test, cost of conservatism) is part 2, not
this module.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from effc.portfolio.portfolio import POS_QUOTA, SQUAD_SIZE, select_squad
from effc.ratings.covariance import check_psd, estimate_player_uncertainty


def selection_churn(selected_ids, baseline_ids) -> float:
    """Fraction of the baseline squad replaced by the new selection.

    0 means the identical squad; 1 means no player in common. The
    baseline is the kappa = 0 (nominal) squad.
    """
    baseline = set(baseline_ids)
    if not baseline:
        raise ValueError("selection_churn needs a non-empty baseline squad")
    selected = set(selected_ids)
    return 1.0 - len(selected & baseline) / len(baseline)


def compare_kappa(
    ratings: pd.DataFrame,
    budget: float,
    kappas,
    uncertainty: pd.Series,
    squad_size: int = SQUAD_SIZE,
    quota: dict[str, int] | None = None,
    value_col: str = "vaep_per90",
    Sigma: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per kappa: squad value, wage bill and churn vs nominal.

    The nominal squad (kappa = 0) is selected first and is the churn
    baseline. Every kappa selects through the same exact MILP under
    the same budget and quotas, so every row is a feasible squad and
    the kappa = 0 row carries the highest nominal value of any row by
    construction. When ``Sigma`` is given, the PSD check of the
    modelled covariance is reported on every row.
    """
    kappas = [float(k) for k in kappas]
    if not kappas:
        raise ValueError("compare_kappa needs at least one kappa")
    if any(k < 0 for k in kappas):
        raise ValueError("kappa values must be nonnegative")
    missing = set(ratings["player_id"]) - set(uncertainty.index)
    if missing:
        raise ValueError(
            f"uncertainty is missing {len(missing)} pool players, e.g. "
            f"{sorted(missing)[:3]}"
        )
    quota = quota or POS_QUOTA
    nominal = select_squad(
        ratings, budget, squad_size, quota, value_col=value_col
    )
    nominal_ids = nominal["player_id"].to_numpy()
    psd = check_psd(Sigma) if Sigma is not None else None
    rows = []
    for kappa in sorted(kappas):
        squad = select_squad(
            ratings, budget, squad_size, quota, value_col=value_col,
            kappa=kappa, uncertainty=uncertainty,
        )
        mu = squad[value_col].to_numpy(dtype=float)
        unc = uncertainty.reindex(squad["player_id"]).to_numpy(dtype=float)
        row = {
            "kappa": kappa,
            "n_players": len(squad),
            "wage_bill": float(squad["wage_eur"].sum()),
            "nominal_value": float(mu.sum()),
            "lcb_value": float((mu - kappa * unc).sum()),
            "churn_vs_nominal": selection_churn(
                squad["player_id"].to_numpy(), nominal_ids
            ),
        }
        if psd is not None:
            row["psd_ok"] = bool(psd["is_psd"])
            row["psd_min_eigenvalue"] = float(psd["min_eigenvalue"])
        rows.append(row)
    return pd.DataFrame(rows)


def select_kappa_block_cv(
    panel: pd.DataFrame,
    minutes_panel: pd.DataFrame,
    wages: pd.Series,
    groups: pd.Series,
    kappas,
    budget: float,
    squad_size: int = SQUAD_SIZE,
    quota: dict[str, int] | None = None,
    n_folds: int = 5,
) -> tuple[pd.DataFrame, float]:
    """Select kappa by block cross-validation over training matches only.

    The panel's matches are split into ``n_folds`` contiguous blocks
    in panel order. For each fold, player means and uncertainties are
    estimated from the other blocks only, a squad is selected at each
    kappa, and the squad is scored by realised total VAEP on the
    held-out block (summed vaep90 * minutes / 90 over the selected
    players). The reported best kappa maximises mean realised VAEP
    across folds, with ties broken toward the smaller kappa. A fold
    where no feasible squad exists at some kappa is recorded as a
    failed fold for that kappa, not silently filled.

    Returns (summary, best_kappa). The summary has one row per kappa
    with mean and standard deviation of realised VAEP, folds scored
    and folds failed.
    """
    kappas = [float(k) for k in kappas]
    if not kappas:
        raise ValueError("select_kappa_block_cv needs at least one kappa")
    if any(k < 0 for k in kappas):
        raise ValueError("kappa values must be nonnegative")
    if int(n_folds) < 2:
        raise ValueError(f"n_folds must be at least 2, got {n_folds}")
    n_folds = int(n_folds)
    if panel.empty or panel.shape[0] < n_folds:
        raise ValueError(
            f"need at least {n_folds} matches for {n_folds} folds, "
            f"got {panel.shape[0]}"
        )
    if not panel.index.equals(minutes_panel.index) or not panel.columns.equals(
        minutes_panel.columns
    ):
        raise ValueError("panel and minutes_panel must share index and columns")
    missing_wages = set(panel.columns) - set(wages.index)
    missing_groups = set(panel.columns) - set(groups.index)
    if missing_wages or missing_groups:
        raise ValueError(
            "wages/groups must cover every panel player; missing wages "
            f"for {sorted(missing_wages)[:3]}, missing groups for "
            f"{sorted(missing_groups)[:3]}"
        )
    quota = quota or POS_QUOTA
    match_ids = list(panel.index)
    fold_blocks = np.array_split(np.array(match_ids, dtype=object), n_folds)
    realised: dict[float, list[float]] = {k: [] for k in kappas}
    failed: dict[float, int] = {k: 0 for k in kappas}
    for fold in fold_blocks:
        held = set(fold.tolist())
        train_idx = [m for m in match_ids if m not in held]
        train_panel = panel.loc[train_idx]
        train_minutes = minutes_panel.loc[train_idx]
        held_panel = panel.loc[list(fold)]
        held_minutes = minutes_panel.loc[list(fold)]
        # Minutes-weighted mean VAEP/90 on training blocks only.
        weighted = train_panel * train_minutes
        mu_train = (
            weighted.sum(axis=0, skipna=True)
            / train_minutes.where(train_panel.notna()).sum(axis=0)
        )
        mu_train = mu_train.dropna()
        uncertainty, _ = estimate_player_uncertainty(train_panel)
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
        for kappa in kappas:
            try:
                squad = select_squad(
                    ratings, budget, squad_size, quota,
                    kappa=kappa, uncertainty=unc_pool,
                )
            except RuntimeError:
                failed[kappa] += 1
                continue
            ids = squad["player_id"].to_numpy()
            # Realised total VAEP on the held-out block only.
            value = float(
                (held_panel[ids] * held_minutes[ids] / 90.0)
                .sum(axis=0, skipna=True)
                .sum()
            )
            realised[kappa].append(value)
    rows = []
    for kappa in sorted(kappas):
        vals = realised[kappa]
        rows.append(
            {
                "kappa": kappa,
                "mean_realised_vaep": (
                    float(np.mean(vals)) if vals else float("nan")
                ),
                "std_realised_vaep": (
                    float(np.std(vals, ddof=1)) if len(vals) >= 2
                    else float("nan")
                ),
                "folds_scored": len(vals),
                "folds_failed": failed[kappa],
            }
        )
    summary = pd.DataFrame(rows)
    scored = summary.dropna(subset=["mean_realised_vaep"])
    if scored.empty:
        raise RuntimeError(
            "no kappa scored on any fold: every selection was infeasible"
        )
    best_mean = scored["mean_realised_vaep"].max()
    best_kappa = float(
        scored.loc[
            scored["mean_realised_vaep"] == best_mean, "kappa"
        ].min()
    )
    return summary, best_kappa
