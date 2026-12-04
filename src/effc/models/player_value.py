"""Player-value baselines for Stage 3 U08 part 1.

The shipped rating shrinks observed VAEP/90 toward the position-group
mean with a fixed minutes/(minutes+900) weight, and the shipped backtest
approximates future contribution by first-half minutes times per-90.
This module builds the comparison machinery the contract requires
without changing any shipped behavior:

* raw VAEP/90 (no shrinkage),
* constant group mean (no per-player signal),
* fixed shrink (the shipped minutes/(minutes+900) rule, k=900),
* empirical-Bayes tuned shrink (k selected on genuinely earlier data),
* uncertainty-aware forecast (tuned shrink minus kappa times the
  per-player standard error of the per-90 estimate).

Hyperparameters are selected on a fit/select split only; the validation
window is scored once and never used for tuning. Hierarchical group
means use position/role effects where the caller supplies those columns
and a cell holds at least ``min_group_n`` players; thin cells fall back
to the coarser group mean and finally to the global mean. Season or
league strata work the same way when those columns are supplied.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FIXED_SHRINK_K = 900.0


def _require_columns(frame: pd.DataFrame, columns, name: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")
    if frame.empty:
        raise ValueError(f"{name} is empty")


def shrink_value(raw: float, prior: float, minutes: float,
                 shrink_k: float) -> float:
    """Shrink one observed per-90 toward a prior mean.

    weight = minutes / (minutes + shrink_k); zero minutes returns the
    prior exactly and very large minutes return the raw value.
    """
    if minutes < 0:
        raise ValueError(f"minutes must not be negative, got {minutes}")
    if shrink_k <= 0:
        raise ValueError(f"shrink_k must be positive, got {shrink_k}")
    w = minutes / (minutes + shrink_k)
    return float(w * raw + (1.0 - w) * prior)


def hierarchical_group_mean(frame: pd.DataFrame, value_col: str,
                            group_cols=("pos_group",),
                            min_group_n: int = 5) -> pd.Series:
    """Per-row prior mean from a group hierarchy with fallback.

    Tries the finest stratum (all of ``group_cols``), then drops the
    last column one step at a time, then the global mean. A stratum
    counts only when it holds at least ``min_group_n`` players; thin
    cells fall back instead of trusting a noisy mean.
    """
    _require_columns(frame, [value_col] + list(group_cols), "frame")
    if min_group_n < 1:
        raise ValueError(f"min_group_n must be at least 1, got {min_group_n}")
    global_mean = float(frame[value_col].mean())
    out = pd.Series(global_mean, index=frame.index, dtype=float)
    assigned = pd.Series(False, index=frame.index)
    for depth in range(len(group_cols), 0, -1):
        cols = list(group_cols[:depth])
        grouped = frame.groupby(cols, dropna=False)[value_col]
        means = grouped.mean()
        counts = grouped.size()
        valid = means[counts >= min_group_n]
        if valid.empty:
            continue
        key = frame[cols[0]] if len(cols) == 1 else frame[cols].apply(
            tuple, axis=1)
        mapped = key.map(valid.to_dict())
        fill = mapped.notna() & ~assigned
        out = out.where(~fill, mapped)
        assigned = assigned | fill
    return out


def fixed_shrink_value(frame: pd.DataFrame,
                       shrink_k: float = FIXED_SHRINK_K) -> pd.DataFrame:
    """Fixed-shrink baseline, exactly the shipped build_ratings rule.

    Plain position-group mean as prior and minutes/(minutes+k) weights,
    so this column must equal ``build_ratings`` output at the same k.
    """
    _require_columns(frame, ["vaep_per90_raw", "minutes", "pos_group"],
                     "frame")
    if (frame["minutes"] < 0).any():
        raise ValueError("minutes must not be negative")
    if shrink_k <= 0:
        raise ValueError(f"shrink_k must be positive, got {shrink_k}")
    out = frame.copy()
    group_mean = out.groupby("pos_group")["vaep_per90_raw"].transform("mean")
    w = out["minutes"] / (out["minutes"] + shrink_k)
    out["vaep_per90_fixed"] = w * out["vaep_per90_raw"] + (1 - w) * group_mean
    return out


def per_match_standard_error(per_match: pd.DataFrame,
                             group_col: str | None = None) -> pd.DataFrame:
    """Per-player standard error of the per-90 estimate, from past rows.

    Standard error is the per-match per-90 standard deviation (ddof=1)
    over sqrt(matches). A player with one match has no within-player
    spread, so the group pooled spread (or the global spread when no
    group column is supplied) is used instead. Players with no usable
    spread get a standard error of 0.0. Only the rows supplied are used,
    so callers must pass past matches only.
    """
    _require_columns(per_match, ["player_id", "match_id", "vaep", "minutes"],
                     "per_match")
    if (per_match["minutes"] < 0).any():
        raise ValueError("minutes must not be negative")
    rows = per_match[per_match["minutes"] > 0].copy()
    if rows.empty:
        return pd.DataFrame(columns=["player_id", "se_per90"])
    rows["per90"] = rows["vaep"] / rows["minutes"] * 90.0
    grouped = rows.groupby("player_id")["per90"]
    std = grouped.std(ddof=1)
    counts = grouped.size()
    if group_col is not None and group_col in rows.columns:
        group_std = rows.groupby(group_col)["per90"].std(ddof=1)
        fallback = rows["player_id"].map(
            rows.drop_duplicates("player_id").set_index("player_id")[group_col]
            .map(group_std.to_dict()))
    else:
        fallback = pd.Series(float(rows["per90"].std(ddof=1)),
                             index=std.index)
    fallback = fallback.fillna(float(rows["per90"].std(ddof=1)))
    fallback = fallback.fillna(0.0)
    se = std / np.sqrt(counts)
    se = se.fillna(fallback / np.sqrt(counts))
    se = se.fillna(0.0)
    return pd.DataFrame(
        {"player_id": se.index, "se_per90": se.to_numpy(dtype=float)})


def tune_shrink_k(fit: pd.DataFrame, select: pd.DataFrame,
                  candidate_ks, min_group_n: int = 5):
    """Select the shrink strength on genuinely earlier data only.

    Group means come from ``fit`` alone; ``select`` supplies realized
    per-90 values from a later window that is disjoint from ``fit``.
    Returns (best_k, table) where the table carries one row per
    candidate with its selection-window MSE. Ties go to the smallest k.
    """
    _require_columns(fit, ["player_id", "pos_group", "vaep_per90_raw",
                           "minutes"], "fit")
    _require_columns(select, ["player_id", "vaep_per90_raw", "minutes"],
                     "select")
    candidates = [float(k) for k in candidate_ks]
    if not candidates or any(k <= 0 for k in candidates):
        raise ValueError("candidate_ks must be non-empty and positive")
    prior = hierarchical_group_mean(fit, "vaep_per90_raw", ("pos_group",),
                                    min_group_n)
    fit = fit.copy()
    fit["_prior"] = prior.to_numpy()
    merged = fit.merge(
        select[["player_id", "vaep_per90_raw", "minutes"]],
        on="player_id", suffixes=("_fit", "_select"))
    scored = merged[merged["minutes_select"] > 0].copy()
    if scored.empty:
        raise ValueError("no player has select-window minutes to tune on")
    rows = []
    for k in candidates:
        w = scored["minutes_fit"] / (scored["minutes_fit"] + k)
        pred = w * scored["vaep_per90_raw_fit"] + (1 - w) * scored["_prior"]
        mse = float(((pred - scored["vaep_per90_raw_select"]) ** 2).mean())
        rows.append({"shrink_k": k, "mse": mse})
    table = pd.DataFrame(rows)
    best = float(table.loc[table["mse"].idxmin(), "shrink_k"])
    return best, table


def _tune_kappa(fit: pd.DataFrame, select: pd.DataFrame, tuned_k: float,
                kappa_values, min_group_n: int = 5):
    """Select kappa on the same fit/select split as the shrink tuning."""
    _require_columns(fit, ["player_id", "pos_group", "vaep_per90_raw",
                           "minutes"], "fit")
    _require_columns(select, ["player_id", "vaep_per90_raw", "minutes"],
                     "select")
    kappas = [float(k) for k in kappa_values]
    if not kappas or any(k < 0 for k in kappas):
        raise ValueError("kappa_values must be non-empty and non-negative")
    frame = build_value_frame(fit, tuned_k=tuned_k, kappa=0.0,
                              min_group_n=min_group_n)
    merged = frame.merge(
        select[["player_id", "vaep_per90_raw", "minutes"]],
        on="player_id", suffixes=("_fit", "_select"))
    scored = merged[merged["minutes_select"] > 0].copy()
    if scored.empty:
        raise ValueError("no player has select-window minutes to tune on")
    rows = []
    for kappa in kappas:
        pred = scored["tuned_shrink"] - kappa * scored["se_per90"]
        mse = float(((pred - scored["vaep_per90_raw_select"]) ** 2).mean())
        rows.append({"kappa": kappa, "mse": mse})
    table = pd.DataFrame(rows)
    best = float(table.loc[table["mse"].idxmin(), "kappa"])
    return best, table


def build_value_frame(fit: pd.DataFrame, tuned_k: float, kappa: float,
                      min_group_n: int = 5,
                      group_cols=("pos_group",)) -> pd.DataFrame:
    """All five player-value baselines for one fit window.

    Columns: raw, group_mean, fixed_shrink (k=900), tuned_shrink (k as
    selected on earlier data), uncertainty_aware (tuned shrink minus
    kappa times the per-player standard error). Missing se_per90 is
    treated as 0.0, so kappa=0 always recovers the point estimate.
    """
    _require_columns(fit, ["player_id", "vaep_per90_raw", "minutes"]
                     + list(group_cols), "fit")
    if (fit["minutes"] < 0).any():
        raise ValueError("minutes must not be negative")
    if tuned_k <= 0:
        raise ValueError(f"tuned_k must be positive, got {tuned_k}")
    if kappa < 0:
        raise ValueError(f"kappa must not be negative, got {kappa}")
    out = fit.copy()
    out["se_per90"] = out["se_per90"].fillna(0.0) if "se_per90" in out else 0.0
    if (out["se_per90"] < 0).any():
        raise ValueError("se_per90 must not be negative")
    prior = hierarchical_group_mean(out, "vaep_per90_raw", group_cols,
                                    min_group_n)
    plain_mean = out.groupby(group_cols[0])["vaep_per90_raw"].transform("mean")
    out["raw"] = out["vaep_per90_raw"]
    out["group_mean"] = plain_mean
    w_fixed = out["minutes"] / (out["minutes"] + FIXED_SHRINK_K)
    out["fixed_shrink"] = (w_fixed * out["vaep_per90_raw"]
                           + (1 - w_fixed) * plain_mean)
    w_tuned = out["minutes"] / (out["minutes"] + tuned_k)
    out["tuned_shrink"] = (w_tuned * out["vaep_per90_raw"]
                           + (1 - w_tuned) * prior)
    out["uncertainty_aware"] = out["tuned_shrink"] - kappa * out["se_per90"]
    return out


def compare_value_baselines(fit: pd.DataFrame, select: pd.DataFrame,
                            validate: pd.DataFrame, candidate_ks,
                            kappa_values, min_group_n: int = 5):
    """Score the five baselines on a genuinely later validation window.

    ``fit`` is the earliest window, ``select`` the middle window used
    for hyperparameter selection, ``validate`` the latest window, scored
    once. Returns one row per baseline with the selected k and kappa,
    the number of players scored, the validation MSE of predicted
    per-90 against realized validation per-90, the predicted validation
    total VAEP (per-90 times validation minutes over 90, summed), and
    the realized validation total VAEP over the same players.
    """
    _require_columns(fit, ["player_id", "pos_group", "vaep_per90_raw",
                           "minutes"], "fit")
    _require_columns(select, ["player_id", "vaep_per90_raw", "minutes"],
                     "select")
    _require_columns(validate, ["player_id", "vaep", "vaep_per90_raw",
                                "minutes"], "validate")
    tuned_k, _ = tune_shrink_k(fit, select, candidate_ks, min_group_n)
    kappa, _ = _tune_kappa(fit, select, tuned_k, kappa_values, min_group_n)
    frame = build_value_frame(fit, tuned_k=tuned_k, kappa=kappa,
                              min_group_n=min_group_n)
    merged = frame.merge(
        validate[["player_id", "vaep", "vaep_per90_raw", "minutes"]],
        on="player_id", suffixes=("_fit", "_validate"))
    scored = merged[merged["minutes_validate"] > 0].copy()
    if scored.empty:
        raise ValueError("no player has validation-window minutes to score")
    realized_total = float(scored["vaep_validate"].sum())
    rows = []
    for baseline, k_value, kappa_value in [
            ("raw", 0.0, 0.0),
            ("group_mean", np.inf, 0.0),
            ("fixed_shrink", FIXED_SHRINK_K, 0.0),
            ("tuned_shrink", tuned_k, 0.0),
            ("uncertainty_aware", tuned_k, kappa)]:
        pred = scored[baseline]
        mse = float(((pred - scored["vaep_per90_raw_validate"]) ** 2).mean())
        total_pred = float(
            (pred * scored["minutes_validate"] / 90.0).sum())
        rows.append({
            "baseline": baseline,
            "selected_k": float(k_value),
            "selected_kappa": float(kappa_value),
            "n_scored": int(len(scored)),
            "validation_mse": mse,
            "validation_total_predicted": total_pred,
            "validation_total_realized": realized_total,
        })
    return pd.DataFrame(rows)
