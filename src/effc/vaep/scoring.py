"""Proper scoring rules and positional reliability curves for VAEP models.

Complements ``effc.vaep.calibration`` with additional strictly proper
scoring rules and slice-level reliability diagnostics evaluated on
held-out match folds:

- ``brier_skill_score``: relative Brier improvement over a constant
  training-set base-rate forecast.
- ``binary_crps``: exact Continuous Ranked Probability Score for a
  Bernoulli(p) predictive distribution (equals the Brier score for binary
  outcomes) with finite/range validation.
- ``crps_empirical``: exact O(M log M) Continuous Ranked Probability Score
  for ensemble or bootstrap continuous forecasts.
- ``ece_mce``: sample-weighted Expected Calibration Error and Maximum
  Calibration Error across non-empty reliability bins.
- ``reliability_curve``: binned calibration table (uniform or quantile
  bins) comparing mean predicted probability against observed event rate.
- ``assign_pitch_zone``: maps acting-team ``start_x`` coordinates (105m
  SPADL pitch) into defensive, middle, and attacking thirds.
- ``positional_reliability_curves``: per-group reliability curves and
  proper-scoring summaries (by player ``pos_group``, ``position``, or
  pitch zone).
- ``evaluate_held_out_calibration``: end-to-end held-out evaluator that
  asserts disjoint train/scored match IDs, fits goal models on training
  frames only, and computes overall plus positional diagnostics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from effc.vaep.calibration import LABELS, assert_disjoint, log_loss
from effc.vaep.models import brier_score, predict_proba, train_goal_models

PITCH_LENGTH_M = 105.0


def _validate_binary_inputs(y, p) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=float)
    p_arr = np.asarray(p, dtype=float)
    if y_arr.ndim != 1 or p_arr.ndim != 1:
        raise ValueError("y and p must be 1D arrays")
    if len(y_arr) != len(p_arr):
        raise ValueError(
            f"y and p must have the same length, got {len(y_arr)} and {len(p_arr)}"
        )
    if len(y_arr) == 0:
        raise ValueError("y and p must be non-empty")
    if not np.isfinite(y_arr).all() or not np.isfinite(p_arr).all():
        raise ValueError("y and p must contain only finite values")
    if not np.isin(y_arr, [0.0, 1.0]).all():
        raise ValueError("y must contain binary outcomes in {0, 1}")
    if (p_arr < 0.0).any() or (p_arr > 1.0).any():
        raise ValueError("predicted probabilities p must lie in [0, 1]")
    return y_arr, p_arr


def brier_skill_score(y, p, baseline_p: float) -> float:
    """Brier skill score relative to a constant baseline probability.

    Returns ``1 - BS(y, p) / BS(y, baseline_p)``. Values above 0 improve
    on the baseline, 0 matches it, and negative values are worse. When
    the baseline Brier score is exactly 0 (constant outcomes matching
    ``baseline_p``), returns 0.0 if ``p`` is also exact and -inf
    otherwise.
    """
    y_arr, p_arr = _validate_binary_inputs(y, p)
    base = float(baseline_p)
    if not np.isfinite(base) or not 0.0 <= base <= 1.0:
        raise ValueError(f"baseline_p must lie in [0, 1], got {baseline_p}")
    bs = brier_score(y_arr, p_arr)
    bs_ref = brier_score(y_arr, np.full(len(y_arr), base))
    if bs_ref == 0.0:
        return 0.0 if bs == 0.0 else float("-inf")
    return float(1.0 - bs / bs_ref)


def binary_crps(y, p) -> float:
    """Continuous Ranked Probability Score for Bernoulli(p) forecasts.

    For binary outcomes ``y in {0, 1}`` and predictive CDF
    ``F(z) = 1 - p`` on ``[0, 1)``, ``integral (F(z) - 1{z >= y})^2 dz``
    equals the Brier score ``mean((y - p)^2)``.
    """
    y_arr, p_arr = _validate_binary_inputs(y, p)
    return float(brier_score(y_arr, p_arr))


def crps_empirical(y, samples) -> float:
    """Exact mean CRPS for empirical ensemble or bootstrap forecasts.

    Uses the sorted-sample identity to evaluate in O(N * M log M):
    ``mean(|x - y|) - (1 / M^2) * sum_i (2*i - M - 1) * x_(i)``
    where ``x_(i)`` are 1-indexed sorted ensemble members.

    ``y`` has shape ``(N,)`` (or scalar) and ``samples`` has shape
    ``(N, M)`` (or ``(M,)`` for a single observation).
    """
    y_arr = np.asarray(y, dtype=float)
    s_arr = np.asarray(samples, dtype=float)
    if y_arr.ndim == 0 and s_arr.ndim == 1:
        y_arr = y_arr.reshape(1)
        s_arr = s_arr.reshape(1, -1)
    if y_arr.ndim != 1 or s_arr.ndim != 2:
        raise ValueError(
            "expected y of shape (N,) and samples of shape (N, M)"
        )
    if len(y_arr) != s_arr.shape[0]:
        raise ValueError(
            f"y length {len(y_arr)} does not match samples rows {s_arr.shape[0]}"
        )
    if len(y_arr) == 0 or s_arr.shape[1] == 0:
        raise ValueError("y and samples must be non-empty")
    if not np.isfinite(y_arr).all() or not np.isfinite(s_arr).all():
        raise ValueError("y and samples must contain only finite values")

    m = s_arr.shape[1]
    term1 = np.mean(np.abs(s_arr - y_arr[:, None]), axis=1)
    sorted_s = np.sort(s_arr, axis=1)
    weights = 2.0 * np.arange(1, m + 1, dtype=float) - m - 1.0
    term2 = (sorted_s @ weights) / float(m * m)
    return float(np.mean(term1 - term2))


def reliability_curve(
    y, p, n_bins: int = 10, strategy: str = "uniform"
) -> pd.DataFrame:
    """Binned reliability curve comparing mean prediction to observed rate.

    ``strategy`` is ``"uniform"`` (equal-width bins on [0, 1]) or
    ``"quantile"`` (equal-count bins over the empirical quantiles of
    ``p``). Empty bins are omitted.
    """
    y_arr, p_arr = _validate_binary_inputs(y, p)
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
        raise ValueError(f"n_bins must be a positive integer, got {n_bins}")
    n_bins = int(n_bins)

    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        qs = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(p_arr, qs))
        if len(edges) == 1:
            edges = np.array([edges[0], edges[0]])
    else:
        raise ValueError(
            f"strategy must be 'uniform' or 'quantile', got {strategy!r}"
        )

    rows = []
    n_edges = len(edges)
    for idx in range(n_edges - 1):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        if idx == n_edges - 2:
            mask = (p_arr >= lo) & (p_arr <= hi)
        else:
            mask = (p_arr >= lo) & (p_arr < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        mean_pred = float(np.mean(p_arr[mask]))
        obs_rate = float(np.mean(y_arr[mask]))
        gap = obs_rate - mean_pred
        rows.append(
            {
                "bin_idx": idx,
                "bin_lower": lo,
                "bin_upper": hi,
                "n_samples": count,
                "mean_pred": mean_pred,
                "obs_rate": obs_rate,
                "gap": gap,
                "abs_gap": abs(gap),
            }
        )

    columns = [
        "bin_idx",
        "bin_lower",
        "bin_upper",
        "n_samples",
        "mean_pred",
        "obs_rate",
        "gap",
        "abs_gap",
    ]
    return pd.DataFrame(rows, columns=columns)


def ece_mce(
    y, p, n_bins: int = 10, strategy: str = "uniform"
) -> tuple[float, float]:
    """Expected and Maximum Calibration Error across reliability bins."""
    curve = reliability_curve(y, p, n_bins=n_bins, strategy=strategy)
    weights = curve["n_samples"].to_numpy(dtype=float)
    abs_gaps = curve["abs_gap"].to_numpy(dtype=float)
    ece = float(np.sum(weights * abs_gaps) / np.sum(weights))
    mce = float(np.max(abs_gaps))
    return ece, mce


def assign_pitch_zone(start_x, pitch_length: float = PITCH_LENGTH_M) -> pd.Series:
    """Classify acting-team ``start_x`` coordinates into pitch thirds."""
    x = pd.Series(start_x, dtype=float)
    t1 = pitch_length / 3.0
    t2 = 2.0 * pitch_length / 3.0
    zones = np.where(
        x < t1,
        "defensive_third",
        np.where(x < t2, "middle_third", "attacking_third"),
    )
    return pd.Series(zones, index=x.index, dtype="object")


def positional_reliability_curves(
    df: pd.DataFrame,
    labels: tuple[str, ...] = LABELS,
    group_col: str = "pos_group",
    n_bins: int = 5,
    strategy: str = "uniform",
    base_rates: dict[str, float] | None = None,
) -> dict:
    """Compute reliability curves and proper scores per position slice.

    ``df`` must contain true binary label columns (``label``), predicted
    probability columns (``p_<label>``), and ``group_col``. Returns a
    dictionary with ``curves`` (mapping ``(group, label)`` to a
    reliability DataFrame) and ``summary`` (one row per ``(group, label)``
    with sample count, base rate, mean prediction, Brier score, Brier
    skill score, log loss, binary CRPS, ECE, and MCE).
    """
    if group_col not in df.columns:
        raise ValueError(f"df is missing group column {group_col!r}")
    if df.empty:
        raise ValueError("df must be non-empty")

    curves: dict[tuple[str, str], pd.DataFrame] = {}
    summary_rows: list[dict] = []

    for group_val, sub in df.groupby(group_col, dropna=False, sort=True):
        group_name = "unknown" if pd.isna(group_val) else str(group_val)
        for label in labels:
            p_col = f"p_{label}"
            if label not in sub.columns or p_col not in sub.columns:
                raise ValueError(f"df must contain {label!r} and {p_col!r}")
            y_arr = sub[label].to_numpy(dtype=float)
            p_arr = sub[p_col].to_numpy(dtype=float)
            curve = reliability_curve(y_arr, p_arr, n_bins=n_bins, strategy=strategy)
            ece, mce = ece_mce(y_arr, p_arr, n_bins=n_bins, strategy=strategy)
            bs = brier_score(y_arr, p_arr)
            ref_p = (
                float(base_rates[label])
                if base_rates is not None and label in base_rates
                else float(np.mean(y_arr))
            )
            bss = brier_skill_score(y_arr, p_arr, ref_p)
            ll = log_loss(y_arr, p_arr)
            crps = binary_crps(y_arr, p_arr)
            curves[(group_name, label)] = curve
            summary_rows.append(
                {
                    "group": group_name,
                    "label": label,
                    "n_samples": int(len(sub)),
                    "base_rate": float(np.mean(y_arr)),
                    "mean_pred": float(np.mean(p_arr)),
                    "brier": bs,
                    "brier_skill": bss,
                    "log_loss": ll,
                    "binary_crps": crps,
                    "ece": ece,
                    "mce": mce,
                }
            )

    return {
        "group_col": group_col,
        "curves": curves,
        "summary": pd.DataFrame(summary_rows),
    }


def evaluate_held_out_calibration(
    train_frames: list[pd.DataFrame],
    scored_frames: list[pd.DataFrame],
    *,
    labels: tuple[str, ...] = LABELS,
    group_col: str | None = None,
    n_bins: int = 5,
    strategy: str = "uniform",
    seed: int = 0,
    models: dict | None = None,
) -> dict:
    """Fit or reuse goal models and evaluate held-out proper scoring rules.

    Asserts that training and scored match IDs are strictly disjoint.
    When ``group_col`` is omitted, uses ``pos_group`` if present on the
    scored frames and otherwise derives ``pitch_zone`` from ``start_x``.
    """
    if not train_frames or not scored_frames:
        raise ValueError("train_frames and scored_frames must be non-empty")

    train_ids = {int(f["match_id"].iloc[0]) for f in train_frames}
    scored_ids = {int(f["match_id"].iloc[0]) for f in scored_frames}
    assert_disjoint(train_ids, scored_ids)

    fitted = models if models is not None else train_goal_models(train_frames, seed=seed)
    train_df = pd.concat(train_frames, ignore_index=True)
    base_rates = {label: float(train_df[label].mean()) for label in labels}

    scored_parts = []
    for frame in scored_frames:
        part = frame.copy()
        preds = predict_proba(fitted, part)
        for label in labels:
            part[f"p_{label}"] = preds[label]
        scored_parts.append(part)
    scored_df = pd.concat(scored_parts, ignore_index=True)

    resolved_group = group_col
    if resolved_group is None:
        if "pos_group" in scored_df.columns:
            resolved_group = "pos_group"
        elif "start_x" in scored_df.columns:
            scored_df["pitch_zone"] = assign_pitch_zone(scored_df["start_x"])
            resolved_group = "pitch_zone"
        else:
            raise ValueError(
                "scored frames need group_col, 'pos_group', or 'start_x'"
            )

    overall: dict[str, dict] = {}
    for label in labels:
        y_arr = scored_df[label].to_numpy(dtype=float)
        p_arr = scored_df[f"p_{label}"].to_numpy(dtype=float)
        ece, mce = ece_mce(y_arr, p_arr, n_bins=n_bins, strategy=strategy)
        overall[label] = {
            "n_samples": int(len(y_arr)),
            "base_rate": float(np.mean(y_arr)),
            "train_base_rate": base_rates[label],
            "mean_pred": float(np.mean(p_arr)),
            "brier": brier_score(y_arr, p_arr),
            "brier_skill": brier_skill_score(y_arr, p_arr, base_rates[label]),
            "log_loss": log_loss(y_arr, p_arr),
            "binary_crps": binary_crps(y_arr, p_arr),
            "ece": ece,
            "mce": mce,
            "reliability_curve": reliability_curve(
                y_arr, p_arr, n_bins=n_bins, strategy=strategy
            ),
        }

    positional = positional_reliability_curves(
        scored_df,
        labels=labels,
        group_col=resolved_group,
        n_bins=n_bins,
        strategy=strategy,
        base_rates=base_rates,
    )

    return {
        "n_train_matches": len(train_ids),
        "n_scored_matches": len(scored_ids),
        "group_col": resolved_group,
        "overall": overall,
        "positional": positional,
    }
