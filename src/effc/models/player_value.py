"""Player-value contract for Stage 3 U08 (part 1).

The shipped rating shrinks each player's observed VAEP/90 toward their
position-group mean with a fixed strength (``minutes / (minutes + 900)``)
that was never validated on genuinely earlier data, and future
contribution is approximated by first-half minutes times per-90, which
assumes stable exposure and availability.

Part 1 freezes that original shrinkage as the baseline every later
comparison must beat, records the candidate player-value baselines as
proposed specifications only, and states the leakage gate. No baseline
is promoted here: part 2 implements the models and runs the
experiments, selecting hyperparameters on training data only.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

# Frozen shipped values: build_ratings defaults. Part 2 must keep the
# fixed-shrink baseline at exactly these settings.
ORIGINAL_SHRINK_K = 900.0
ORIGINAL_MIN_MINUTES = 270.0
CONTRACT_VERSION = 1

#: Columns that prove a candidate ranking or tuning input looked at the
#: future. Second-half minutes, future availability and future role
#: assignments never enter ranking or parameter tuning.
FORBIDDEN_FUTURE_COLUMNS = (
    "second_half_minutes",
    "future_minutes",
    "future_availability",
    "future_role",
    "future_pos_group",
    "later_minutes",
    "realized_total",
    "realized_per90",
    "heldout_minutes",
    "validation_minutes",
    "test_minutes",
)

BASELINE_SPECS = [
    {
        "key": "raw",
        "name": "raw VAEP/90",
        "status": "proposed",
        "evaluated": False,
        "selected": False,
        "description": (
            "Unshrunk observed per-90 (total VAEP divided by minutes, "
            "times 90). No group information, no uncertainty."
        ),
        "required_inputs": ["vaep_total", "minutes"],
    },
    {
        "key": "group_mean",
        "name": "constant group mean",
        "status": "proposed",
        "evaluated": False,
        "selected": False,
        "description": (
            "Every player in a position group is rated at that group's "
            "mean per-90. The no-signal floor: any rating that cannot "
            "beat this on held-forward error adds nothing."
        ),
        "required_inputs": ["pos_group", "group_mean_per90"],
    },
    {
        "key": "fixed_shrink",
        "name": "fixed shrink (original)",
        "status": "proposed",
        "evaluated": False,
        "selected": False,
        "description": (
            "The shipped rule: minutes / (minutes + 900) weight on the "
            "observed per-90, the rest on the position-group mean. "
            "Frozen at shrink_k 900 and min_minutes 270; this is the "
            "baseline to beat, never a tuned challenger."
        ),
        "required_inputs": ["vaep_per90_raw", "group_mean_per90",
                            "minutes"],
        "shrink_k": ORIGINAL_SHRINK_K,
        "min_minutes": ORIGINAL_MIN_MINUTES,
    },
    {
        "key": "empirical_bayes",
        "name": "empirical-Bayes tuned shrink",
        "status": "proposed",
        "evaluated": False,
        "selected": False,
        "description": (
            "Hierarchical shrinkage with position and role effects (and "
            "season or league effects only where the data supports "
            "them). Shrinkage strength is estimated from training data "
            "only, never from the held-forward period."
        ),
        "required_inputs": ["vaep_per90_raw", "pos_group", "role",
                            "minutes"],
    },
    {
        "key": "uncertainty_aware",
        "name": "uncertainty-aware forecast",
        "status": "proposed",
        "evaluated": False,
        "selected": False,
        "description": (
            "A forecast that carries its own uncertainty: intrinsic "
            "per-90 value estimated separately from predicted future "
            "total exposure, with availability and participation "
            "estimated solely from past matches. Ranking uses expected "
            "total value, not a point per-90 alone."
        ),
        "required_inputs": ["vaep_per90_raw", "pos_group", "minutes",
                            "past_participation"],
    },
]


def fixed_shrink_rating(vaep_per90_raw, group_mean, minutes,
                        shrink_k: float = ORIGINAL_SHRINK_K):
    """The shipped shrinkage formula, as a pure function.

    Independent of ``ratings.build_ratings`` so the frozen baseline can
    be cross-checked without running the full rating pipeline. Weight
    is minutes / (minutes + shrink_k) on the observed per-90.
    """
    raw = np.asarray(vaep_per90_raw, dtype=float)
    mean = np.asarray(group_mean, dtype=float)
    mins = np.asarray(minutes, dtype=float)
    w = mins / (mins + float(shrink_k))
    return w * raw + (1.0 - w) * mean


def contract_digest() -> str:
    """Hash binding the frozen contract: version, baseline specs and
    the original shrinkage settings. Any change to the spec changes
    the digest, so a later run cannot silently redefine the baseline.
    """
    blob = json.dumps(
        {
            "contract_version": CONTRACT_VERSION,
            "original_shrink_k": ORIGINAL_SHRINK_K,
            "original_min_minutes": ORIGINAL_MIN_MINUTES,
            "baseline_specs": BASELINE_SPECS,
        },
        sort_keys=True,
    ).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def validate_candidate_columns(columns) -> bool:
    """Leakage gate for ranking and tuning inputs.

    Raises ValueError when any column name shows the candidate looked
    at the future: second-half minutes, future availability, future
    role assignments, realized totals, or held-out minutes. Returns
    True when the columns are clean. Scoring against realized values
    happens in the oracle only, never through this gate.
    """
    cols = [str(c).lower() for c in columns]
    bad = [c for c in cols if c in FORBIDDEN_FUTURE_COLUMNS]
    if bad:
        raise ValueError(
            "candidate inputs use future information: "
            f"{sorted(set(bad))}; second-half minutes, future "
            "availability and future role assignments never enter "
            "ranking or parameter tuning"
        )
    return True


def validate_no_u08_selection() -> bool:
    """Leakage gate: no U08 baseline is evaluated or selected yet.

    Returns True only while every baseline spec is still proposed,
    unevaluated and unselected. Part 2 flips statuses only after
    selection on the training split.
    """
    for spec in BASELINE_SPECS:
        if spec["evaluated"] or spec["selected"]:
            raise ValueError(
                f"baseline {spec['key']} ({spec['name']}) was evaluated "
                "or selected; the part 1 leakage gate forbids it"
            )
    return True


def leakage_gate_statement() -> str:
    return (
        "No U08 baseline is evaluated or selected on held-forward data "
        "in part 1. Second-half minutes, future availability and future "
        "role assignments never enter ranking or parameter tuning; "
        "hyperparameters are selected on training data only."
    )


def baseline_spec(key: str) -> dict:
    """The proposed specification for one baseline key."""
    for spec in BASELINE_SPECS:
        if spec["key"] == key:
            return dict(spec)
    raise KeyError(f"unknown player-value baseline key: {key!r}")


def group_means(ratings: pd.DataFrame) -> pd.Series:
    """Position-group mean of observed per-90, as the shipped code
    computes it: the plain sample mean of vaep_per90_raw within each
    pos_group. Part 2 validates whether these means are calibrated;
    part 1 records them as they are.
    """
    return ratings.groupby("pos_group")["vaep_per90_raw"].mean()


# ---------------------------------------------------------------------------
# Part 2 (Stage 3 U08): the implemented baselines.
#
# Part 1 froze the fixed shrinkage as the baseline and recorded the five
# baselines as proposed specifications only. The functions below implement
# them: raw, constant group mean, fixed shrink, empirical-Bayes tuned
# shrink with k selected on genuinely earlier data, and an
# uncertainty-aware forecast that blends the tuned forecast toward the
# group target by kappa, also selected on earlier data only.
# ---------------------------------------------------------------------------

FIXED_SHRINK_K = ORIGINAL_SHRINK_K
DEFAULT_K_GRID = (30.0, 90.0, 270.0, 900.0, 2700.0, 8100.0)
DEFAULT_KAPPA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
MIN_CELL_PLAYERS = 5
MIN_CELL_MINUTES = 900.0


def aggregate_players(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per player: totals and observed per-90 from per-match rows.

    ``rows`` carries match_id, match_date, player_id, vaep, minutes and
    optionally pos_group. The returned frame carries player_id, vaep,
    minutes, matches, vaep_per90_raw and pos_group (when present).
    """
    rows = rows.copy()
    agg = rows.groupby("player_id", dropna=False).agg(
        vaep=("vaep", "sum"),
        minutes=("minutes", "sum"),
        matches=("match_id", "nunique"),
    ).reset_index()
    agg["vaep_per90_raw"] = agg["vaep"] / agg["minutes"].clip(lower=1e-9) * 90.0
    if "pos_group" in rows.columns:
        first = (
            rows.sort_values("match_date")
            .groupby("player_id")["pos_group"]
            .first()
            .reset_index()
        )
        agg = agg.merge(first, on="player_id", how="left")
    return agg


def group_targets(
    agg: pd.DataFrame,
    min_players: int = MIN_CELL_PLAYERS,
    min_minutes: float = MIN_CELL_MINUTES,
) -> tuple[pd.Series, dict]:
    """Hierarchical position-group targets with fallback for thin cells.

    A group mean is used when the group carries at least ``min_players``
    players and ``min_minutes`` total minutes; otherwise the player
    falls back to the global mean. Returns the per-player target series
    (indexed by player_id) and an info dict naming the fallback level
    used for each player.
    """
    global_mean = float(agg["vaep_per90_raw"].mean())
    stats = agg.groupby("pos_group").agg(
        mean=("vaep_per90_raw", "mean"),
        n_players=("player_id", "count"),
        minutes=("minutes", "sum"),
    )
    targets = {}
    levels = {}
    for _, row in agg.iterrows():
        group = row["pos_group"]
        if group in stats.index:
            s = stats.loc[group]
            if int(s["n_players"]) >= min_players and float(s["minutes"]) >= min_minutes:
                targets[row["player_id"]] = float(s["mean"])
                levels[row["player_id"]] = "pos_group"
                continue
        targets[row["player_id"]] = global_mean
        levels[row["player_id"]] = "global"
    return pd.Series(targets, name="target"), {"global_mean": global_mean, "level": levels}


def hierarchical_targets(
    agg: pd.DataFrame,
    role: pd.Series | None = None,
    min_players: int = MIN_CELL_PLAYERS,
    min_minutes: float = MIN_CELL_MINUTES,
) -> tuple[pd.Series, dict]:
    """Role-aware hierarchical targets: role, then group, then global.

    ``role`` maps player_id to a finer role label than pos_group (for
    example a detailed position). A role mean is used only when the
    role cell is supported; otherwise the position-group target from
    ``group_targets`` applies. With no role series this is exactly the
    position-group hierarchy.
    """
    targets, info = group_targets(agg, min_players=min_players, min_minutes=min_minutes)
    if role is None:
        return targets, info
    role = role.reindex(agg["player_id"])
    frame = agg.copy()
    frame["role"] = role.to_numpy()
    frame = frame.dropna(subset=["role"])
    stats = frame.groupby("role").agg(
        mean=("vaep_per90_raw", "mean"),
        n_players=("player_id", "count"),
        minutes=("minutes", "sum"),
    )
    targets = targets.copy()
    levels = dict(info["level"])
    for _, row in frame.iterrows():
        s = stats.loc[row["role"]]
        if int(s["n_players"]) >= min_players and float(s["minutes"]) >= min_minutes:
            targets[row["player_id"]] = float(s["mean"])
            levels[row["player_id"]] = "role"
    return targets, {"global_mean": info["global_mean"], "level": levels}


def season_league_adjustment(
    rows: pd.DataFrame,
    min_players: int = MIN_CELL_PLAYERS,
) -> dict:
    """Shrunk season/league deviations, only where the data supports them.

    Returns a dict keyed by (season_id, league) cell with the adjustment
    to add to a forecast per-90. A cell contributes only when it holds
    at least ``min_players`` players, and only when at least two cells
    qualify (a single season or league offers no contrast to estimate).
    Otherwise the result is empty, so the adjustment is exactly zero.
    """
    if "season_id" not in rows.columns and "league" not in rows.columns:
        return {}
    frame = rows.copy()
    if "season_id" not in frame.columns:
        frame["season_id"] = "all"
    if "league" not in frame.columns:
        frame["league"] = "all"
    # Per-player per-cell rates first, so a frequent player cannot
    # dominate a cell mean just by appearing more often.
    cell_rows = (
        frame.groupby(["season_id", "league", "player_id"])
        .agg(vaep=("vaep", "sum"), minutes=("minutes", "sum"))
        .reset_index()
    )
    cell_rows["vaep_per90_raw"] = (
        cell_rows["vaep"] / cell_rows["minutes"].clip(lower=1e-9) * 90.0
    )
    global_mean = float(cell_rows["vaep_per90_raw"].mean())
    cell_players = cell_rows.groupby(["season_id", "league"])["player_id"].nunique()
    cell_mean = cell_rows.groupby(["season_id", "league"])["vaep_per90_raw"].mean()
    supported = {
        cell: float(cell_mean[cell] - global_mean)
        for cell in cell_players.index
        if int(cell_players[cell]) >= min_players
    }
    if len(supported) < 2:
        return {}
    # Shrink each deviation toward zero by cell support: a barely
    # supported cell moves the forecast only a little.
    out = {}
    for cell, dev in supported.items():
        n = int(cell_players[cell])
        out[cell] = dev * n / (n + min_players)
    return out


def forecast_raw(agg: pd.DataFrame) -> pd.Series:
    """Baseline: observed per-90, no shrinkage."""
    return pd.Series(
        agg["vaep_per90_raw"].to_numpy(),
        index=agg["player_id"].to_numpy(),
        name="raw",
    )


def forecast_group_mean(agg: pd.DataFrame, targets: pd.Series) -> pd.Series:
    """Baseline: constant group target, no per-player signal."""
    return pd.Series(
        targets.reindex(agg["player_id"]).to_numpy(dtype=float),
        index=agg["player_id"].to_numpy(),
        name="group_mean",
    )


def forecast_fixed_shrink(
    agg: pd.DataFrame, targets: pd.Series, k: float = FIXED_SHRINK_K
) -> pd.Series:
    """Baseline: the incumbent shrinkage, minutes / (minutes + k).

    At k = 900 with plain position-group targets this reproduces
    ratings.build_ratings exactly.
    """
    raw = agg["vaep_per90_raw"].to_numpy(dtype=float)
    tgt = targets.reindex(agg["player_id"]).to_numpy(dtype=float)
    minutes = agg["minutes"].to_numpy(dtype=float)
    w = minutes / (minutes + k)
    return pd.Series(
        w * raw + (1.0 - w) * tgt,
        index=agg["player_id"].to_numpy(),
        name="fixed_shrink",
    )


def select_shrink_k(
    fit_agg: pd.DataFrame,
    select_agg: pd.DataFrame,
    targets_fit: pd.Series,
    k_grid: tuple[float, ...] = DEFAULT_K_GRID,
) -> tuple[float, dict]:
    """Choose the shrink strength on earlier data only.

    Forecasts are built from the fit window and scored against the
    select window realized per-90 (players present in both). The k
    with the lowest select-window MSE wins; ties go to the smallest k.
    Returns the chosen k and the MSE per k.
    """
    common = fit_agg.set_index("player_id").index.intersection(
        select_agg.set_index("player_id").index
    )
    fit = fit_agg.set_index("player_id").loc[common]
    sel = select_agg.set_index("player_id").loc[common]
    realized = sel["vaep_per90_raw"].to_numpy(dtype=float)
    scores = {}
    for k in k_grid:
        fc = forecast_fixed_shrink(
            fit.reset_index(), targets_fit.reindex(fit.index), k=float(k)
        )
        pred = fc.reindex(fit.index).to_numpy(dtype=float)
        scores[float(k)] = float(np.mean((pred - realized) ** 2))
    best = min(scores, key=lambda k: (scores[k], k))
    return best, scores


def forecast_tuned_shrink(
    agg: pd.DataFrame, targets: pd.Series, k: float
) -> pd.Series:
    """Empirical-Bayes tuned shrink: fixed-shrink form at the tuned k."""
    out = forecast_fixed_shrink(agg, targets, k=float(k))
    out.name = "empirical_bayes"
    return out


def select_kappa(
    tuned: pd.Series,
    targets: pd.Series,
    realized: pd.Series,
    kappa_grid: tuple[float, ...] = DEFAULT_KAPPA_GRID,
) -> tuple[float, dict]:
    """Choose the uncertainty blend on earlier data only.

    kappa blends the tuned forecast toward the group target:
    forecast = (1 - kappa) * tuned + kappa * target. The kappa with
    the lowest MSE against the realized per-90 wins.
    """
    idx = tuned.index.intersection(realized.index)
    t = tuned.reindex(idx).to_numpy(dtype=float)
    g = targets.reindex(idx).to_numpy(dtype=float)
    y = realized.reindex(idx).to_numpy(dtype=float)
    scores = {}
    for kappa in kappa_grid:
        pred = (1.0 - float(kappa)) * t + float(kappa) * g
        scores[float(kappa)] = float(np.mean((pred - y) ** 2))
    best = min(scores, key=lambda k: (scores[k], k))
    return best, scores


def forecast_uncertainty_aware(
    tuned: pd.Series, targets: pd.Series, kappa: float
) -> pd.Series:
    """Uncertainty-aware forecast: tuned forecast blended toward target.

    At kappa = 0 this is exactly the tuned-shrink forecast.
    """
    out = (1.0 - float(kappa)) * tuned + float(kappa) * targets.reindex(tuned.index)
    out.name = "uncertainty_aware"
    return out


def score_per90(forecast: pd.Series, realized_agg: pd.DataFrame) -> dict:
    """Held-forward per-player error of a forecast against realized per-90.

    Only players with realized rows are scored; the rest are reported
    by the experiment as missing later appearances, never scored as 0.
    """
    realized = realized_agg.set_index("player_id")["vaep_per90_raw"]
    idx = forecast.index.intersection(realized.index)
    if len(idx) == 0:
        return {"n": 0, "mse": float("nan"), "mae": float("nan")}
    err = forecast.reindex(idx).to_numpy(dtype=float) - realized.reindex(idx).to_numpy(dtype=float)
    return {
        "n": int(len(idx)),
        "mse": float(np.mean(err ** 2)),
        "mae": float(np.mean(np.abs(err))),
    }
