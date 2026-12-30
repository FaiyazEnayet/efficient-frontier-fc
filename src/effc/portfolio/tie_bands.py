"""Bootstrap confidence bands and statistical tie-bands on the frontier.

Evaluates the sampling uncertainty of exact MILP squads selected along a
wage budget grid (``effc.portfolio.portfolio.select_squad``). Because
different budgets are scored on the same paired bootstrap value draws,
common match-level variance cancels when comparing two squads:

- ``bootstrap_player_values`` produces paired ``(n_boot, n_players)``
  value draws using either match-level cluster resampling (when
  ``player_match_df`` is supplied) or parametric Gaussian draws from a
  per-player standard error column (``uncertainty_col``).
- ``compute_frontier_tie_bands`` solves the exact MILP at each feasible
  budget, computes percentile confidence bands on total squad value, and
  flags pairs of squads whose paired difference CI contains zero as
  statistically tied.
- ``flag_tied_budgets`` returns sorted ``(budget_a, budget_b)`` pairs
  that are statistically indistinguishable at level ``alpha``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from effc.analysis.frontier_diagnostics import jaccard
from effc.portfolio.portfolio import POS_QUOTA, select_squad


@dataclass(frozen=True)
class FrontierBand:
    """Bootstrap confidence band for one optimal frontier squad."""

    budget: float
    wage_bill: float
    point_value: float
    boot_mean: float
    boot_std: float
    ci_lower: float
    ci_upper: float
    alpha: float
    n_players: int
    player_ids: tuple[str, ...]


@dataclass(frozen=True)
class TiePair:
    """Paired bootstrap comparison between two frontier squads."""

    budget_a: float
    budget_b: float
    value_diff: float
    ci_lower: float
    ci_upper: float
    p_b_gt_a: float
    is_tied: bool
    jaccard: float


@dataclass
class TieBandResult:
    """Frontier confidence bands, pairwise tie tests, and tie groups."""

    bands: list[FrontierBand] = field(default_factory=list)
    ties: list[TiePair] = field(default_factory=list)
    tie_groups: list[tuple[float, ...]] = field(default_factory=list)
    infeasible_budgets: list[float] = field(default_factory=list)
    n_boot: int = 0
    alpha: float = 0.05

    def to_dataframe(self) -> pd.DataFrame:
        rows = [
            {
                "budget": b.budget,
                "wage_bill": b.wage_bill,
                "point_value": b.point_value,
                "boot_mean": b.boot_mean,
                "boot_std": b.boot_std,
                "ci_lower": b.ci_lower,
                "ci_upper": b.ci_upper,
                "alpha": b.alpha,
                "n_players": b.n_players,
            }
            for b in self.bands
        ]
        return pd.DataFrame(rows)

    def ties_dataframe(self) -> pd.DataFrame:
        rows = [
            {
                "budget_a": t.budget_a,
                "budget_b": t.budget_b,
                "value_diff": t.value_diff,
                "ci_lower": t.ci_lower,
                "ci_upper": t.ci_upper,
                "p_b_gt_a": t.p_b_gt_a,
                "is_tied": t.is_tied,
                "jaccard": t.jaccard,
            }
            for t in self.ties
        ]
        return pd.DataFrame(rows)


def _validate_boot_params(n_boot: int, alpha: float) -> tuple[int, float]:
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or n_boot < 10:
        raise ValueError(f"n_boot must be an integer >= 10, got {n_boot}")
    a = float(alpha)
    if not np.isfinite(a) or not 0.0 < a < 1.0:
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}")
    return int(n_boot), a


def _cluster_bootstrap_draws(
    player_ids: list[str],
    point_values: np.ndarray,
    player_match_df: pd.DataFrame,
    n_boot: int,
    seed: int,
) -> np.ndarray:
    required = {"player_id", "match_id", "vaep", "minutes"}
    missing = required - set(player_match_df.columns)
    if missing:
        raise ValueError(
            f"player_match_df is missing required columns: {sorted(missing)}"
        )
    if player_match_df.empty:
        raise ValueError("player_match_df must be non-empty")

    pmv = player_match_df.copy()
    pmv["player_id"] = pmv["player_id"].astype(str)
    id_to_col = {pid: idx for idx, pid in enumerate(player_ids)}
    pmv = pmv[pmv["player_id"].isin(id_to_col)]
    if pmv.empty:
        raise ValueError("player_match_df has no matching player_ids in ratings")

    match_ids = np.array(sorted(pmv["match_id"].unique()))
    n_matches = len(match_ids)
    match_to_row = {mid: idx for idx, mid in enumerate(match_ids)}
    n_players = len(player_ids)

    vaep_mat = np.zeros((n_matches, n_players), dtype=float)
    mins_mat = np.zeros((n_matches, n_players), dtype=float)

    for row in pmv.itertuples(index=False):
        r = match_to_row[row.match_id]
        c = id_to_col[row.player_id]
        vaep_mat[r, c] += float(row.vaep)
        mins_mat[r, c] += float(row.minutes)

    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, n_players), dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_matches, size=n_matches)
        weights = np.bincount(idx, minlength=n_matches).astype(float)
        num = weights @ vaep_mat
        den = weights @ mins_mat
        valid = den > 0.0
        rate = point_values.copy()
        rate[valid] = 90.0 * num[valid] / den[valid]
        draws[b] = rate
    return draws


def _gaussian_bootstrap_draws(
    point_values: np.ndarray,
    uncertainties: np.ndarray,
    n_boot: int,
    seed: int,
) -> np.ndarray:
    if not np.isfinite(uncertainties).all() or (uncertainties < 0.0).any():
        raise ValueError("uncertainty values must be finite and nonnegative")
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(size=(n_boot, len(point_values)))
    return point_values[None, :] + noise * uncertainties[None, :]


def bootstrap_player_values(
    ratings: pd.DataFrame,
    *,
    n_boot: int = 500,
    seed: int = 0,
    value_col: str = "vaep_per90",
    uncertainty_col: str | None = None,
    player_match_df: pd.DataFrame | None = None,
) -> tuple[list[str], np.ndarray]:
    """Generate paired ``(n_boot, n_players)`` player-value draws.

    Uses match-level cluster resampling when ``player_match_df`` is
    given (preserving cross-player covariance within a match). Otherwise
    uses Gaussian draws parameterized by ``uncertainty_col``.
    """
    n_boot, _ = _validate_boot_params(n_boot, 0.05)
    if "player_id" not in ratings.columns:
        raise ValueError("ratings must carry a player_id column")
    if value_col not in ratings.columns:
        raise ValueError(f"ratings is missing value column {value_col!r}")
    if ratings.empty:
        raise ValueError("ratings must be non-empty")

    player_ids = ratings["player_id"].astype(str).tolist()
    point_values = ratings[value_col].to_numpy(dtype=float)
    if not np.isfinite(point_values).all():
        raise ValueError(f"{value_col} must contain only finite values")

    if player_match_df is not None:
        draws = _cluster_bootstrap_draws(
            player_ids, point_values, player_match_df, n_boot=n_boot, seed=seed
        )
        return player_ids, draws

    if uncertainty_col is not None:
        if uncertainty_col not in ratings.columns:
            raise ValueError(f"ratings is missing {uncertainty_col!r}")
        unc = ratings[uncertainty_col].to_numpy(dtype=float)
        draws = _gaussian_bootstrap_draws(point_values, unc, n_boot=n_boot, seed=seed)
        return player_ids, draws

    raise ValueError(
        "supply either player_match_df for match resampling or uncertainty_col"
    )


def _connected_tie_groups(
    budgets: list[float], ties: list[TiePair]
) -> list[tuple[float, ...]]:
    parent = {b: b for b in budgets}

    def find(x: float) -> float:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: float, b: float) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for t in ties:
        if t.is_tied:
            union(t.budget_a, t.budget_b)

    groups: dict[float, list[float]] = {}
    for b in budgets:
        groups.setdefault(find(b), []).append(b)
    return [tuple(sorted(g)) for g in sorted(groups.values(), key=lambda g: g[0])]


def compute_frontier_tie_bands(
    ratings: pd.DataFrame,
    budgets,
    *,
    squad_size: int = 23,
    quota: dict[str, int] | None = None,
    gamma: float = 0.0,
    idio_var: pd.Series | None = None,
    value_col: str = "vaep_per90",
    uncertainty_col: str | None = None,
    player_match_df: pd.DataFrame | None = None,
    draws: np.ndarray | None = None,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 0,
    compare_all_pairs: bool = False,
) -> TieBandResult:
    """Compute bootstrap confidence bands and tie-bands on the frontier.

    Solves the exact MILP at each budget, scores every selected squad on
    the same paired bootstrap value draws, and flags pairs whose
    ``(1 - alpha)`` paired difference interval includes zero.
    """
    n_boot, alpha = _validate_boot_params(n_boot, alpha)
    if "player_id" not in ratings.columns:
        raise ValueError("ratings must carry a player_id column")
    budget_grid = sorted(set(float(b) for b in budgets))
    if not budget_grid:
        raise ValueError("budgets must be non-empty")

    player_ids = ratings["player_id"].astype(str).tolist()
    id_to_col = {pid: idx for idx, pid in enumerate(player_ids)}

    if draws is not None:
        boot_mat = np.asarray(draws, dtype=float)
        if boot_mat.ndim != 2 or boot_mat.shape[1] != len(player_ids):
            raise ValueError(
                f"draws must have shape (n_boot, {len(player_ids)}), "
                f"got {boot_mat.shape}"
            )
        if boot_mat.shape[0] < 10 or not np.isfinite(boot_mat).all():
            raise ValueError("draws must be finite with at least 10 rows")
        n_boot = int(boot_mat.shape[0])
    else:
        _, boot_mat = bootstrap_player_values(
            ratings,
            n_boot=n_boot,
            seed=seed,
            value_col=value_col,
            uncertainty_col=uncertainty_col,
            player_match_df=player_match_df,
        )

    resolved_quota = quota if quota is not None else POS_QUOTA
    lo_q = alpha / 2.0
    hi_q = 1.0 - alpha / 2.0

    bands: list[FrontierBand] = []
    squad_draws: list[np.ndarray] = []
    infeasible: list[float] = []

    for b in budget_grid:
        try:
            squad = select_squad(
                ratings,
                b,
                squad_size=squad_size,
                quota=resolved_quota,
                gamma=gamma,
                idio_var=idio_var,
                value_col=value_col,
            )
        except RuntimeError:
            infeasible.append(b)
            continue
        sel_ids = tuple(sorted(squad["player_id"].astype(str)))
        cols = [id_to_col[pid] for pid in sel_ids]
        vals = boot_mat[:, cols].sum(axis=1)
        squad_draws.append(vals)
        bands.append(
            FrontierBand(
                budget=b,
                wage_bill=float(squad["wage_eur"].sum()),
                point_value=float(squad[value_col].sum()),
                boot_mean=float(np.mean(vals)),
                boot_std=float(np.std(vals, ddof=1)),
                ci_lower=float(np.quantile(vals, lo_q)),
                ci_upper=float(np.quantile(vals, hi_q)),
                alpha=alpha,
                n_players=len(squad),
                player_ids=sel_ids,
            )
        )

    ties: list[TiePair] = []
    n_bands = len(bands)
    pairs = (
        [(i, j) for i in range(n_bands) for j in range(i + 1, n_bands)]
        if compare_all_pairs
        else [(i, i + 1) for i in range(n_bands - 1)]
    )
    for i, j in pairs:
        ba, bb = bands[i], bands[j]
        diff_draws = squad_draws[j] - squad_draws[i]
        d_lo = float(np.quantile(diff_draws, lo_q))
        d_hi = float(np.quantile(diff_draws, hi_q))
        ties.append(
            TiePair(
                budget_a=ba.budget,
                budget_b=bb.budget,
                value_diff=bb.point_value - ba.point_value,
                ci_lower=d_lo,
                ci_upper=d_hi,
                p_b_gt_a=float(np.mean(diff_draws > 0.0)),
                is_tied=bool(d_lo <= 0.0 <= d_hi),
                jaccard=jaccard(ba.player_ids, bb.player_ids),
            )
        )

    tie_groups = _connected_tie_groups([b.budget for b in bands], ties)
    return TieBandResult(
        bands=bands,
        ties=ties,
        tie_groups=tie_groups,
        infeasible_budgets=infeasible,
        n_boot=n_boot,
        alpha=alpha,
    )


def flag_tied_budgets(result: TieBandResult) -> list[tuple[float, float]]:
    """Return sorted ``(budget_a, budget_b)`` pairs flagged as tied."""
    return sorted(
        (t.budget_a, t.budget_b) for t in result.ties if t.is_tied
    )
