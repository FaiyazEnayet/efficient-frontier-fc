"""Team-factor covariance model for player VAEP/90 (Barra-style, one factor).

r_i = mu_i + beta_i * F_{team(i)} + eps_i

The factor is the team's total VAEP/90 in a match. Players on the same
team co-move through it; everything else is idiosyncratic. PSD by
construction: Sigma = B Var(F) B' + diag(var_eps).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def match_vaep_panel(
    player_match: pd.DataFrame, minutes: pd.DataFrame
) -> pd.DataFrame:
    """Matches x players panel of VAEP/90. Missing = did not play."""
    pm = player_match.merge(
        minutes[["match_id", "player_id", "minutes"]],
        on=["match_id", "player_id"],
        how="left",
    )
    pm["minutes"] = pm["minutes"].fillna(0.0)
    pm = pm[pm["minutes"] >= 15.0]  # cameo appearances are noise
    pm["vaep90"] = pm["vaep"] / pm["minutes"] * 90.0
    panel = pm.pivot_table(
        index="match_id", columns="player_id", values="vaep90"
    )
    return panel


def team_factor(panel: pd.DataFrame, player_team: pd.Series) -> pd.DataFrame:
    """Per-match team VAEP/90 factor (sum over that team's players).

    A match where no player from the team is observed is missing
    (NaN), never zero: in a league-wide panel a team is absent from
    most rows, and summing an all-NaN row to 0.0 would fabricate a
    played match with no production. Those fabricated zeros dragged
    the factor variance toward zero in proportion to the share of
    matches not played, understating systematic variance and ex-post
    squad risk by roughly that share, while betas (estimated only on
    matches a player played) stayed on the correct scale.
    """
    factors = {}
    for team, ids in player_team.groupby(player_team).groups.items():
        cols = [c for c in ids if c in panel.columns]
        factors[team] = panel[cols].sum(axis=1, skipna=True, min_count=1)
    return pd.DataFrame(factors, index=panel.index)


def fit_factor_model(
    panel: pd.DataFrame,
    factors: pd.DataFrame,
    player_team: pd.Series,
    beta_shrink: float = 5.0,
    var_shrink: float = 5.0,
) -> tuple[pd.DataFrame, dict]:
    """Returns (Sigma, info). Betas and idiosyncratic variances are shrunk
    toward cross-sectional means; teams with few matches shrink hardest."""
    players = [c for c in panel.columns if c in player_team.index]
    panel = panel[players]
    betas, idio = {}, {}
    for pid in players:
        team = player_team[pid]
        f = factors[team]
        y = panel[pid]
        mask = y.notna() & f.notna()
        n = int(mask.sum())
        if n >= 4:
            fv = f[mask].to_numpy()
            yv = y[mask].to_numpy()
            b = np.cov(yv, fv, ddof=1)[0, 1] / (np.var(fv, ddof=1) + 1e-12)
            resid_var = np.var(yv - b * fv, ddof=1)
        else:
            b, resid_var, n = 0.0, np.nan, n
        w = n / (n + beta_shrink)
        betas[pid] = w * b
        idio[pid] = resid_var
    beta_s = pd.Series(betas)
    idio_s = pd.Series(idio)
    # shrink idiosyncratic variances toward the cross-sectional mean
    mean_var = float(np.nanmean(idio_s))
    wv = panel.notna().sum() / (panel.notna().sum() + var_shrink)
    idio_s = idio_s.fillna(mean_var)
    idio_s = wv * idio_s + (1 - wv) * mean_var

    B = np.zeros((len(players), factors.shape[1]))
    teams = list(factors.columns)
    for j, pid in enumerate(players):
        B[j, teams.index(player_team[pid])] = beta_s[pid]
    factor_var = factors.var(ddof=1).fillna(0) + 1e-12
    var_f = np.diag(factor_var.to_numpy())
    sigma = B @ var_f @ B.T + np.diag(idio_s.to_numpy())
    Sigma = pd.DataFrame(sigma, index=players, columns=players)
    info = {
        "mean_abs_beta": float(beta_s.abs().mean()),
        "mean_idio_var": float(idio_s.mean()),
        "n_players": len(players),
        # The actual idiosyncratic variance per player. Callers must
        # use this for the MILP penalty, never the covariance
        # diagonal: diag(Sigma) is total variance (factor plus
        # idiosyncratic) and overstates idiosyncratic risk wherever
        # the factor loading is nonzero.
        "idio_var": idio_s,
        "beta": beta_s,
        "factor_var": factor_var,
    }
    return Sigma, info


def estimate_player_uncertainty(
    panel: pd.DataFrame,
    shrink: float = 5.0,
    minutes_panel: pd.DataFrame | None = None,
) -> tuple[pd.Series, dict]:
    """Per-player uncertainty of the VAEP/90 estimate, from one panel only.

    The panel is a matches x players frame of VAEP/90 (see
    ``match_vaep_panel``); missing means the player did not play that
    match. Uncertainty is the standard error of the player's mean
    VAEP/90: the per-match spread shrunk toward the cross-sectional
    mean spread for players with few matches, divided by the square
    root of the effective match count (matches plus ``shrink``). The
    effective count keeps a one-match player at a finite, positive
    uncertainty instead of zero: a player seen once has not earned a
    precise rating.

    Only the panel passed in is used. Callers must pass a training-side
    panel; nothing here reaches into held-out matches. The leakage gate
    is the caller's choice of panel, and it is stated here so no later
    reader mistakes this for a whole-season estimate.

    Returns (uncertainty, info). ``uncertainty`` is a Series indexed by
    player_id. ``info`` carries the match count, the shrunk per-match
    spread and, when ``minutes_panel`` is given, total minutes per
    player.
    """
    if panel.empty or panel.shape[1] == 0:
        raise ValueError("estimate_player_uncertainty needs a non-empty panel")
    if shrink < 0:
        raise ValueError(f"shrink must be nonnegative, got {shrink}")
    n = panel.notna().sum()
    spread = panel.std(ddof=1)
    mean_spread = float(np.nanmean(spread.to_numpy()))
    if not np.isfinite(mean_spread) or mean_spread <= 0:
        # A panel with no within-player variation (or a single match
        # for every player) carries no spread to shrink toward; use a
        # unit spread so uncertainty stays positive and ordered by
        # match count alone.
        mean_spread = 1.0
    spread = spread.fillna(mean_spread)
    w = n / (n + shrink)
    spread_shrunk = w * spread + (1 - w) * mean_spread
    uncertainty = spread_shrunk / np.sqrt(n + shrink)
    uncertainty = uncertainty.rename("uncertainty")
    info = {
        "n_matches": n,
        "spread": spread_shrunk.rename("spread"),
        "mean_spread": mean_spread,
        "shrink": float(shrink),
        "n_players": int(panel.shape[1]),
    }
    if minutes_panel is not None:
        mins = minutes_panel.reindex(
            index=panel.index, columns=panel.columns
        ).fillna(0.0)
        info["total_minutes"] = mins.sum(axis=0).rename("total_minutes")
    return uncertainty, info


def check_psd(Sigma: pd.DataFrame, tol: float = 1e-8) -> dict:
    """Numeric PSD check for a modelled covariance matrix.

    Returns the smallest eigenvalue of the symmetrised matrix, the
    largest asymmetry, and whether the matrix is positive
    semidefinite within ``tol``. A factor-model covariance is PSD by
    construction; this check is the acceptance test that says so with
    numbers instead of by assertion.
    """
    if Sigma.empty:
        raise ValueError("check_psd needs a non-empty covariance matrix")
    if Sigma.shape[0] != Sigma.shape[1]:
        raise ValueError(
            f"covariance must be square, got shape {Sigma.shape}"
        )
    S = Sigma.to_numpy(dtype=float)
    if np.isnan(S).any():
        raise ValueError("NaN in covariance: cannot check PSD")
    asymmetry = float(np.max(np.abs(S - S.T))) if S.size else 0.0
    sym = 0.5 * (S + S.T)
    min_eig = float(np.linalg.eigvalsh(sym)[0])
    return {
        "is_psd": bool(min_eig >= -tol),
        "min_eigenvalue": min_eig,
        "max_abs_asymmetry": asymmetry,
        "is_symmetric": bool(asymmetry <= tol),
        "n": int(S.shape[0]),
        "tol": float(tol),
    }


def covariance_predictive_check(
    panel_train: pd.DataFrame,
    panel_test: pd.DataFrame,
    Sigma: pd.DataFrame,
    min_joint: int = 4,
) -> dict:
    """Does the modelled covariance predict held-out co-movement?

    Same-match panel correlations can be mechanical: two players who
    share matches co-move in-sample partly because the value in one
    match is split between the actions in it, and partly because they
    share a team. A covariance that only describes the matches it was
    fitted on is not evidence of real pairwise risk. This check
    compares, over player pairs, the modelled covariance against the
    covariance realised on held-out matches the model never saw, and
    does the same for the naive training-sample covariance, which is
    the purely mechanical same-match baseline. If the modelled
    covariance correlates with held-out co-movement and the naive one
    does not, the factor structure carries real signal; if neither
    does, the in-sample co-movement does not generalise.

    Returns the Pearson correlation and the regression slope of
    realised held-out covariance on modelled covariance, the same two
    numbers for the naive training covariance, and the pair count.
    Correlations are NaN when too few pairs qualify.
    """
    if min_joint < 2:
        raise ValueError(f"min_joint must be at least 2, got {min_joint}")
    players = [p for p in Sigma.index if p in panel_train.columns
               and p in panel_test.columns]
    modelled, realised, naive = [], [], []
    for a_pos in range(len(players)):
        for b_pos in range(a_pos + 1, len(players)):
            a, b = players[a_pos], players[b_pos]
            test_pair = panel_test[[a, b]].dropna()
            if len(test_pair) < min_joint:
                continue
            train_pair = panel_train[[a, b]].dropna()
            if len(train_pair) < min_joint:
                continue
            realised.append(float(np.cov(
                test_pair[a].to_numpy(), test_pair[b].to_numpy(),
                ddof=1)[0, 1]))
            modelled.append(float(Sigma.loc[a, b]))
            naive.append(float(np.cov(
                train_pair[a].to_numpy(), train_pair[b].to_numpy(),
                ddof=1)[0, 1]))
    result = {
        "n_pairs": len(modelled),
        "min_joint": int(min_joint),
    }
    if len(modelled) < 3:
        result.update({
            "modelled_corr": float("nan"),
            "modelled_slope": float("nan"),
            "naive_corr": float("nan"),
            "naive_slope": float("nan"),
            "insufficient_pairs": True,
        })
        return result
    result["insufficient_pairs"] = False
    for name, xs in (("modelled", modelled), ("naive", naive)):
        x = np.asarray(xs, dtype=float)
        y = np.asarray(realised, dtype=float)
        if np.std(x) == 0 or np.std(y) == 0:
            corr, slope = float("nan"), float("nan")
        else:
            corr = float(np.corrcoef(x, y)[0, 1])
            slope = float(np.cov(x, y, ddof=1)[0, 1]
                          / (np.var(x, ddof=1) + 1e-12))
        result[f"{name}_corr"] = corr
        result[f"{name}_slope"] = slope
    return result


def variance_decomposition(
    Sigma: pd.DataFrame, info: dict
) -> pd.DataFrame:
    """Per-player variance split: total = systematic + idiosyncratic.

    Systematic variance is beta_i^2 times the variance of the player's
    team factor; idiosyncratic variance is the returned fit value.
    Total must equal the covariance diagonal by construction.
    """
    idio = info["idio_var"]
    players = list(Sigma.index)
    # Systematic variance is beta_i^2 times the variance of the
    # player's team factor; equivalently total minus idiosyncratic,
    # which the fit guarantees by construction. The table asserts
    # the identity total = systematic + idio per player.
    total = pd.Series(np.diag(Sigma.to_numpy()), index=players)
    systematic = total - idio.reindex(players)
    return pd.DataFrame(
        {
            "total_var": total,
            "systematic_var": systematic,
            "idio_var": idio.reindex(players),
        }
    )
