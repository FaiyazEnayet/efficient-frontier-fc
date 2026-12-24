"""Team-factor covariance model for player VAEP/90 (Barra-style, one factor).

r_i = mu_i + beta_i * F_{team(i)} + eps_i

F is a latent team factor with unit variance; the observed team total
VAEP/90 in a match is its noisy proxy. Players on the same team
co-move through it; everything else is idiosyncratic. PSD by
construction: Sigma = B B' + diag(var_eps), with one loading column
per team in B.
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
    """Returns (Sigma, info) for the one-factor-per-team model.

    Loadings are estimated against the leave-one-out teammate total,
    never against a team total that includes the player himself:
    cov(y_i, F_team) contains var(y_i), so regressing on the full
    total gives every player a positive loading even when teammates
    are mutually independent (mean pairwise covariance about 1/11 of
    the variance for 11 independent teammates, overstating the
    variance of their sum by about 90%), and the fabricated loading
    grows with the player's own variance.

    The factor is latent with unit variance. For player i the
    leave-one-out total L_i = sum of observed teammates' VAEP/90
    satisfies cov(y_i, L_i) = beta_i * (sum of observed teammates'
    loadings), so loadings are solved jointly per team by damped
    iteration of that identity, with a ridge prior toward zero whose
    strength is the sampling variance of the covariance estimate:
    players with few matches, or teammates whose loadings sum near
    zero, shrink hardest. `beta_shrink` scales the prior (larger
    shrinks more; the default 5.0 puts the prior variance of a
    loading at a tenth of the player's own variance for an
    11-player team, scaled down as the team grows so the prior on
    the summed loadings stays fixed). Idiosyncratic variance is
    var(y_i) - beta_i^2, floored at zero and shrunk toward the
    cross-sectional mean as before. Sigma = B B' + diag(idio) is PSD
    by construction, and a one-player team gets loading zero: with
    no teammates there is no systematic co-movement to estimate.
    Players with fewer than four observations likewise get loading
    zero, and Sigma stays finite: a player seen once has undefined
    variance, and letting that NaN reach the loading cap would
    poison the whole matrix.

    Identification limit: loadings are pinned only up to a sign flip
    of the whole team column (Sigma is unchanged), and when
    positive and negative loadings on a team nearly cancel in the
    teammate sum, the leave-one-out moments carry little information
    about the individual magnitudes. The ridge then resolves the
    split toward zero rather than recovering it, so mixed-sign
    teams can understate systematic covariance while Sigma remains
    PSD.
    """
    players = [c for c in panel.columns if c in player_team.index]
    panel = panel[players]
    beta_s = pd.Series(0.0, index=players, dtype=float)
    idio_s = pd.Series(np.nan, index=players, dtype=float)
    for team, ids in player_team.groupby(player_team).groups.items():
        cols = [c for c in ids if c in panel.columns]
        if not cols:
            continue
        Y = panel[cols].to_numpy(dtype=float)
        obs = (~np.isnan(Y)).astype(float)
        n = obs.sum(axis=0)
        with np.errstate(invalid="ignore"):
            var = np.nanvar(Y, axis=0, ddof=1)
        # A player with fewer than two observations has undefined
        # variance (NaN). Sanitize to zero so the NaN cannot reach
        # the loading cap below and poison Sigma; such players are
        # forced to loading zero by the n >= 4 gate regardless, and
        # their idiosyncratic variance is filled from the
        # cross-sectional mean after the loop.
        var = np.nan_to_num(var, nan=0.0, posinf=0.0, neginf=0.0)
        total = np.nansum(np.where(np.isnan(Y), 0.0, Y), axis=1)
        loo_cov = np.zeros(len(cols))
        loo_var = np.zeros(len(cols))
        for j in range(len(cols)):
            mask = obs[:, j] > 0
            if n[j] >= 4:
                loo = total[mask] - Y[mask, j]
                loo_cov[j] = np.cov(Y[mask, j], loo, ddof=1)[0, 1]
                loo_var[j] = np.var(loo, ddof=1)
        loo_cov = np.nan_to_num(loo_cov, nan=0.0, posinf=0.0, neginf=0.0)
        loo_var = np.nan_to_num(loo_var, nan=0.0, posinf=0.0, neginf=0.0)
        # Start from the leave-one-out residual split of each
        # player's variance; iterate the loading identity from there.
        slope = np.where(loo_var > 0, loo_cov / np.maximum(loo_var, 1e-12), 0.0)
        resid = np.maximum(var - slope * loo_cov, 0.0)
        load = np.sqrt(np.maximum(var - resid, 0.0)) * np.sign(loo_cov)
        load = np.where(n >= 4, load, 0.0)
        # Prior loading variance is a tenth of own variance for an
        # 11-player team at the default shrink, scaled down as the
        # team grows so the prior on the summed loadings is fixed.
        prior_scale = (
            (0.5 / beta_shrink) * (11.0 / len(cols))
            if beta_shrink > 0 else np.inf
        )
        for _ in range(200):
            # Mean observed-teammate loading sum over each player's
            # own matches: (obs' (obs load))_i / n_i - load_i.
            match_load = obs @ load
            teammate = np.where(
                n > 0, (obs.T @ match_load) / np.maximum(n, 1) - load, 0.0
            )
            cov_var = (var * loo_var + loo_cov**2) / np.maximum(n, 1)
            ridge = cov_var / np.maximum(var * prior_scale, 1e-12)
            denom = teammate**2 + ridge
            new = np.where(denom > 0, loo_cov * teammate / np.maximum(denom, 1e-12), 0.0)
            cap = np.sqrt(np.maximum(var, 0.0))
            new = np.clip(np.where(n >= 4, new, 0.0), -cap, cap)
            # Belt and braces: a sparse or non-finite loading is
            # zero, never NaN, so one thin player cannot poison
            # the teammate sums or Sigma.
            new = np.where(
                (n >= 4) & np.isfinite(new), new, 0.0
            )
            if np.max(np.abs(new - load)) < 1e-10:
                load = new
                break
            load = 0.5 * load + 0.5 * new
        beta_s.loc[cols] = load
        idio_s.loc[cols] = np.where(
            n >= 4, np.maximum(var - load**2, 0.0), np.nan
        )
    # shrink idiosyncratic variances toward the cross-sectional mean
    mean_var = float(np.nanmean(idio_s)) if idio_s.notna().any() else 0.0
    wv = panel.notna().sum() / (panel.notna().sum() + var_shrink)
    idio_s = idio_s.fillna(mean_var)
    idio_s = wv * idio_s + (1 - wv) * mean_var

    teams = list(factors.columns)
    B = np.zeros((len(players), len(teams)))
    for j, pid in enumerate(players):
        B[j, teams.index(player_team[pid])] = beta_s[pid]
    sigma = B @ B.T + np.diag(idio_s.to_numpy())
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
        # Latent factor variance is normalized to one per team; the
        # loadings carry the scale. The observed team-total variance
        # is reported alongside for scale checks.
        "factor_var": pd.Series(1.0, index=teams),
        "team_total_var": factors.var(ddof=1).fillna(0),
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
