"""Team-factor loadings must not regress a player on himself.

The team factor is the sum of teammates' VAEP/90. Regressing player
i on a total that includes player i gives cov(y_i, F) = var(y_i) +
cov(y_i, teammates), so every player loads positively on team risk
even when teammates are mutually independent, and the loading grows
with his own variance. With 11 independent teammates of unit
variance the old fit reported mean pairwise covariance about 0.09
(theory 1/11) and overstated the variance of the 11-player sum by
about 90%. Loadings are now estimated against the leave-one-out
teammate total, on a latent factor with unit variance, so
independent teammates get loadings near zero and known loadings are
recovered on the scale Sigma = B B' + diag(idio) states.
"""

import numpy as np
import pandas as pd

from effc.ratings.covariance import fit_factor_model, team_factor


def _fit(panel, teams):
    return fit_factor_model(panel, team_factor(panel, teams), teams)


def test_independent_teammates_get_no_systematic_covariance():
    rng = np.random.default_rng(0)
    panel = pd.DataFrame(rng.normal(size=(2000, 11)), columns=range(11))
    teams = pd.Series({i: "A" for i in range(11)})
    Sigma, info = _fit(panel, teams)
    off = Sigma.to_numpy()[~np.eye(11, dtype=bool)]
    assert np.mean(np.abs(off)) < 0.02
    # Variance of the 11-player sum is the sum of the variances.
    assert abs(Sigma.to_numpy().sum() - 11.0) < 1.65
    assert info["beta"].abs().mean() < 0.1
    # Idiosyncratic variance keeps essentially all of the variance.
    assert info["idio_var"].mean() > 0.85


def test_high_variance_player_gets_no_fabricated_loading():
    rng = np.random.default_rng(2)
    y = rng.normal(size=(2000, 11)) * np.array([2.0] + [0.5] * 10)
    panel = pd.DataFrame(y, columns=range(11))
    teams = pd.Series({i: "A" for i in range(11)})
    Sigma, info = _fit(panel, teams)
    # Independent of his teammates: no systematic covariance with
    # them, however large his own variance is.
    assert abs(info["beta"][0]) < 0.5
    assert np.mean(np.abs(Sigma.to_numpy()[0, 1:])) < 0.05


def test_known_loadings_recovered_on_latent_scale():
    rng = np.random.default_rng(1)
    factor = rng.normal(0.0, 2.0, 500)
    panel = pd.DataFrame({11: 0.8 * factor, 12: 0.2 * factor})
    teams = pd.Series({11: "A", 12: "A"})
    Sigma, info = _fit(panel, teams)
    var_f = np.var(factor, ddof=1)
    # Latent factor has unit variance; loadings carry the scale.
    assert info["factor_var"]["A"] == 1.0
    assert info["beta"][11] / info["beta"][12] == np.float64(4.0) or \
        abs(info["beta"][11] / info["beta"][12] - 4.0) < 0.4
    assert abs(Sigma.loc[11, 12] - 0.16 * var_f) < 0.05 * var_f
    assert abs(Sigma.loc[11, 11] - 0.64 * var_f) < 0.08 * var_f
    assert info["idio_var"][11] < 0.05 * var_f


def test_single_player_team_has_no_systematic_risk():
    rng = np.random.default_rng(3)
    panel = pd.DataFrame({11: rng.normal(size=200)})
    teams = pd.Series({11: "A"})
    Sigma, info = _fit(panel, teams)
    assert info["beta"][11] == 0.0
    assert abs(Sigma.loc[11, 11] - panel[11].var(ddof=1)) < 0.05


def test_sparse_players_do_not_poison_sigma_with_nan():
    # A player seen once (variance undefined) or never must not turn
    # the whole covariance NaN through the loading cap: sparse
    # players get loading zero and Sigma stays finite and PSD.
    rng = np.random.default_rng(4)
    panel = pd.DataFrame(rng.normal(size=(200, 5)), columns=range(5))
    panel[5] = np.nan
    panel.loc[0, 5] = 1.5  # one observation: var is NaN
    panel[6] = np.nan  # never observed
    teams = pd.Series({i: "A" for i in range(7)})
    Sigma, info = _fit(panel, teams)
    assert np.isfinite(Sigma.to_numpy()).all()
    assert np.isfinite(info["beta"].to_numpy()).all()
    assert np.isfinite(info["idio_var"].to_numpy()).all()
    assert info["beta"][5] == 0.0
    assert info["beta"][6] == 0.0
    # Sparse players carry no systematic covariance with teammates.
    assert (Sigma.loc[5, :4] == 0.0).all()
    assert (Sigma.loc[6, :4] == 0.0).all()
    eig = np.linalg.eigvalsh(Sigma.to_numpy())
    assert eig.min() >= -1e-10
