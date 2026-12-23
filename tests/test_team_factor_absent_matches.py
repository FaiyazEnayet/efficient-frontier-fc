"""Team factor in matches the team did not play is missing, not zero.

In a 20-team league each team plays 38 of 380 matches, so a league-wide
panel has a team absent from about 90% of rows. Summing an all-NaN row
with skipna gives exactly 0.0, which reads as "the team played and
produced nothing". The factor variance then mixes those fabricated
zeros with real match totals and understates systematic variance by
roughly the share of matches played (about tenfold), so the reported
factor covariance and ex-post squad risk were far too small even though
betas, estimated only on matches a player actually played, were on the
correct scale.
"""

import numpy as np
import pandas as pd
import pytest

from effc.ratings.covariance import fit_factor_model, team_factor


def _league_panel():
    """100 league matches; team A plays 10, team B plays 10, rest neither.

    Player values are exact loadings on the team total with no noise, so
    the correct factor variance and systematic variance are known in
    closed form.
    """
    rng = np.random.default_rng(1)
    panel = pd.DataFrame(
        index=range(100), columns=[11, 12, 21, 22], dtype=float
    )
    factor_a = rng.normal(0.0, 2.0, 10)
    factor_b = rng.normal(0.0, 2.0, 10)
    panel.loc[0:9, 11] = 0.8 * factor_a
    panel.loc[0:9, 12] = 0.2 * factor_a
    panel.loc[10:19, 21] = 0.9 * factor_b
    panel.loc[10:19, 22] = 0.1 * factor_b
    player_team = pd.Series({11: "A", 12: "A", 21: "B", 22: "B"})
    return panel, player_team, factor_a, factor_b


def test_absent_team_factor_is_missing_not_zero():
    panel, player_team, factor_a, _ = _league_panel()
    factors = team_factor(panel, player_team)
    # Matches 20-99 involve neither team; team B's matches are absent
    # for team A too. All 90 must be missing, never a fabricated 0.0.
    assert factors["A"].isna().sum() == 90
    assert factors["B"].isna().sum() == 90
    assert not (factors["A"].dropna() == 0.0).any()
    # Matches the team did play keep the exact summed total.
    np.testing.assert_allclose(
        factors["A"].dropna().to_numpy(), factor_a
    )


def test_factor_variance_uses_played_matches_only():
    panel, player_team, factor_a, factor_b = _league_panel()
    factors = team_factor(panel, player_team)
    Sigma, info = fit_factor_model(panel, factors, player_team)
    assert info["factor_var"]["A"] == pytest.approx(
        np.var(factor_a, ddof=1), rel=1e-9
    )
    assert info["factor_var"]["B"] == pytest.approx(
        np.var(factor_b, ddof=1), rel=1e-9
    )
    # Beta is the shrunk slope on played matches: 0.8 * 10 / (10 + 5).
    assert info["beta"][11] == pytest.approx(0.8 * 10 / 15, rel=1e-9)
    # Systematic variance is beta^2 times the played-match factor
    # variance, not the roughly tenfold smaller zero-filled variance.
    systematic = Sigma.loc[11, 11] - info["idio_var"][11]
    assert systematic == pytest.approx(
        info["beta"][11] ** 2 * np.var(factor_a, ddof=1), rel=1e-9
    )
    zero_filled_var = np.var(
        np.concatenate([factor_a, np.zeros(90)]), ddof=1
    )
    assert systematic > 5 * info["beta"][11] ** 2 * zero_filled_var
    # The covariance stays PSD and the noiseless players keep near-zero
    # idiosyncratic variance, so the MILP risk penalty is untouched.
    assert np.linalg.eigvalsh(Sigma.to_numpy()).min() >= -1e-10
    assert info["idio_var"][11] == pytest.approx(0.0, abs=1e-12)


def test_team_with_no_observed_players_is_all_missing():
    panel, player_team, _, _ = _league_panel()
    player_team = pd.concat([player_team, pd.Series({31: "C"})])
    factors = team_factor(panel, player_team)
    assert factors["C"].isna().all()
