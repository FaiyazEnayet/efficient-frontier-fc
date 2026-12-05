"""Stage 3 efficient-frontier-fc U10 part 1: uncertainty estimation,
the lower-confidence-bound objective and the kappa harness.

Part 1 only. It builds the machinery and tests it; it runs no robust
evaluation and claims no robust-selection improvement. The robust
budget reserve, bootstrapped adverse-value scenarios, the tight-budget
test and the cost-of-conservatism report are part 2, which runs on the
machinery built here.

All fixtures are synthetic, built deterministically from a seed. No
real StatsBomb data is involved and no parameter is selected using
held-out data: kappa selection in the harness uses training match
blocks only.
"""

import numpy as np
import pandas as pd
import pytest

from effc.portfolio.portfolio import (
    describe_lcb_objective,
    efficient_frontier,
    select_squad,
)
from effc.ratings.covariance import (
    check_psd,
    covariance_predictive_check,
    estimate_player_uncertainty,
    fit_factor_model,
    team_factor,
)
from effc.research.kappa_comparison import (
    compare_kappa,
    select_kappa_block_cv,
    selection_churn,
)

SEED = 7


def _ratings_fixture():
    """12 players, equal wages, non-binding budget.

    F1 has the highest rate but by far the highest uncertainty; F2 is
    the next-best forward and nearly certain. The flex slot makes the
    kappa = 1 squad drop F1 for F3.
    """
    rows = [
        (1, "GK", 0.10, 0.01), (2, "GK", 0.08, 0.01),
        (3, "DEF", 0.20, 0.01), (4, "DEF", 0.18, 0.01),
        (5, "DEF", 0.15, 0.01),
        (6, "MID", 0.30, 0.01), (7, "MID", 0.28, 0.01),
        (8, "MID", 0.25, 0.01),
        (9, "FWD", 0.50, 0.50), (10, "FWD", 0.40, 0.01),
        (11, "FWD", 0.35, 0.01), (12, "FWD", 0.30, 0.01),
    ]
    ratings = pd.DataFrame(
        rows, columns=["player_id", "pos_group", "vaep_per90", "unc"]
    )
    ratings["wage_eur"] = 10_000.0
    uncertainty = ratings.set_index("player_id")["unc"]
    return ratings, uncertainty


def _quota():
    return {"GK": 1, "DEF": 1, "MID": 1, "FWD": 1}


def _uncertainty_panel():
    """Four players with known match counts and spreads."""
    # Columns are Series on a shared 20-match index, padded with NaN
    # (did not play), so match counts are exactly 20 / 2 / 1 / 20.
    idx = pd.RangeIndex(20)
    return pd.DataFrame(
        {
            "A": pd.Series([0.1, 0.3] * 10, index=idx),
            "B": pd.Series([0.1, 0.3] + [np.nan] * 18, index=idx),
            "C": pd.Series([0.2] + [np.nan] * 19, index=idx),
            "D": pd.Series([0.2] * 20, index=idx),
        }
    )


def _factor_panels(n_matches=60, seed=SEED):
    """Two-team panel with a real team factor, split train/test."""
    rng = np.random.default_rng(seed)
    players = list(range(1, 17))
    teams = pd.Series(
        {p: ("TeamA" if p <= 8 else "TeamB") for p in players},
        name="team",
    )
    beta = pd.Series(
        rng.uniform(0.5, 1.5, size=len(players)), index=players
    )
    skill = pd.Series(
        rng.uniform(0.05, 0.25, size=len(players)), index=players
    )
    rows = {}
    for m in range(1, n_matches + 1):
        factor = {"TeamA": rng.normal(0, 1), "TeamB": rng.normal(0, 1)}
        for p in players:
            if rng.random() < 0.85:
                rows.setdefault(m, {})[p] = (
                    skill[p] + beta[p] * factor[teams[p]]
                    + rng.normal(0, 0.3)
                )
    panel = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    panel.index.name = "match_id"
    train = panel.iloc[: n_matches // 2]
    test = panel.iloc[n_matches // 2:]
    return panel, train, test, teams


def _block_cv_frames(star_in_fold0=False):
    """24-player roster over 20 matches for the kappa block CV."""
    rng = np.random.default_rng(SEED)
    roster = (
        [(i, "GK") for i in (1, 2, 3)]
        + [(i, "DEF") for i in range(4, 11)]
        + [(i, "MID") for i in range(11, 19)]
        + [(i, "FWD") for i in range(19, 25)]
    )
    skill = {
        "GK": 0.05, "DEF": 0.10, "MID": 0.20, "FWD": 0.30,
    }
    panel_rows, minutes_rows = {}, {}
    for m in range(1, 21):
        for pid, group in roster:
            if pid == 24:
                # Player 24 only appears in fold 0 (matches 1-5).
                if m > 5:
                    continue
                value = 5.0 if star_in_fold0 else 0.05
                panel_rows.setdefault(m, {})[pid] = value
                minutes_rows.setdefault(m, {})[pid] = 90.0
                continue
            if rng.random() < 0.9:
                panel_rows.setdefault(m, {})[pid] = max(
                    0.01, skill[group] + rng.normal(0, 0.03)
                )
                minutes_rows.setdefault(m, {})[pid] = 90.0
    panel = pd.DataFrame.from_dict(panel_rows, orient="index").sort_index()
    minutes = pd.DataFrame.from_dict(
        minutes_rows, orient="index"
    ).sort_index()
    minutes = minutes.reindex(
        index=panel.index, columns=panel.columns
    ).fillna(0.0)
    wages = pd.Series({pid: 10_000.0 for pid, _ in roster})
    groups = pd.Series({pid: g for pid, g in roster})
    return panel, minutes, wages, groups


# --- uncertainty estimation ---


def test_stage3_efficient_frontier_fc_10_part_1_uncertainty_finite_positive():
    panel = _uncertainty_panel()
    unc, info = estimate_player_uncertainty(panel)
    assert set(unc.index) == {"A", "B", "C", "D"}
    assert np.isfinite(unc.to_numpy()).all()
    assert (unc > 0).all()
    assert info["n_matches"]["A"] == 20
    assert info["n_matches"]["B"] == 2
    assert info["n_matches"]["C"] == 1


def test_stage3_efficient_frontier_fc_10_part_1_few_matches_more_uncertain():
    panel = _uncertainty_panel()
    unc, _ = estimate_player_uncertainty(panel)
    # Same per-match spread, far fewer matches: B and C are less
    # certain than A, and the one-match player C is the least certain
    # of the low-count pair only through the effective count.
    assert unc["B"] > unc["A"]
    assert unc["C"] > unc["A"]
    # A constant player still carries positive uncertainty: the
    # shrunk spread never reaches zero.
    assert unc["D"] > 0
    assert unc["D"] < unc["A"]


def test_stage3_efficient_frontier_fc_10_part_1_uncertainty_uses_only_its_panel():
    panel = _uncertainty_panel()
    unc_a, _ = estimate_player_uncertainty(panel)
    unc_b, _ = estimate_player_uncertainty(panel)
    pd.testing.assert_series_equal(unc_a, unc_b)
    # Adding matches changes the estimate: the function reads its
    # input panel and nothing else.
    longer = pd.concat(
        [panel, pd.DataFrame({"A": [0.9], "B": [0.9], "C": [0.9],
                              "D": [0.9]}, index=[21])]
    )
    unc_c, _ = estimate_player_uncertainty(longer)
    assert unc_c["A"] != unc_a["A"]


def test_stage3_efficient_frontier_fc_10_part_1_uncertainty_rejects_bad_inputs():
    panel = _uncertainty_panel()
    with pytest.raises(ValueError):
        estimate_player_uncertainty(pd.DataFrame())
    with pytest.raises(ValueError):
        estimate_player_uncertainty(panel, shrink=-1.0)


def test_stage3_efficient_frontier_fc_10_part_1_uncertainty_minutes_recorded():
    panel = _uncertainty_panel()
    minutes = panel.notna().astype(float) * 90.0
    _, info = estimate_player_uncertainty(panel, minutes_panel=minutes)
    assert info["total_minutes"]["A"] == 20 * 90.0
    assert info["total_minutes"]["B"] == 2 * 90.0


# --- PSD checks ---


def test_stage3_efficient_frontier_fc_10_part_1_psd_factor_model_passes():
    _, train, _, teams = _factor_panels()
    factors = team_factor(train, teams)
    Sigma, _ = fit_factor_model(train, factors, teams)
    result = check_psd(Sigma)
    assert result["is_psd"]
    assert result["min_eigenvalue"] >= 0
    assert result["is_symmetric"]
    assert result["n"] == Sigma.shape[0]


def test_stage3_efficient_frontier_fc_10_part_1_psd_rejects_non_psd():
    bad = pd.DataFrame([[1.0, 2.0], [2.0, 1.0]])
    result = check_psd(bad)
    assert not result["is_psd"]
    assert result["min_eigenvalue"] < 0
    good = pd.DataFrame(np.eye(3))
    assert check_psd(good)["is_psd"]
    assert check_psd(good)["min_eigenvalue"] == pytest.approx(1.0)


def test_stage3_efficient_frontier_fc_10_part_1_psd_rejects_bad_inputs():
    with pytest.raises(ValueError):
        check_psd(pd.DataFrame([[1.0, 0.0]]))
    with pytest.raises(ValueError):
        check_psd(pd.DataFrame([[1.0, np.nan], [np.nan, 1.0]]))


# --- predictive validity of the covariance ---


def test_stage3_efficient_frontier_fc_10_part_1_covariance_predicts_held_out():
    _, train, test, teams = _factor_panels()
    factors = team_factor(train, teams)
    Sigma, _ = fit_factor_model(train, factors, teams)
    result = covariance_predictive_check(train, test, Sigma)
    assert not result["insufficient_pairs"]
    assert result["n_pairs"] >= 20
    # The modelled covariance tracks held-out co-movement: the team
    # factor is real, not a same-match artefact.
    assert result["modelled_corr"] > 0.2
    assert result["modelled_slope"] > 0
    # Both numbers are reported even when the naive baseline is
    # compared alongside.
    assert np.isfinite(result["naive_corr"])


def test_stage3_efficient_frontier_fc_10_part_1_covariance_check_too_few_pairs():
    tiny_train = pd.DataFrame({"a": [0.1, 0.2], "b": [0.2, 0.1]})
    tiny_test = pd.DataFrame({"a": [0.1, 0.3], "b": [0.3, 0.1]})
    Sigma = pd.DataFrame([[1.0, 0.5], [0.5, 1.0]], index=["a", "b"],
                         columns=["a", "b"])
    result = covariance_predictive_check(tiny_train, tiny_test, Sigma)
    assert result["insufficient_pairs"]
    assert np.isnan(result["modelled_corr"])


# --- LCB objective ---


def test_stage3_efficient_frontier_fc_10_part_1_kappa_zero_recovers_nominal():
    ratings, uncertainty = _ratings_fixture()
    nominal = select_squad(
        ratings, 100_000.0, squad_size=5, quota=_quota()
    )
    lcb_zero = select_squad(
        ratings, 100_000.0, squad_size=5, quota=_quota(),
        kappa=0.0, uncertainty=uncertainty,
    )
    assert set(lcb_zero["player_id"]) == set(nominal["player_id"])
    assert (
        lcb_zero["vaep_per90"].sum()
        == nominal["vaep_per90"].sum()
    )


def test_stage3_efficient_frontier_fc_10_part_1_kappa_displaces_uncertain_star():
    ratings, uncertainty = _ratings_fixture()
    nominal = select_squad(
        ratings, 100_000.0, squad_size=5, quota=_quota()
    )
    assert 9 in set(nominal["player_id"])
    penalised = select_squad(
        ratings, 100_000.0, squad_size=5, quota=_quota(),
        kappa=1.0, uncertainty=uncertainty,
    )
    assert 9 not in set(penalised["player_id"])
    assert 10 in set(penalised["player_id"])
    assert 11 in set(penalised["player_id"])
    assert len(penalised) == 5


def test_stage3_efficient_frontier_fc_10_part_1_lcb_quotas_and_budget_hold():
    ratings, uncertainty = _ratings_fixture()
    for kappa in (0.0, 0.5, 1.0, 2.0):
        squad = select_squad(
            ratings, 100_000.0, squad_size=5, quota=_quota(),
            kappa=kappa, uncertainty=uncertainty,
        )
        assert len(squad) == 5
        assert squad["wage_eur"].sum() <= 100_000.0
        counts = squad["pos_group"].value_counts().to_dict()
        for group, minimum in _quota().items():
            assert counts.get(group, 0) >= minimum


def test_stage3_efficient_frontier_fc_10_part_1_lcb_rejects_bad_inputs():
    ratings, uncertainty = _ratings_fixture()
    with pytest.raises(ValueError):
        select_squad(
            ratings, 100_000.0, squad_size=5, quota=_quota(),
            kappa=-0.5, uncertainty=uncertainty,
        )
    bad = uncertainty.copy()
    bad.loc[9] = -0.1
    with pytest.raises(ValueError):
        select_squad(
            ratings, 100_000.0, squad_size=5, quota=_quota(),
            kappa=1.0, uncertainty=bad,
        )
    bad_nan = uncertainty.copy()
    bad_nan.loc[9] = np.nan
    with pytest.raises(ValueError):
        select_squad(
            ratings, 100_000.0, squad_size=5, quota=_quota(),
            kappa=1.0, uncertainty=bad_nan,
        )
    missing = uncertainty.drop(index=9)
    with pytest.raises(ValueError):
        select_squad(
            ratings, 100_000.0, squad_size=5, quota=_quota(),
            kappa=1.0, uncertainty=missing,
        )


def test_stage3_efficient_frontier_fc_10_part_1_lcb_composes_with_gamma():
    ratings, uncertainty = _ratings_fixture()
    idio = pd.Series(0.01, index=ratings["player_id"])
    squad = select_squad(
        ratings, 100_000.0, squad_size=5, quota=_quota(),
        gamma=1.0, idio_var=idio, kappa=1.0, uncertainty=uncertainty,
    )
    assert len(squad) == 5
    assert squad["wage_eur"].sum() <= 100_000.0
    # With a uniform variance penalty the uncertain star is still
    # displaced by the LCB term.
    assert 9 not in set(squad["player_id"])


def test_stage3_efficient_frontier_fc_10_part_1_describe_lcb_objective():
    desc = describe_lcb_objective(0.5)
    assert desc["kappa"] == 0.5
    assert "lower confidence bound" in desc["objective"]
    assert describe_lcb_objective(0.0)["kappa"] == 0.0
    with pytest.raises(ValueError):
        describe_lcb_objective(-1.0)


def test_stage3_efficient_frontier_fc_10_part_1_frontier_carries_kappa():
    ratings, uncertainty = _ratings_fixture()
    frontier = efficient_frontier(
        ratings, np.array([100_000.0]), squad_size=5,
        kappa=1.0, uncertainty=uncertainty, quota=_quota(),
    )
    assert len(frontier) == 1
    assert frontier.iloc[0]["kappa"] == 1.0
    assert np.isfinite(frontier.iloc[0]["lcb_value"])
    nominal = efficient_frontier(
        ratings, np.array([100_000.0]), squad_size=5, quota=_quota(),
    )
    assert (
        frontier.iloc[0]["exp_vaep_per90"]
        <= nominal.iloc[0]["exp_vaep_per90"]
    )


# --- kappa comparison harness ---


def test_stage3_efficient_frontier_fc_10_part_1_compare_kappa_rows():
    ratings, uncertainty = _ratings_fixture()
    table = compare_kappa(
        ratings, 100_000.0, [0.0, 0.5, 1.0, 2.0], uncertainty,
        squad_size=5, quota=_quota(),
    )
    assert list(table["kappa"]) == [0.0, 0.5, 1.0, 2.0]
    assert (table["wage_bill"] <= 100_000.0).all()
    assert (table["n_players"] == 5).all()
    assert table.loc[table["kappa"] == 0.0, "churn_vs_nominal"].iloc[0] == 0.0
    # The nominal squad maximises nominal value by construction, so
    # no penalised row can beat its nominal value.
    nominal_value = table.loc[
        table["kappa"] == 0.0, "nominal_value"
    ].iloc[0]
    assert (table["nominal_value"] <= nominal_value + 1e-9).all()
    assert table.loc[table["kappa"] == 1.0, "churn_vs_nominal"].iloc[0] == pytest.approx(0.2)


def test_stage3_efficient_frontier_fc_10_part_1_compare_kappa_reports_psd():
    ratings, uncertainty = _ratings_fixture()
    _, train, _, teams = _factor_panels()
    factors = team_factor(train, teams)
    Sigma, _ = fit_factor_model(train, factors, teams)
    table = compare_kappa(
        ratings, 100_000.0, [0.0, 1.0], uncertainty,
        squad_size=5, quota=_quota(), Sigma=Sigma,
    )
    assert table["psd_ok"].all()
    assert (table["psd_min_eigenvalue"] >= 0).all()


def test_stage3_efficient_frontier_fc_10_part_1_selection_churn():
    assert selection_churn([1, 2, 3], [1, 2, 3]) == 0.0
    assert selection_churn([1, 2, 4], [1, 2, 3]) == pytest.approx(1 / 3)
    assert selection_churn([4, 5, 6], [1, 2, 3]) == 1.0
    with pytest.raises(ValueError):
        selection_churn([1], [])


def test_stage3_efficient_frontier_fc_10_part_1_block_cv_selects_a_kappa():
    panel, minutes, wages, groups = _block_cv_frames()
    quota = {"GK": 1, "DEF": 3, "MID": 3, "FWD": 2}
    summary, best = select_kappa_block_cv(
        panel, minutes, wages, groups, [0.0, 0.5, 2.0], 500_000.0,
        squad_size=11, quota=quota, n_folds=4,
    )
    assert list(summary["kappa"]) == [0.0, 0.5, 2.0]
    assert (summary["folds_scored"] == 4).all()
    assert (summary["folds_failed"] == 0).all()
    assert np.isfinite(summary["mean_realised_vaep"]).all()
    assert best in (0.0, 0.5, 2.0)
    best_row = summary.loc[summary["kappa"] == best]
    assert best_row["mean_realised_vaep"].iloc[0] == pytest.approx(
        summary["mean_realised_vaep"].max()
    )


def test_stage3_efficient_frontier_fc_10_part_1_block_cv_uses_training_only():
    # Player 24 is a star only in fold 0 (matches 1-5) and never plays
    # again. If selection leaked the held-out fold, the fold-0
    # iteration would pick him on his 5.0 rate and bank about 25
    # realised VAEP on that fold. Clean training-only selection never
    # picks him when fold 0 is held out, so the star run scores no
    # higher than the ordinary run.
    quota = {"GK": 1, "DEF": 3, "MID": 3, "FWD": 2}
    panel_star, minutes_star, wages, groups = _block_cv_frames(
        star_in_fold0=True
    )
    panel_plain, minutes_plain, _, _ = _block_cv_frames(
        star_in_fold0=False
    )
    summary_star, _ = select_kappa_block_cv(
        panel_star, minutes_star, wages, groups, [0.0], 500_000.0,
        squad_size=11, quota=quota, n_folds=4,
    )
    summary_plain, _ = select_kappa_block_cv(
        panel_plain, minutes_plain, wages, groups, [0.0], 500_000.0,
        squad_size=11, quota=quota, n_folds=4,
    )
    mean_star = summary_star["mean_realised_vaep"].iloc[0]
    mean_plain = summary_plain["mean_realised_vaep"].iloc[0]
    # Leakage would add roughly 25 / 4 = 6.25 to the star mean.
    assert mean_star < mean_plain + 0.5
    assert abs(mean_star - mean_plain) < 2.0


def test_stage3_efficient_frontier_fc_10_part_1_block_cv_rejects_bad_inputs():
    panel, minutes, wages, groups = _block_cv_frames()
    quota = {"GK": 1, "DEF": 3, "MID": 3, "FWD": 2}
    with pytest.raises(ValueError):
        select_kappa_block_cv(
            panel, minutes, wages, groups, [], 500_000.0,
            squad_size=11, quota=quota, n_folds=4,
        )
    with pytest.raises(ValueError):
        select_kappa_block_cv(
            panel, minutes, wages, groups, [0.0], 500_000.0,
            squad_size=11, quota=quota, n_folds=1,
        )
    with pytest.raises(ValueError):
        select_kappa_block_cv(
            panel, minutes, wages, groups.drop(index=1), [0.0],
            500_000.0, squad_size=11, quota=quota, n_folds=4,
        )
