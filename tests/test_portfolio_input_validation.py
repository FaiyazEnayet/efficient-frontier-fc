"""Core optimizer inputs fail closed on impossible values.

The joint selector already rejects negative or infinite wages, a
non-finite budget, duplicate player ids and fractional counts. These
tests pin the same contract on the core squad optimizer, so a corrupt
row can never subsidize a squad, sign one player twice, or turn a
stress scenario feasible by contributing a missing wage of zero.
Valid edges stay valid: zero wages, negative ratings, unknown
position groups in flex spots, integral-float counts, and finite
frontier budgets with no feasible squad still skipped.
"""

import numpy as np
import pandas as pd
import pytest

from effc.portfolio.portfolio import (
    check_roster_feasibility,
    efficient_frontier,
    plan_rotation,
    select_squad,
    select_xi,
)

QUOTA = {"GK": 1, "DEF": 2, "MID": 1, "FWD": 1}
KNOWN_IDS = [1, 3, 4, 8, 12]  # best of each quota group, exactly 100k


def _pool():
    rows = [
        (1, "GK", 0.10, 10_000.0),
        (2, "GK", 0.05, 8_000.0),
        (3, "DEF", 0.30, 20_000.0),
        (4, "DEF", 0.25, 15_000.0),
        (5, "DEF", 0.20, 10_000.0),
        (6, "DEF", 0.15, 9_000.0),
        (7, "DEF", 0.10, 5_000.0),
        (8, "MID", 0.35, 25_000.0),
        (9, "MID", 0.28, 18_000.0),
        (10, "MID", 0.22, 12_000.0),
        (11, "MID", 0.12, 6_000.0),
        (12, "FWD", 0.40, 30_000.0),
        (13, "FWD", 0.32, 20_000.0),
        (14, "FWD", 0.18, 9_000.0),
        (15, "FWD", -0.05, 0.0),
    ]
    return pd.DataFrame(
        rows, columns=["player_id", "pos_group", "vaep_per90", "wage_eur"]
    )


def _known_squad(pool, **kwargs):
    kwargs.setdefault("budget", 100_000.0)
    kwargs.setdefault("squad_size", 5)
    kwargs.setdefault("quota", dict(QUOTA))
    return select_squad(pool, **kwargs)


def _series(pool, value=0.01):
    return pd.Series(value, index=pool["player_id"], dtype=float)


# --- wages, values and budgets that can never be real -------------------


def test_negative_wage_cannot_subsidize_an_over_budget_squad():
    pool = pd.DataFrame(
        [
            (1, "FWD", 1.0, 100.0),
            (2, "DEF", 0.9, -90.0),
            (3, "MID", 0.1, 10.0),
            (4, "MID", 0.05, 10.0),
        ],
        columns=["player_id", "pos_group", "vaep_per90", "wage_eur"],
    )
    # Without validation the -90 wage offsets the star and the pair
    # "fits" a budget of 50.
    with pytest.raises(ValueError, match="negative wage_eur"):
        select_squad(pool, budget=50.0, squad_size=2, quota={})


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_infinite_value_raises(bad):
    pool = _pool()
    pool.loc[pool["player_id"] == 12, "vaep_per90"] = bad
    with pytest.raises(ValueError, match="vaep_per90"):
        _known_squad(pool)


def test_infinite_wage_raises():
    pool = _pool()
    pool.loc[pool["player_id"] == 12, "wage_eur"] = np.inf
    with pytest.raises(ValueError, match="wage_eur"):
        _known_squad(pool)


@pytest.mark.parametrize("kappa", [0.0, 1.0])
def test_infinite_uncertainty_raises_even_at_kappa_zero(kappa):
    pool = _pool()
    unc = _series(pool)
    unc.loc[12] = np.inf
    with pytest.raises(ValueError, match="uncertainty"):
        _known_squad(pool, kappa=kappa, uncertainty=unc)


@pytest.mark.parametrize("bad_budget", [np.inf, -np.inf, -1.0])
def test_select_squad_budget_must_be_finite_and_nonnegative(bad_budget):
    with pytest.raises(ValueError, match="budget"):
        _known_squad(_pool(), budget=bad_budget)


def test_nan_budget_keeps_its_message():
    with pytest.raises(ValueError, match="NaN budget"):
        _known_squad(_pool(), budget=float("nan"))


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("bad_budget", [np.inf, -np.inf])
def test_frontier_infinite_budget_raises_on_both_paths(reuse, bad_budget):
    with pytest.raises(ValueError, match="budget"):
        efficient_frontier(
            _pool(),
            np.array([100_000.0, bad_budget]),
            squad_size=5,
            quota=dict(QUOTA),
            reuse_coefficients=reuse,
        )


@pytest.mark.parametrize("reuse", [False, True])
def test_frontier_nan_budget_raises_on_both_paths(reuse):
    with pytest.raises(ValueError, match="NaN budget"):
        efficient_frontier(
            _pool(),
            np.array([100_000.0, np.nan]),
            squad_size=5,
            quota=dict(QUOTA),
            reuse_coefficients=reuse,
        )


# --- one player, one signing --------------------------------------------


def test_duplicate_star_raises_in_select_squad():
    pool = pd.concat([_pool(), _pool().iloc[[11]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate player_id"):
        select_squad(pool, budget=1_000_000.0, squad_size=2, quota={"FWD": 2})


def test_duplicate_star_raises_in_select_xi():
    pool = pd.concat([_pool(), _pool().iloc[[2]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate player_id"):
        select_xi(pool, formation="4-3-3")


def test_duplicate_star_raises_in_plan_rotation():
    pool = _pool()
    pool = pool[pool["player_id"].isin([1, 2, 3, 4])]
    pool = pd.concat([pool, pool.iloc[[2]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate player_id"):
        plan_rotation(pool, formation={"GK": 1, "DEF": 2}, n_scenarios=1)


def test_missing_player_id_raises():
    pool = _pool()
    pool["player_id"] = pool["player_id"].astype(float)
    pool.loc[0, "player_id"] = np.nan
    with pytest.raises(ValueError, match="player_id"):
        _known_squad(pool)


def test_frame_without_player_id_still_selects():
    pool = _pool().drop(columns=["player_id"])
    squad = _known_squad(pool)
    assert len(squad) == 5
    assert squad["vaep_per90"].sum() == pytest.approx(1.40)


# --- penalty weights and variance inputs ---------------------------------


@pytest.mark.parametrize("gamma", [-1.0, np.nan, np.inf])
def test_gamma_must_be_finite_and_nonnegative(gamma):
    pool = _pool()
    with pytest.raises(ValueError, match="gamma"):
        _known_squad(pool, gamma=gamma, idio_var=_series(pool))


@pytest.mark.parametrize("kappa", [np.nan, np.inf, -1.0])
def test_kappa_must_be_finite_and_nonnegative(kappa):
    pool = _pool()
    with pytest.raises(ValueError, match="kappa"):
        _known_squad(pool, kappa=kappa, uncertainty=_series(pool))


def test_select_xi_rejects_bad_gamma_and_kappa():
    pool = _pool()
    with pytest.raises(ValueError, match="gamma"):
        select_xi(pool, gamma=float("nan"), idio_var=_series(pool))
    with pytest.raises(ValueError, match="kappa"):
        select_xi(pool, kappa=float("nan"), uncertainty=_series(pool))


@pytest.mark.parametrize("bad", [-0.01, np.inf])
def test_idio_var_must_be_finite_and_nonnegative(bad):
    pool = _pool()
    iv = _series(pool)
    iv.loc[12] = bad
    with pytest.raises(ValueError, match="idio_var"):
        _known_squad(pool, gamma=1.0, idio_var=iv)


@pytest.mark.parametrize("reserve_weight", [np.nan, np.inf, -0.1])
def test_plan_rotation_reserve_weight_must_be_finite_nonnegative(
    reserve_weight,
):
    with pytest.raises(ValueError, match="reserve_weight"):
        plan_rotation(
            _pool(),
            formation={"GK": 1, "DEF": 1},
            reserve_weight=reserve_weight,
        )


def test_plan_rotation_rejects_bad_gamma_and_value():
    pool = _pool()
    with pytest.raises(ValueError, match="gamma"):
        plan_rotation(
            pool, formation={"GK": 1, "DEF": 1}, gamma=-1.0,
            idio_var=_series(pool),
        )
    pool.loc[pool["player_id"] == 3, "vaep_per90"] = np.inf
    with pytest.raises(ValueError, match="vaep_per90"):
        plan_rotation(pool, formation={"GK": 1, "DEF": 1})


def test_select_xi_unknown_formation_is_a_clear_value_error():
    with pytest.raises(ValueError, match="unknown formation"):
        select_xi(_pool(), formation="9-0-1")


# --- quotas and counts ----------------------------------------------------


def test_empty_quota_means_no_minimums_not_default_quotas():
    pool = _pool()
    no_gk = pool[pool["pos_group"] != "GK"].reset_index(drop=True)
    squad = select_squad(no_gk, budget=1_000_000.0, squad_size=3, quota={})
    assert sorted(squad["player_id"]) == [8, 12, 13]


@pytest.mark.parametrize("reuse", [False, True])
def test_empty_quota_honored_on_both_frontier_paths(reuse):
    pool = _pool()
    no_gk = pool[pool["pos_group"] != "GK"].reset_index(drop=True)
    frontier = efficient_frontier(
        no_gk,
        np.array([1_000_000.0]),
        squad_size=3,
        quota={},
        reuse_coefficients=reuse,
    )
    assert list(frontier["n_players"]) == [3]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"quota": {"GK": 1.5}},
        {"quota": {"GK": np.nan}},
        {"quota": {"GK": np.inf}},
        {"quota": {"GK": True}},
        {"squad_size": 2.5},
        {"squad_size": np.nan},
        {"squad_size": True},
    ],
)
def test_fractional_or_nonfinite_counts_raise(kwargs):
    kwargs.setdefault("quota", dict(QUOTA))
    kwargs.setdefault("squad_size", 5)
    with pytest.raises(ValueError, match="whole number"):
        select_squad(_pool(), budget=100_000.0, **kwargs)


# --- roster feasibility under wage scenarios ------------------------------


def _selection():
    return _pool()[_pool()["player_id"].isin([1, 3, 12])].copy()


def test_check_roster_feasibility_missing_scenario_wage_raises():
    wages = pd.Series({1: 10_000.0, 3: 20_000.0})  # player 12 missing
    with pytest.raises(ValueError, match="wage"):
        check_roster_feasibility(
            _selection(), 100_000.0, {"high": wages}, quota={}
        )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1.0])
def test_check_roster_feasibility_bad_scenario_wage_raises(bad):
    wages = pd.Series({1: 10_000.0, 3: 20_000.0, 12: bad})
    with pytest.raises(ValueError, match="wage"):
        check_roster_feasibility(
            _selection(), 100_000.0, {"high": wages}, quota={}
        )


def test_check_roster_feasibility_duplicate_selection_raises():
    selection = pd.concat([_selection(), _selection().iloc[[2]]],
                            ignore_index=True)
    wages = pd.Series({1: 10_000.0, 3: 20_000.0, 12: 30_000.0})
    with pytest.raises(ValueError, match="duplicate player_id"):
        check_roster_feasibility(
            selection, 100_000.0, {"base": wages}, quota={}
        )


def test_check_roster_feasibility_empty_quota_and_known_bill():
    wages = pd.Series({1: 10_000.0, 3: 20_000.0, 12: 30_000.0})
    report = check_roster_feasibility(
        _selection(), 100_000.0, {"base": wages}, quota={}
    )
    assert report["base"] == {
        "wage_bill": 60_000.0,
        "within_budget": True,
        "meets_quotas": True,
        "feasible": True,
    }


# --- valid edges keep their exact results ---------------------------------


def test_known_answer_squad_unchanged():
    squad = _known_squad(_pool())
    assert sorted(squad["player_id"]) == KNOWN_IDS
    assert squad["wage_eur"].sum() == 100_000.0
    assert squad["vaep_per90"].sum() == pytest.approx(1.40)


@pytest.mark.parametrize("reuse", [False, True])
def test_known_answer_frontier_and_infeasible_budget_skipped(reuse):
    frontier = efficient_frontier(
        _pool(),
        np.array([1.0, 100_000.0]),
        squad_size=5,
        quota=dict(QUOTA),
        reuse_coefficients=reuse,
    )
    assert list(frontier["budget"]) == [100_000.0]
    assert list(frontier["n_players"]) == [5]
    assert frontier["wage_bill"].iloc[0] == 100_000.0
    assert frontier["exp_vaep_per90"].iloc[0] == pytest.approx(1.40)


def test_zero_wage_and_negative_rating_stay_selectable():
    pool = pd.DataFrame(
        [(1, "FWD", -0.05, 0.0), (2, "FWD", 1.0, 100.0)],
        columns=["player_id", "pos_group", "vaep_per90", "wage_eur"],
    )
    squad = select_squad(pool, budget=0.0, squad_size=1, quota={})
    assert list(squad["player_id"]) == [1]


def test_gamma_kappa_zero_recover_the_nominal_squad():
    pool = _pool()
    squad = _known_squad(
        pool, gamma=0.0, idio_var=_series(pool),
        kappa=0.0, uncertainty=_series(pool),
    )
    assert sorted(squad["player_id"]) == KNOWN_IDS


def test_integral_float_counts_stay_valid():
    squad = select_squad(
        _pool(),
        budget=100_000.0,
        squad_size=5.0,
        quota={g: float(q) for g, q in QUOTA.items()},
    )
    assert sorted(squad["player_id"]) == KNOWN_IDS


def test_unknown_position_group_can_fill_a_flex_spot():
    pool = pd.concat(
        [
            _pool(),
            pd.DataFrame(
                [(16, "WING", 0.50, 5_000.0)],
                columns=["player_id", "pos_group", "vaep_per90", "wage_eur"],
            ),
        ],
        ignore_index=True,
    )
    squad = select_squad(
        pool,
        budget=1_000_000.0,
        squad_size=5,
        quota={"GK": 1, "DEF": 1, "MID": 1, "FWD": 1},
    )
    assert 16 in set(squad["player_id"])
    assert len(squad) == 5
