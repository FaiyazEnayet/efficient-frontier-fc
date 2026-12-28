import itertools

import numpy as np
import pandas as pd
import pytest

from effc.portfolio.portfolio import _validate_inputs, select_squad
from effc.portfolio.robust import _cvar, select_robust_squad


def _pool():
    # Player 0 is the point-estimate star with a fragile downside;
    # player 1 is slightly worse on average and steady.
    return pd.DataFrame({
        "player_id": [0, 1, 2, 3],
        "pos_group": ["FWD", "FWD", "MID", "MID"],
        "vaep_per90": [1.0, 0.9, 0.5, 0.4],
        "wage_eur": [10.0, 10.0, 10.0, 10.0],
    })


def _scenarios():
    # Columns are scenarios: star collapses in the last one.
    return np.array([
        [1.2, 1.2, 1.2, -2.0],
        [0.9, 0.9, 0.9, 0.9],
        [0.5, 0.5, 0.5, 0.5],
        [0.4, 0.4, 0.4, 0.4],
    ])


def test_cvar_exact_discrete():
    losses = np.array([10.0, 0.0, 0.0, 0.0])
    assert _cvar(losses, np.full(4, 0.25), 0.75) == pytest.approx(10.0)
    assert _cvar(losses, np.full(4, 0.25), 0.0) == pytest.approx(2.5)


def test_robust_avoids_fragile_star():
    report = select_robust_squad(
        _pool(), _scenarios(), budget=20.0, squad_size=2, quota={},
        alpha=0.75, risk_aversion=1.0,
    )
    assert 1 in report["selected_ids"]
    assert 0 not in report["selected_ids"]
    assert report["tail_improvement"] > 0
    assert report["robust"]["objective"] >= report["nominal"]["objective"]


def test_zero_risk_aversion_matches_expected_value_optimum():
    report = select_robust_squad(
        _pool(), _scenarios(), budget=20.0, squad_size=2, quota={},
        alpha=0.75, risk_aversion=0.0,
    )
    # Expected values: 0.4, 0.9, 0.5, 0.4, so {1, 2} is optimal.
    assert sorted(report["selected_ids"]) == [1, 2]


def test_matches_brute_force():
    rng = np.random.default_rng(7)
    n, s = 9, 6
    pool = pd.DataFrame({
        "player_id": range(n),
        "pos_group": ["GK", "DEF", "DEF", "MID", "MID", "FWD",
                      "FWD", "MID", "DEF"],
        "vaep_per90": rng.normal(0.5, 0.3, n),
        "wage_eur": rng.uniform(5, 20, n),
    })
    scenarios = pool["vaep_per90"].to_numpy()[:, None] + rng.normal(
        0, 0.4, (n, s))
    quota = {"GK": 1, "DEF": 1, "MID": 1, "FWD": 1}
    report = select_robust_squad(
        pool, scenarios, budget=55.0, squad_size=5, quota=quota,
        alpha=0.8, risk_aversion=0.7,
    )
    probs = np.full(s, 1.0 / s)
    best = -np.inf
    for combo in itertools.combinations(range(n), 5):
        if pool["wage_eur"].iloc[list(combo)].sum() > 55.0:
            continue
        counts = pool["pos_group"].iloc[list(combo)].value_counts()
        if any(counts.get(g, 0) < q for g, q in quota.items()):
            continue
        values = scenarios[list(combo)].sum(axis=0)
        objective = probs @ values - 0.7 * _cvar(-values, probs, 0.8)
        best = max(best, objective)
    assert report["robust"]["objective"] == pytest.approx(best, abs=1e-6)
    assert report["solver_objective"] == pytest.approx(best, abs=1e-6)


def test_dataframe_scenarios_align_by_player_id():
    frame = pd.DataFrame(_scenarios(), index=[3, 2, 1, 0])
    # Rows above are in id order 3,2,1,0 carrying matrix rows 0..3,
    # so rebuild properly: row for id i is scenario row i.
    frame = pd.DataFrame(_scenarios(), index=[0, 1, 2, 3]).loc[[3, 1, 0, 2]]
    report = select_robust_squad(
        _pool(), frame, budget=20.0, squad_size=2, quota={},
        alpha=0.75, risk_aversion=1.0,
    )
    assert 0 not in report["selected_ids"]


def test_invalid_inputs_fail_closed():
    pool, scenarios = _pool(), _scenarios()
    with pytest.raises(ValueError):
        select_robust_squad(pool, scenarios, 20.0, squad_size=2,
                            quota={}, alpha=1.0)
    with pytest.raises(ValueError):
        select_robust_squad(pool, scenarios, 20.0, squad_size=2,
                            quota={}, risk_aversion=-1.0)
    with pytest.raises(ValueError):
        select_robust_squad(pool, scenarios[:3], 20.0, squad_size=2,
                            quota={})
    bad = scenarios.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        select_robust_squad(pool, bad, 20.0, squad_size=2, quota={})
    with pytest.raises(ValueError):
        select_robust_squad(pool, scenarios, 20.0, squad_size=2,
                            quota={}, probabilities=[0.5, 0.5])
    missing = pd.DataFrame(scenarios, index=[0, 1, 2, 99])
    with pytest.raises(ValueError):
        select_robust_squad(pool, missing, 20.0, squad_size=2, quota={})


def test_mismatched_pool_arrays_rejected():
    # Regression: a short wage array used to pass validation.
    with pytest.raises(ValueError, match="wage_eur has 2 entries"):
        _validate_inputs(
            np.ones(3), np.ones(2), np.array(["GK"] * 3), 100.0, 2,
            {}, np.zeros(3),
        )
    with pytest.raises(ValueError, match="pos_group has 1 entries"):
        _validate_inputs(
            np.ones(3), np.ones(3), np.array(["GK"]), 100.0, 2,
            {}, np.zeros(3),
        )


def test_nominal_squad_unchanged():
    squad = select_squad(_pool(), 20.0, squad_size=2, quota={})
    assert sorted(squad["player_id"]) == [0, 1]


@pytest.mark.parametrize(
    "bad_scenarios",
    [
        np.ones((4, 2), dtype=bool),
        [[True, 1.0], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
        [["1.0", "2.0"], ["0.5", "0.5"], ["0.5", "0.5"], ["0.5", "0.5"]],
        [["bad", 1.0], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
        np.full((4, 2), 1.0 + 1.0j),
        pd.DataFrame(np.ones((4, 2), dtype=bool), index=[0, 1, 2, 3]),
        pd.DataFrame(
            [["1.0", "2.0"], ["0.5", "0.5"], ["0.5", "0.5"], ["0.5", "0.5"]],
            index=[0, 1, 2, 3],
        ),
        pd.DataFrame(
            [[True, 1.0], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
            index=[0, 1, 2, 3],
            dtype=object,
        ),
        pd.DataFrame(
            [["bad", 1.0], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
            index=[0, 1, 2, 3],
            dtype=object,
        ),
    ],
)
def test_non_numeric_and_bool_scenarios_rejected(bad_scenarios):
    with pytest.raises(ValueError, match="numeric"):
        select_robust_squad(
            _pool(), bad_scenarios, budget=20.0, squad_size=2, quota={}
        )


@pytest.mark.parametrize(
    "bad_probs",
    [
        [True, False, True, False],
        ["0.25", "0.25", "0.25", "0.25"],
        ["bad", 0.25, 0.25, 0.25],
    ],
)
def test_non_numeric_and_bool_probabilities_rejected(bad_probs):
    with pytest.raises(ValueError, match="numeric"):
        select_robust_squad(
            _pool(),
            _scenarios(),
            budget=20.0,
            squad_size=2,
            quota={},
            probabilities=bad_probs,
        )
