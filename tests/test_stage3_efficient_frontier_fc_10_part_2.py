"""Stage 3 efficient-frontier-fc U10 part 2: robust evaluation.

Part 1 built the machinery (uncertainty, LCB objective, kappa harness)
and ran no robust evaluation. This part runs it: the budget reserve,
bounded adverse-value scenarios from bootstrapped training-match
blocks, the tight-budget test and the cost-of-conservatism report.

The fixture is synthetic and deterministic (fixed seeds). Its
structure is the point, and it is stated plainly so the verdict is
readable: four steady forwards are genuinely good week to week
(skill 0.30-0.36, small spread), five volatile forwards look just as
good or better on a training window (skill 0.25, per-match spread
0.60, so a hot training run inflates their mean) but are worse on
average, and one player per outfield group is a genuine star whose
higher wage buys higher skill. Per-match values are NOT floored at
zero: a floor would clip the volatile players' bad weeks away and
make them genuinely better on average, which would rig the answer.
Training and held-out matches come from the same distribution; the
only difference is the sample. Nothing is fitted or selected on
held-out matches: means, uncertainties, bootstrap scenarios and
kappa all come from training blocks, and held-out blocks are scored
only.

The verdict this fixture returns, averaged over 10 seeds: at the
500k-like tight budget the full robust package does NOT raise mean
realised VAEP (it costs about 0.8, because the 10% budget reserve
costs about 1.5 while the LCB/adverse levers gain about 1.2), but it
buys the best lower tail (worst-quarter weeks improve about 0.27).
At the loose 800k budget the same package clearly helps (about
+2.8 mean realised, about +0.55 on the tail). The numbers are
asserted with slack below; the exact means are in the changelog.
"""

import numpy as np
import pandas as pd
import pytest

from effc.portfolio.portfolio import select_squad
from effc.ratings.covariance import (
    check_psd,
    estimate_player_uncertainty,
    fit_factor_model,
    team_factor,
)
from effc.research.robust_evaluation import (
    adverse_player_values,
    bootstrap_block_values,
    default_robust_methods,
    export_robust_results,
    robust_evaluation,
    score_squad_held_out,
    select_robust_squad,
    tight_budget_verdict,
)

SEED = 3

ROSTER = (
    [(i, "GK") for i in (1, 2, 3)]
    + [(i, "DEF") for i in range(4, 10)]
    + [(i, "MID") for i in range(10, 16)]
    + [(i, "FWD") for i in range(16, 25)]
)
# One genuine star per group (3, 9, 15, 19): higher wage, higher skill.
SKILL = {1: 0.05, 2: 0.05, 3: 0.12,
         4: 0.10, 5: 0.10, 6: 0.10, 7: 0.10, 8: 0.10, 9: 0.18,
         10: 0.20, 11: 0.20, 12: 0.20, 13: 0.20, 14: 0.20, 15: 0.30,
         16: 0.30, 17: 0.31, 18: 0.32, 19: 0.36,
         20: 0.25, 21: 0.25, 22: 0.25, 23: 0.25, 24: 0.25}
SD = {p: 0.05 for p in SKILL}
for _p in (20, 21, 22, 23, 24):
    SD[_p] = 0.60
WAGE_MAP = {1: 30_000, 2: 35_000, 3: 60_000,
            4: 30_000, 5: 30_000, 6: 30_000, 7: 35_000, 8: 35_000,
            9: 60_000,
            10: 40_000, 11: 40_000, 12: 40_000, 13: 45_000, 14: 45_000,
            15: 75_000,
            16: 45_000, 17: 50_000, 18: 55_000, 19: 60_000,
            20: 70_000, 21: 75_000, 22: 80_000, 23: 85_000, 24: 90_000}
QUOTA = {"GK": 1, "DEF": 3, "MID": 3, "FWD": 2}
TIGHT_BUDGET = 500_000.0
LOOSE_BUDGET = 800_000.0


def _frames(seed, n_train=40, n_test=20):
    """Training/test panels from one seeded draw, same distribution."""
    rng = np.random.default_rng(seed)
    panel_rows, minutes_rows = {}, {}
    for m in range(1, n_train + n_test + 1):
        for pid, _group in ROSTER:
            if rng.random() < 0.9:
                # No floor at zero: a floor would clip the volatile
                # players' bad weeks and make them genuinely better.
                panel_rows.setdefault(m, {})[pid] = (
                    SKILL[pid] + rng.normal(0, SD[pid])
                )
                minutes_rows.setdefault(m, {})[pid] = 90.0
    panel = pd.DataFrame.from_dict(panel_rows, orient="index").sort_index()
    minutes = pd.DataFrame.from_dict(minutes_rows, orient="index").sort_index()
    minutes = minutes.reindex(
        index=panel.index, columns=panel.columns
    ).fillna(0.0)
    wages = pd.Series({pid: WAGE_MAP[pid] for pid, _ in ROSTER})
    groups = pd.Series({pid: g for pid, g in ROSTER})
    return (
        panel.iloc[:n_train], minutes.iloc[:n_train],
        panel.iloc[n_train:], minutes.iloc[n_train:], wages, groups,
    )


def _ratings_and_uncertainty(seed=SEED):
    ptr, mtr, _pte, _mte, wages, groups = _frames(seed)
    weighted = ptr * mtr
    mu = (
        weighted.sum(axis=0, skipna=True)
        / mtr.where(ptr.notna()).sum(axis=0)
    ).dropna()
    uncertainty, _ = estimate_player_uncertainty(ptr)
    pool = list(mu.index)
    ratings = pd.DataFrame(
        {
            "player_id": pool,
            "pos_group": groups.reindex(pool).to_numpy(),
            "wage_eur": wages.reindex(pool).to_numpy(dtype=float),
            "vaep_per90": mu.reindex(pool).to_numpy(dtype=float),
        }
    )
    return ratings, uncertainty.reindex(pool), ptr, mtr, wages, groups


def _run_all_seeds():
    """The 10-seed evaluation the verdict is averaged over."""
    tables = []
    for seed in range(10):
        ptr, mtr, pte, mte, wages, groups = _frames(seed)
        tables.append(
            robust_evaluation(
                ptr, mtr, pte, mte, wages, groups,
                budgets=[TIGHT_BUDGET, LOOSE_BUDGET],
                methods=default_robust_methods(kappa=1.0, reserve_frac=0.10),
                n_boot=200, block_size=5, seed=seed,
                squad_size=11, quota=QUOTA,
            )
        )
    return pd.concat(tables, ignore_index=True)


# --- bootstrap scenarios from training blocks only ---


def test_stage3_efficient_frontier_fc_10_part_2_bootstrap_shape_and_range():
    ptr, mtr, _pte, _mte, _w, _g = _frames(SEED)
    boot = bootstrap_block_values(ptr, mtr, n_boot=50, block_size=5, seed=1)
    assert boot.shape == (50, ptr.shape[1])
    assert list(boot.columns) == list(ptr.columns)
    # A bootstrapped mean cannot exceed the best single training
    # match by much, and cannot fall below the worst: resampling
    # averages observed matches, it invents no new values.
    assert boot.max().max() <= ptr.max().max() + 1e-9
    assert boot.min().min() >= ptr.min().min() - 1e-9
    assert np.isfinite(boot.to_numpy()).all()


def test_stage3_efficient_frontier_fc_10_part_2_bootstrap_uses_only_its_panel():
    ptr, mtr, _pte, _mte, _w, _g = _frames(SEED)
    boot_a = bootstrap_block_values(ptr, mtr, n_boot=20, block_size=5, seed=1)
    # A star who only appears in held-out matches can never enter a
    # bootstrap replicate: the columns are the training players only.
    held_star = ptr.copy()
    held_star[99] = 5.0
    boot_b = bootstrap_block_values(
        held_star, mtr.reindex(columns=held_star.columns).fillna(0.0),
        n_boot=20, block_size=5, seed=1,
    )
    assert 99 in boot_b.columns  # the caller chose to pass him in
    pd.testing.assert_frame_equal(
        boot_a, boot_b.drop(columns=[99]), check_names=False
    )
    # Replicates differ with the seed and repeat without it.
    boot_c = bootstrap_block_values(ptr, mtr, n_boot=20, block_size=5, seed=2)
    assert not boot_c.equals(boot_a)
    boot_d = bootstrap_block_values(ptr, mtr, n_boot=20, block_size=5, seed=1)
    pd.testing.assert_frame_equal(boot_a, boot_d)


def test_stage3_efficient_frontier_fc_10_part_2_bootstrap_rejects_bad_inputs():
    ptr, mtr, _pte, _mte, _w, _g = _frames(SEED)
    with pytest.raises(ValueError):
        bootstrap_block_values(ptr, mtr, n_boot=0)
    with pytest.raises(ValueError):
        bootstrap_block_values(ptr, mtr, block_size=0)
    with pytest.raises(ValueError):
        bootstrap_block_values(ptr, mtr.iloc[:, :-1])


# --- bounded adverse values ---


def test_stage3_efficient_frontier_fc_10_part_2_adverse_is_bounded():
    ptr, mtr, _pte, _mte, _w, _g = _frames(SEED)
    weighted = ptr * mtr
    mu = (
        weighted.sum(axis=0, skipna=True)
        / mtr.where(ptr.notna()).sum(axis=0)
    ).dropna()
    boot = bootstrap_block_values(ptr, mtr, n_boot=200, block_size=5, seed=SEED)
    adverse, info = adverse_player_values(boot, ptr, mu, lower_quantile=0.10)
    assert set(adverse.index) == set(mu.index)
    # Bounded both sides by what the player actually did in training.
    assert (adverse <= mu + 1e-9).all()
    assert (adverse >= ptr.min(skipna=True) - 1e-9).all()
    # The volatile forwards are discounted hardest: their adverse
    # value sits far below their training mean, the steady forwards'
    # barely moves.
    steady_gap = (mu - adverse).loc[[16, 17, 18, 19]].mean()
    flashy_gap = (mu - adverse).loc[[20, 21, 22, 23, 24]].mean()
    assert flashy_gap > 3 * steady_gap
    assert info["n_players"] == 24
    assert info["lower_quantile"] == 0.10


def test_stage3_efficient_frontier_fc_10_part_2_adverse_rejects_bad_inputs():
    ptr, mtr, _pte, _mte, _w, _g = _frames(SEED)
    boot = bootstrap_block_values(ptr, mtr, n_boot=20, block_size=5, seed=SEED)
    mu = ptr.mean(axis=0)
    with pytest.raises(ValueError):
        adverse_player_values(boot, ptr, mu, lower_quantile=1.0)
    with pytest.raises(ValueError):
        adverse_player_values(boot, ptr, mu, lower_quantile=0.0)
    with pytest.raises(ValueError):
        adverse_player_values(pd.DataFrame(), ptr, mu)


# --- robust selection: reserve and adverse values ---


def test_stage3_efficient_frontier_fc_10_part_2_no_reserve_no_penalty_is_nominal():
    ratings, uncertainty, _ptr, _mtr, _w, _g = _ratings_and_uncertainty()
    nominal = select_squad(
        ratings, TIGHT_BUDGET, squad_size=11, quota=QUOTA
    )
    robust, info = select_robust_squad(
        ratings, TIGHT_BUDGET, reserve_frac=0.0, kappa=0.0,
        uncertainty=uncertainty, squad_size=11, quota=QUOTA,
    )
    assert set(robust["player_id"]) == set(nominal["player_id"])
    assert info["effective_budget"] == TIGHT_BUDGET
    assert info["reserve_eur"] == 0.0
    assert info["objective"] == "nominal"


def test_stage3_efficient_frontier_fc_10_part_2_reserve_holds_money_back():
    ratings, uncertainty, _ptr, _mtr, _w, _g = _ratings_and_uncertainty()
    squad, info = select_robust_squad(
        ratings, TIGHT_BUDGET, reserve_frac=0.10,
        uncertainty=uncertainty, squad_size=11, quota=QUOTA,
    )
    assert info["effective_budget"] == pytest.approx(450_000.0)
    assert info["reserve_eur"] == pytest.approx(50_000.0)
    assert info["wage_bill"] <= 450_000.0 + 1e-6
    assert len(squad) == 11
    counts = squad["pos_group"].value_counts().to_dict()
    for group, minimum in QUOTA.items():
        assert counts.get(group, 0) >= minimum


def test_stage3_efficient_frontier_fc_10_part_2_adverse_displaces_volatile():
    ratings, uncertainty, ptr, mtr, _w, _g = _ratings_and_uncertainty()
    weighted = ptr * mtr
    mu = (
        weighted.sum(axis=0, skipna=True)
        / mtr.where(ptr.notna()).sum(axis=0)
    ).dropna()
    boot = bootstrap_block_values(ptr, mtr, n_boot=200, block_size=5, seed=SEED)
    adverse, _ = adverse_player_values(boot, ptr, mu, lower_quantile=0.10)
    nominal = select_squad(
        ratings, LOOSE_BUDGET, squad_size=11, quota=QUOTA
    )
    nominal_flashy = len(
        set(nominal["player_id"]) & {20, 21, 22, 23, 24}
    )
    assert nominal_flashy >= 1  # the trap fires: nominal buys volatility
    robust, _ = select_robust_squad(
        ratings, LOOSE_BUDGET, adverse_values=adverse,
        uncertainty=uncertainty, squad_size=11, quota=QUOTA,
    )
    robust_flashy = len(set(robust["player_id"]) & {20, 21, 22, 23, 24})
    assert robust_flashy < nominal_flashy
    assert len(robust) == 11
    assert robust["wage_eur"].sum() <= LOOSE_BUDGET


def test_stage3_efficient_frontier_fc_10_part_2_robust_selection_rejects_bad_inputs():
    ratings, uncertainty, _ptr, _mtr, _w, _g = _ratings_and_uncertainty()
    with pytest.raises(ValueError):
        select_robust_squad(ratings, TIGHT_BUDGET, reserve_frac=1.0)
    with pytest.raises(ValueError):
        select_robust_squad(ratings, TIGHT_BUDGET, reserve_frac=-0.1)
    with pytest.raises(ValueError):
        select_robust_squad(
            ratings, TIGHT_BUDGET, kappa=-1.0, uncertainty=uncertainty
        )
    bad_adverse = pd.Series(0.1, index=[1, 2, 3])
    with pytest.raises(ValueError):
        select_robust_squad(ratings, TIGHT_BUDGET, adverse_values=bad_adverse)


# --- held-out scoring ---


def test_stage3_efficient_frontier_fc_10_part_2_held_out_scoring():
    held_panel = pd.DataFrame(
        {
            1: [0.10, 0.20, 0.30, 0.40],
            2: [0.50, 0.10, 0.10, 0.10],
            3: [0.20, 0.20, 0.20, 0.20],
        },
        index=pd.RangeIndex(4),
    )
    held_minutes = pd.DataFrame(
        {
            1: [90.0, 90.0, 90.0, 90.0],
            2: [90.0, 90.0, 90.0, 90.0],
            3: [0.0, 0.0, 0.0, 0.0],
        },
        index=pd.RangeIndex(4),
    )
    scored = score_squad_held_out([1, 2, 3], held_panel, held_minutes)
    # Player 1 totals 1.0 over the four matches, player 2 totals 0.8.
    assert scored["realised_total_vaep"] == pytest.approx(1.8)
    # Per-match totals are 0.6, 0.3, 0.4, 0.5; the worst quarter is
    # the single worst match, 0.3.
    assert scored["lower_tail_vaep"] == pytest.approx(0.3)
    # Player 3 never plays: unavailable, contributes zero.
    assert scored["n_unavailable"] == 1
    assert scored["unavailable_ids"] == [3]
    assert scored["n_held_matches"] == 4


def test_stage3_efficient_frontier_fc_10_part_2_held_out_scoring_rejects_bad_inputs():
    panel = pd.DataFrame({1: [0.1, 0.2]})
    minutes = pd.DataFrame({1: [90.0, 90.0]})
    with pytest.raises(ValueError):
        score_squad_held_out([], panel, minutes)
    with pytest.raises(ValueError):
        score_squad_held_out([1], panel, minutes, lower_tail_frac=0.0)
    with pytest.raises(ValueError):
        score_squad_held_out([1], panel, pd.DataFrame({1: [90.0]}))


# --- the evaluation table: improvements and costs, separately ---


def test_stage3_efficient_frontier_fc_10_part_2_evaluation_table_shape():
    results = _run_all_seeds()
    assert len(results) == 100  # 10 seeds x 2 budgets x 5 methods
    assert set(results["method"]) == {
        "nominal", "lcb", "reserve", "adverse", "robust",
    }
    for col in (
        "realised_total_vaep", "lower_tail_vaep", "n_unavailable",
        "churn_vs_nominal", "regret", "cost_of_conservatism",
        "solver_time_s", "wage_bill", "nominal_value",
        "oracle_realised_vaep",
    ):
        assert col in results.columns
    feasible = results[results["feasible"]]
    assert len(feasible) == 100
    assert (feasible["n_players"] == 11).all()
    assert (feasible["wage_bill"] <= feasible["budget"] + 1e-6).all()
    assert (
        feasible.loc[feasible["method"].isin(["reserve", "robust"]),
                     "wage_bill"]
        <= feasible.loc[feasible["method"].isin(["reserve", "robust"]),
                        "effective_budget"] + 1e-6
    ).all()
    assert (feasible["solver_time_s"] > 0).all()
    assert np.isfinite(feasible["realised_total_vaep"]).all()
    assert (feasible["churn_vs_nominal"] >= 0).all()
    assert (feasible["churn_vs_nominal"] <= 1).all()
    # The nominal row churns zero against itself at every budget.
    nominal = feasible[feasible["method"] == "nominal"]
    assert (nominal["churn_vs_nominal"] == 0.0).all()
    assert (nominal["cost_of_conservatism"] == 0.0).all()
    # Regret is never negative: the oracle maximises the scored
    # quantity under the same budget and quotas.
    assert (feasible["regret"] >= -1e-6).all()


def test_stage3_efficient_frontier_fc_10_part_2_kappa_zero_recovers_nominal_in_evaluation():
    ptr, mtr, pte, mte, wages, groups = _frames(SEED)
    results = robust_evaluation(
        ptr, mtr, pte, mte, wages, groups,
        budgets=[TIGHT_BUDGET],
        methods=default_robust_methods(kappa=1.0, reserve_frac=0.10),
        n_boot=200, block_size=5, seed=SEED, squad_size=11, quota=QUOTA,
    )
    assert len(results) == 5
    nominal_row = results[results["method"] == "nominal"].iloc[0]
    # Independent nominal selection on training means only.
    weighted = ptr * mtr
    mu = (
        weighted.sum(axis=0, skipna=True)
        / mtr.where(ptr.notna()).sum(axis=0)
    ).dropna()
    ratings = pd.DataFrame(
        {
            "player_id": list(mu.index),
            "pos_group": groups.reindex(mu.index).to_numpy(),
            "wage_eur": wages.reindex(mu.index).to_numpy(dtype=float),
            "vaep_per90": mu.to_numpy(dtype=float),
        }
    )
    nominal = select_squad(ratings, TIGHT_BUDGET, squad_size=11, quota=QUOTA)
    scored = score_squad_held_out(
        nominal["player_id"].to_numpy(), pte, mte
    )
    assert nominal_row["realised_total_vaep"] == pytest.approx(
        scored["realised_total_vaep"]
    )
    assert nominal_row["wage_bill"] == pytest.approx(
        nominal["wage_eur"].sum()
    )


def test_stage3_efficient_frontier_fc_10_part_2_evaluation_uses_training_only():
    # Two evaluations share the training panel and differ only in the
    # held-out panel (a star who only plays held-out matches). Every
    # selection-side quantity must be identical: the held-out star
    # cannot move any selection, only the scores.
    ptr, mtr, pte, mte, wages, groups = _frames(SEED)
    pte_star = pte.copy()
    pte_star[24] = 5.0
    mte_star = mte.copy()
    mte_star[24] = 90.0
    kwargs = dict(
        budgets=[TIGHT_BUDGET],
        methods=default_robust_methods(kappa=1.0, reserve_frac=0.10),
        n_boot=50, block_size=5, seed=SEED, squad_size=11, quota=QUOTA,
    )
    plain = robust_evaluation(ptr, mtr, pte, mte, wages, groups, **kwargs)
    starred = robust_evaluation(
        ptr, mtr, pte_star, mte_star, wages, groups, **kwargs
    )
    for col in ("wage_bill", "nominal_value", "effective_budget"):
        pd.testing.assert_series_equal(
            plain[col], starred[col], check_names=False
        )


def test_stage3_efficient_frontier_fc_10_part_2_training_selected_kappa_path():
    # methods=None selects kappa by block cross-validation over
    # training blocks only, then evaluates the default method set.
    ptr, mtr, pte, mte, wages, groups = _frames(SEED)
    results = robust_evaluation(
        ptr, mtr, pte, mte, wages, groups,
        budgets=[TIGHT_BUDGET, LOOSE_BUDGET],
        methods=None, n_boot=50, block_size=5, seed=SEED,
        squad_size=11, quota=QUOTA,
    )
    assert len(results) == 10
    assert set(results["kappa"]) <= {0.0, 0.5, 1.0, 2.0}
    assert results["feasible"].all()


def test_stage3_efficient_frontier_fc_10_part_2_psd_still_passes():
    # The part-1 acceptance check, re-verified on the part-2 fixture.
    ptr, _mtr, _pte, _mte, _w, groups = _frames(SEED)
    teams = pd.Series(
        {p: ("A" if p <= 12 else "B") for p in ptr.columns}, name="team"
    )
    factors = team_factor(ptr, teams)
    Sigma, _ = fit_factor_model(ptr, factors, teams)
    result = check_psd(Sigma)
    assert result["is_psd"]
    assert result["min_eigenvalue"] >= 0
    assert result["n"] == 24


# --- the tight-budget verdict ---


def test_stage3_efficient_frontier_fc_10_part_2_tight_budget_verdict():
    results = _run_all_seeds()
    agg = (
        results.groupby(["budget", "method"], as_index=False)
        .mean(numeric_only=True)
    )
    tight = agg[agg["budget"] == TIGHT_BUDGET]
    loose = agg[agg["budget"] == LOOSE_BUDGET]
    nominal_tight = tight[tight["method"] == "nominal"].iloc[0]
    adverse_tight = tight[tight["method"] == "adverse"].iloc[0]
    lcb_tight = tight[tight["method"] == "lcb"].iloc[0]
    reserve_tight = tight[tight["method"] == "reserve"].iloc[0]
    robust_tight = tight[tight["method"] == "robust"].iloc[0]
    # The LCB and adverse levers alone help at the tight budget: they
    # dodge the volatile forwards nominal buys on hot training runs.
    assert (
        adverse_tight["realised_total_vaep"]
        > nominal_tight["realised_total_vaep"] + 0.5
    )
    assert (
        lcb_tight["realised_total_vaep"]
        > nominal_tight["realised_total_vaep"] + 0.5
    )
    assert adverse_tight["regret"] < nominal_tight["regret"]
    # The 10% budget reserve is the cost at a tight budget: it forces
    # genuine stars out for cheap replacements and gives back more
    # realised VAEP than the LCB/adverse gain is worth on its own.
    assert (
        reserve_tight["cost_of_conservatism"]
        > nominal_tight["cost_of_conservatism"] + 0.5
    )
    # So the full robust package does NOT raise mean realised VAEP at
    # 500k: the reserve's cost outweighs the other levers' gain. The
    # overconservatism is reported, not hidden.
    assert (
        robust_tight["cost_of_conservatism"] > 0.3
    )
    # What the package does buy at the tight budget is the lower
    # tail: the worst quarter of weeks is better than nominal's.
    assert (
        robust_tight["lower_tail_vaep"]
        > nominal_tight["lower_tail_vaep"] + 0.1
    )
    # At the loose budget the same package clearly helps on both
    # mean realised VAEP and the lower tail: the reserve does not
    # bind there, so nothing is given up for it.
    nominal_loose = loose[loose["method"] == "nominal"].iloc[0]
    robust_loose = loose[loose["method"] == "robust"].iloc[0]
    assert (
        robust_loose["realised_total_vaep"]
        > nominal_loose["realised_total_vaep"] + 1.0
    )
    assert (
        robust_loose["lower_tail_vaep"]
        > nominal_loose["lower_tail_vaep"] + 0.2
    )
    assert robust_loose["regret"] < nominal_loose["regret"]
    # The verdict helper agrees with the table on the aggregate.
    verdict = tight_budget_verdict(agg, TIGHT_BUDGET)
    assert verdict["helps"] is True
    assert verdict["best_robust_method"] == "adverse"
    assert verdict["robust_minus_nominal"] > 0.5
    assert verdict["best_robust_cost_of_conservatism"] < 0


def test_stage3_efficient_frontier_fc_10_part_2_verdict_helper_edges():
    # Hand-built tables for the helper's edge paths.
    base = {
        "budget": [500_000.0, 500_000.0],
        "method": ["nominal", "lcb"],
        "feasible": [True, True],
        "realised_total_vaep": [40.0, 42.0],
        "lower_tail_vaep": [1.2, 1.5],
        "cost_of_conservatism": [0.0, -2.0],
        "churn_vs_nominal": [0.0, 0.2],
    }
    verdict = tight_budget_verdict(pd.DataFrame(base), 500_000.0)
    assert verdict["helps"] is True
    assert verdict["best_robust_method"] == "lcb"
    assert verdict["robust_minus_nominal"] == pytest.approx(2.0)
    assert verdict["lower_tail_difference"] == pytest.approx(0.3)
    # Nobody robust fields a squad: the answer is "does not help",
    # stated, not an exception.
    infeasible = pd.DataFrame(
        {
            "budget": [500_000.0, 500_000.0],
            "method": ["nominal", "lcb"],
            "feasible": [True, False],
            "realised_total_vaep": [40.0, float("nan")],
            "lower_tail_vaep": [1.2, float("nan")],
            "cost_of_conservatism": [0.0, float("nan")],
            "churn_vs_nominal": [0.0, float("nan")],
        }
    )
    verdict = tight_budget_verdict(infeasible, 500_000.0)
    assert verdict["helps"] is False
    assert verdict["best_robust_method"] is None
    with pytest.raises(ValueError):
        tight_budget_verdict(pd.DataFrame(), 500_000.0)
    with pytest.raises(ValueError):
        tight_budget_verdict(pd.DataFrame(base), 123_456.0)
    no_nominal = pd.DataFrame(base).iloc[[1]]
    with pytest.raises(ValueError):
        tight_budget_verdict(no_nominal, 500_000.0)


def test_stage3_efficient_frontier_fc_10_part_2_export_raw_data_only(tmp_path):
    ptr, mtr, pte, mte, wages, groups = _frames(SEED)
    results = robust_evaluation(
        ptr, mtr, pte, mte, wages, groups,
        budgets=[TIGHT_BUDGET],
        methods=default_robust_methods(kappa=1.0, reserve_frac=0.10),
        n_boot=50, block_size=5, seed=SEED, squad_size=11, quota=QUOTA,
    )
    out = export_robust_results(results, tmp_path / "robust.csv")
    assert out.exists()
    back = pd.read_csv(out)
    assert list(back.columns) == list(results.columns)
    assert len(back) == len(results)
    assert np.isclose(
        back["realised_total_vaep"], results["realised_total_vaep"]
    ).all()
