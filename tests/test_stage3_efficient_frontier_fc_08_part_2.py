"""Stage 3 U08 part 2: player-value experiments and squad value.

Part 1 froze the fixed shrinkage as the baseline, recorded the five
baselines as specifications, and built the independent oracle. Part 2
implements the baselines and runs the comparison: hierarchical targets
with role fallback, training-only selection of shrink strength and
uncertainty blend, availability from past matches only, and the
squad-level payoff measured as realized total VAEP and regret against
the oracle squad, on the validation stage and again on a later
confirmatory stage with disjoint windows.

Before the part 2 implementation these tests fail: there is no
models/player_value or models/player_exposure module and no
evaluation/player_value_experiment driver. No network is used; the only
data involved is the frozen U04 fixture already committed in the repo.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

from effc.evaluation import player_value_experiment as exp
from effc.models import player_exposure as exposure_mod
from effc.models import player_value as pv
from effc.ratings.ratings import build_ratings

_FIXTURE_PATH = os.path.join(
    os.path.dirname(__file__), "fixtures", "forward_backtest",
    "forward_fixture.json",
)
_FIT_CUTOFF = "2015-10-01"
_VALIDATE_START = "2016-01-01"
_CONFIRM_FIT = "2015-11-01"
_CONFIRM_VALIDATE = "2016-02-01"
_BUDGETS = [300000.0, 500000.0]


def _load_fixture():
    with open(_FIXTURE_PATH) as fh:
        return json.load(fh)


def _frames(fixture):
    rows = pd.DataFrame(fixture["vaep_rows"])
    rows["match_date"] = pd.to_datetime(rows["match_date"])
    players = pd.DataFrame(fixture["players"])
    return rows, players


def _run(fixture=None):
    fixture = fixture or _load_fixture()
    rows, players = _frames(fixture)
    return exp.run_player_value_experiment(
        rows, players, _FIT_CUTOFF, _VALIDATE_START, _BUDGETS,
        confirm_fit_cutoff=_CONFIRM_FIT,
        confirm_validate_start=_CONFIRM_VALIDATE,
    )


def _ratings_inputs(fixture, cutoff):
    """Frames for build_ratings from fixture rows strictly before cutoff."""
    rows, players = _frames(fixture)
    train = rows[rows["match_date"] < pd.to_datetime(cutoff)].copy()
    player_map = players.set_index("player_id")["player"]
    train["player"] = train["player_id"].map(player_map)
    train["team"] = "Fixture XI"
    player_match = train[["match_id", "player_id", "vaep", "player", "team"]]
    minutes = train[["match_id", "player_id", "minutes"]].copy()
    minutes["position"] = "MID"
    wage_map = players.copy()
    wage_map["team"] = "Fixture XI"
    wage_map["value_eur"] = wage_map["wage_eur"]
    wage_map["matched"] = True
    return player_match, minutes, wage_map


def test_stage3_efficient_frontier_fc_08_part_2_fixed_shrink_reproduces_build_ratings():
    fixture = _load_fixture()
    pm, mins, wmap = _ratings_inputs(fixture, _VALIDATE_START)
    rated = build_ratings(pm, mins, wmap, min_minutes=0.0, shrink_k=900.0)
    rows, _ = _frames(fixture)
    train = rows[rows["match_date"] < pd.to_datetime(_VALIDATE_START)]
    train = train.merge(
        pd.DataFrame(fixture["players"])[["player_id", "pos_group"]],
        on="player_id", how="left",
    )
    agg = pv.aggregate_players(train)
    targets, _ = pv.group_targets(agg)
    forecast = pv.forecast_fixed_shrink(agg, targets, k=900.0)
    ours = forecast.reindex(rated.set_index("player_id").index)
    ref = rated.set_index("player_id")["vaep_per90"]
    assert len(ours) == len(ref) == 40
    assert float(np.max(np.abs(ours.to_numpy() - ref.to_numpy()))) < 1e-12


def test_stage3_efficient_frontier_fc_08_part_2_tuned_k_training_only():
    out = _run()
    assert out["chosen_k"] == 90.0
    assert out["chosen_k"] in pv.DEFAULT_K_GRID
    # Scrambling validation VAEP must not move the chosen hyperparameters:
    # selection sees fit/select windows only.
    fixture = _load_fixture()
    rng = np.random.default_rng(7)
    for r in fixture["vaep_rows"]:
        if r["match_date"] >= _VALIDATE_START:
            r["vaep"] = float(rng.uniform(0.0, 2.0))
    scrambled = _run(fixture)
    assert scrambled["chosen_k"] == out["chosen_k"]
    assert scrambled["chosen_kappa"] == out["chosen_kappa"]
    for name in exp.BASELINES:
        pd.testing.assert_series_equal(
            scrambled["forecasts"][name], out["forecasts"][name]
        )


def test_stage3_efficient_frontier_fc_08_part_2_kappa_zero_identity():
    out = _run()
    tuned = out["forecasts"]["empirical_bayes"]
    rows, players = _frames(_load_fixture())
    train = rows[rows["match_date"] < pd.to_datetime(_VALIDATE_START)]
    train = train.merge(
        players[["player_id", "pos_group"]], on="player_id", how="left"
    )
    targets, _ = pv.group_targets(pv.aggregate_players(train))
    identity = pv.forecast_uncertainty_aware(tuned, targets, kappa=0.0)
    pd.testing.assert_series_equal(identity, tuned, check_names=False)
    assert float((identity - tuned).abs().max()) == 0.0
    assert out["chosen_kappa"] in pv.DEFAULT_KAPPA_GRID


def test_stage3_efficient_frontier_fc_08_part_2_hierarchical_role_fallback():
    agg = pd.DataFrame(
        {
            "player_id": list(range(12)),
            "vaep": [9.0] * 12,
            "minutes": [900.0] * 12,
            "matches": [10] * 12,
            "vaep_per90_raw": [0.9, 0.9, 0.1, 0.1, 0.1, 0.1,
                               0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            "pos_group": ["FWD"] * 6 + ["MID"] * 6,
        }
    )
    # A two-player role is too thin: those players fall back to the group.
    role = pd.Series(
        ["ST", "ST", "W", "W", "W", "W", "CM", "CM", "CM", "CM", "CM", "CM"],
        index=agg["player_id"],
    )
    targets, info = pv.hierarchical_targets(agg, role=role)
    assert info["level"][0] == "pos_group"
    assert info["level"][1] == "pos_group"
    # A four-player role is too thin: those players fall back to the group.
    assert info["level"][2] == "pos_group"
    assert targets[2] == pytest.approx(2.2 / 6.0)
    # A six-player role is supported: those players take the role mean.
    assert info["level"][6] == "role"
    assert targets[6] == pytest.approx(0.5)
    # Without roles this is exactly the position-group hierarchy.
    plain, _ = pv.hierarchical_targets(agg, role=None)
    grouped, _ = pv.group_targets(agg)
    pd.testing.assert_series_equal(plain, grouped)


def test_stage3_efficient_frontier_fc_08_part_2_season_league_only_where_supported():
    rows, _ = _frames(_load_fixture())
    # One season in the fixture: no contrast, so no adjustment at all.
    assert pv.season_league_adjustment(rows) == {}
    two = rows.copy()
    two["season_id"] = [27 if d < pd.Timestamp("2016-01-01") else 28
                        for d in two["match_date"]]
    adj = pv.season_league_adjustment(two, min_players=5)
    assert set(adj) == {(27, "all"), (28, "all")}
    assert all(np.isfinite(v) for v in adj.values())


def test_stage3_efficient_frontier_fc_08_part_2_exposure_past_matches_only():
    rows, _ = _frames(_load_fixture())
    train = rows[rows["match_date"] < pd.to_datetime(_CONFIRM_VALIDATE)]
    exposure = exposure_mod.fit_exposure(train, _CONFIRM_VALIDATE, 4)
    # Player 1 appeared in 6 of the 8 training matches, always 90 minutes.
    p1 = exposure.set_index("player_id").loc[1]
    assert p1["participation_rate"] == pytest.approx(0.75)
    assert p1["mean_minutes_when_played"] == pytest.approx(90.0)
    assert p1["pred_minutes"] == pytest.approx(270.0)
    # A row at or after the cutoff is refused, never silently absorbed.
    late = pd.concat([train, rows[rows["match_date"] >= "2016-02-01"].head(1)])
    with pytest.raises(ValueError, match="past matches only"):
        exposure_mod.fit_exposure(late, _CONFIRM_VALIDATE, 4)


def test_stage3_efficient_frontier_fc_08_part_2_predicted_totals_keep_rate_and_exposure_separate():
    forecast = pd.Series({1: 0.9, 2: 0.45}, name="empirical_bayes")
    exposure = pd.DataFrame(
        {"player_id": [1, 2], "pred_minutes": [270.0, 90.0]}
    )
    totals = exposure_mod.predicted_totals(forecast, exposure)
    assert totals.set_index("player_id").loc[1, "pred_total_vaep"] == pytest.approx(2.7)
    assert totals.set_index("player_id").loc[2, "pred_total_vaep"] == pytest.approx(0.45)
    assert "forecast_per90" in totals.columns
    assert "pred_minutes" in totals.columns


def test_stage3_efficient_frontier_fc_08_part_2_experiment_end_to_end():
    out = _run()
    base = out["baselines"]
    assert list(base["baseline"]) == list(exp.BASELINES)
    assert (base["n_scored"] == 40).all()
    assert base["mse"].notna().all() and (base["mse"] >= 0).all()
    assert base["mae"].notna().all() and (base["mae"] >= 0).all()
    assert base["spearman"].between(-1.0, 1.0).all()
    assert base["top10_overlap"].between(0.0, 1.0).all()
    assert base["minutes_mae"].notna().all()
    squads = out["squads"]
    assert set(squads["baseline"]) == set(exp.BASELINES) | {
        "incumbent_first_half_minutes"
    }
    assert (squads["n_selected"] == 23).all()
    assert (squads["regret"] >= -1e-9).all()
    assert (squads["oracle_total"] >= squads["realized_total"] - 1e-9).all()


def test_stage3_efficient_frontier_fc_08_part_2_improved_validation_total_value():
    out = _run()
    for stage in (out, out["confirm"]):
        squads = stage["squads"]
        incumbent = squads[squads["baseline"] == "incumbent_first_half_minutes"]
        best = squads[squads["baseline"].isin(exp.BASELINES)]
        for budget in _BUDGETS:
            inc = incumbent[incumbent["budget"] == budget]["realized_total"].iloc[0]
            top = best[best["budget"] == budget]["realized_total"].max()
            assert top > inc
    # The headline numbers on this fixture: group-mean squad beats the
    # incumbent approximation in both stages.
    primary = out["squads"]
    assert primary[
        (primary["baseline"] == "group_mean") & (primary["budget"] == 300000.0)
    ]["realized_total"].iloc[0] == pytest.approx(50.516, abs=1e-3)
    confirm = out["confirm"]["squads"]
    assert confirm[
        (confirm["baseline"] == "group_mean") & (confirm["budget"] == 300000.0)
    ]["realized_total"].iloc[0] == pytest.approx(39.504, abs=1e-3)


def test_stage3_efficient_frontier_fc_08_part_2_missing_appearances_reported():
    out = _run()
    assert out["missing"].empty
    missing = out["confirm"]["missing"]
    assert missing["player_id"].tolist() == [39]
    row = missing.iloc[0]
    assert row["pos_group"] == "FWD"
    assert row["realized_minutes"] == 0.0
    assert row["pred_minutes"] == pytest.approx(270.0)
    # The missing player is counted unavailable in confirmatory squads.
    assert (out["confirm"]["squads"]["n_unavailable"] >= 1).all()


def test_stage3_efficient_frontier_fc_08_part_2_position_specific_errors():
    out = _run()
    pos = out["position_errors"]
    assert set(pos["pos_group"]) == {"GK", "DEF", "MID", "FWD"}
    assert set(pos["baseline"]) == set(exp.BASELINES)
    assert pos["mse"].notna().all() and (pos["mse"] >= 0).all()
    # GK raw per-90 is the noisiest cell on this fixture.
    gk_raw = pos[(pos["baseline"] == "raw") & (pos["pos_group"] == "GK")]["mse"].iloc[0]
    assert gk_raw > 0.2


def test_stage3_efficient_frontier_fc_08_part_2_confirmatory_stage_disjoint():
    out = _run()
    confirm = out["confirm"]
    assert confirm is not None
    assert confirm["horizon_matches"] == 4
    assert confirm["chosen_k"] == 90.0
    assert confirm["baselines"]["n_scored"].iloc[0] == 39
    rows, _ = _frames(_load_fixture())
    primary_validate = set(
        rows[rows["match_date"] >= _VALIDATE_START]["match_id"]
    )
    confirm_validate = set(
        rows[rows["match_date"] >= _CONFIRM_VALIDATE]["match_id"]
    )
    assert confirm_validate < primary_validate


def test_stage3_efficient_frontier_fc_08_part_2_deterministic():
    first = _run()
    second = _run()
    pd.testing.assert_frame_equal(first["baselines"], second["baselines"])
    pd.testing.assert_frame_equal(first["squads"], second["squads"])
    pd.testing.assert_frame_equal(
        first["confirm"]["baselines"], second["confirm"]["baselines"]
    )


def test_stage3_efficient_frontier_fc_08_part_2_rank_and_topk_sane():
    out = _run()
    base = out["baselines"].set_index("baseline")
    # Group mean carries no per-player signal beyond position, yet its
    # rank correlation is positive on this fixture while raw is not.
    assert base.loc["group_mean", "spearman"] > 0.0
    assert base.loc["raw", "spearman"] < 0.0
    assert base.loc["group_mean", "top10_overlap"] >= base.loc["raw", "top10_overlap"]
