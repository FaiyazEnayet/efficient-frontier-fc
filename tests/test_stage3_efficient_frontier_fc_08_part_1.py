"""Stage 3 U08 part 1: better player ratings and forecast availability.

The contract under test: ratings.build_ratings() shrinks observed per-90
toward the position-group mean with a fixed minutes/(minutes+900) weight,
and the backtest approximates future contribution by first-half minutes
times per-90, which assumes stable exposure and availability. Part 1
builds the source contract only: the five player-value baselines (raw
VAEP/90, constant group mean, fixed shrink, empirical-Bayes tuned shrink,
uncertainty-aware forecast), training-only hyperparameter selection, and
availability estimates derived solely from past matches, plus a baseline
capture on the frozen U04 fixture and an independent oracle.

No performance promotion here: nothing in the shipped ratings, backtest,
or pipeline changes, no model is retrained, and no improvement is
claimed. The parent U08 scope stays open for part 2.

Before the U08 part 1 implementation these tests fail: there is no
effc.models.player_value module and no effc.models.player_exposure
module. No network is used by these tests; the only real data involved
is already committed in the repo (the frozen forward fixture).
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

from effc.models import player_exposure as px
from effc.models import player_value as pv
from effc.ratings.ratings import build_ratings

_FIXTURE_PATH = os.path.join(
    os.path.dirname(__file__), "fixtures", "forward_backtest",
    "forward_fixture.json")
_FIXTURE_TEAM = "Fixture XI"


def _load_fixture():
    with open(_FIXTURE_PATH) as fh:
        return json.load(fh)


def _aggregate(rows):
    """Independent per-player aggregate: plain sums, not module code."""
    by_player = {}
    for r in rows:
        agg = by_player.setdefault(
            r["player_id"], {"vaep": 0.0, "minutes": 0.0, "matches": 0})
        agg["vaep"] += float(r["vaep"])
        agg["minutes"] += float(r["minutes"])
        agg["matches"] += 1
    return by_player


def _fit_select_validate_frames(fixture):
    """Three disjoint windows from the frozen fixture, by match date.

    fit: before 2015-10-01; select: 2015-10-01 to 2015-12-31;
    validate: from 2016-01-01. Selection uses only fit and select data;
    validation is scored once, never used for tuning.
    """
    players = {p["player_id"]: p for p in fixture["players"]}
    rows = fixture["vaep_rows"]
    fit_rows = [r for r in rows if r["match_date"] < "2015-10-01"]
    sel_rows = [r for r in rows
                if "2015-10-01" <= r["match_date"] <= "2015-12-31"]
    val_rows = [r for r in rows if r["match_date"] >= "2016-01-01"]
    fit_agg = _aggregate(fit_rows)
    sel_agg = _aggregate(sel_rows)
    val_agg = _aggregate(val_rows)

    def frame(agg, with_groups):
        out = []
        for pid in sorted(agg):
            a = agg[pid]
            row = {
                "player_id": pid,
                "vaep": a["vaep"],
                "minutes": a["minutes"],
                "matches": a["matches"],
            }
            if with_groups:
                row["pos_group"] = players[pid]["pos_group"]
            if a["minutes"] > 0:
                row["vaep_per90_raw"] = a["vaep"] / a["minutes"] * 90.0
            else:
                row["vaep_per90_raw"] = 0.0
            out.append(row)
        return pd.DataFrame(out)

    fit = frame(fit_agg, True)
    select = frame(sel_agg, False)
    validate = frame(val_agg, False)
    se = pv.per_match_standard_error(
        pd.DataFrame(fit_rows)[["player_id", "match_id", "vaep", "minutes"]])
    fit = fit.merge(se, on="player_id", how="left")
    fit["se_per90"] = fit["se_per90"].fillna(0.0)
    return fit, select, validate


def _fixture_ratings_frames(fixture, cutoff):
    """build_ratings inputs from fixture rows strictly before cutoff."""
    players = {p["player_id"]: p for p in fixture["players"]}
    rows = [r for r in fixture["vaep_rows"] if r["match_date"] < cutoff]
    pm_rows = []
    min_rows = []
    for r in rows:
        pm_rows.append({
            "match_id": r["match_id"],
            "player_id": r["player_id"],
            "player": players[r["player_id"]]["player"],
            "team": _FIXTURE_TEAM,
            "vaep": r["vaep"],
        })
        min_rows.append({
            "match_id": r["match_id"],
            "player_id": r["player_id"],
            "minutes": r["minutes"],
            "position": players[r["player_id"]]["pos_group"],
        })
    wage_rows = []
    for pid in sorted(players):
        p = players[pid]
        wage_rows.append({
            "player": p["player"],
            "team": _FIXTURE_TEAM,
            "wage_eur": float(p["wage_eur"]),
            "value_eur": float(p["wage_eur"]) * 10.0,
            "pos_group": p["pos_group"],
            "matched": True,
            "match_type": "exact",
            "wage_source": "fixture",
        })
    return (pd.DataFrame(pm_rows), pd.DataFrame(min_rows),
            pd.DataFrame(wage_rows))


def test_stage3_efficient_frontier_fc_08_part_1_fixed_shrink_matches_build_ratings():
    """Fixed-shrink baseline reproduces build_ratings exactly (k=900)."""
    fixture = _load_fixture()
    pm, mins, wmap = _fixture_ratings_frames(fixture, "2015-11-01")
    ratings = build_ratings(pm, mins, wmap, min_minutes=60, shrink_k=900.0)
    assert len(ratings) == 40
    assert ratings.attrs["wage_join_audit"]["n_retained"] == 40
    fixed = pv.fixed_shrink_value(ratings, shrink_k=900.0)
    diff = (fixed["vaep_per90_fixed"] - ratings["vaep_per90"]).abs().max()
    assert diff < 1e-12


def test_stage3_efficient_frontier_fc_08_part_1_oracle_shrink_formula():
    """Hand-computed shrinkage: 90 min, raw 1.8, prior 0.6, k=900."""
    frame = pd.DataFrame([{
        "player_id": 1, "pos_group": "FWD", "vaep_per90_raw": 1.8,
        "minutes": 90.0, "matches": 1,
    }])
    got = pv.shrink_value(1.8, 0.6, 90.0, 900.0)
    assert abs(got - 0.7090909090909091) < 1e-12
    assert pv.shrink_value(1.8, 0.6, 0.0, 900.0) == pytest.approx(0.6)
    assert abs(pv.shrink_value(1.8, 0.6, 90000.0, 900.0) - 1.8) < 0.02
    assert frame is not None


def test_stage3_efficient_frontier_fc_08_part_1_oracle_tune_k_selects_argmin():
    """Independent argmin: inline MSE loop over candidate k values."""
    fit = pd.DataFrame([
        {"player_id": 1, "pos_group": "FWD", "vaep_per90_raw": 2.0,
         "minutes": 90.0, "matches": 1},
        {"player_id": 2, "pos_group": "FWD", "vaep_per90_raw": 0.4,
         "minutes": 900.0, "matches": 10},
        {"player_id": 3, "pos_group": "FWD", "vaep_per90_raw": 1.0,
         "minutes": 90.0, "matches": 1},
    ])
    select = pd.DataFrame([
        {"player_id": 1, "vaep_per90_raw": 0.8, "minutes": 90.0},
        {"player_id": 2, "vaep_per90_raw": 0.45, "minutes": 90.0},
        {"player_id": 3, "vaep_per90_raw": 0.6, "minutes": 90.0},
    ])
    candidates = [90.0, 900.0, 9000.0]
    # Independent oracle: plain-arithmetic MSE per candidate k.
    prior = 2.0 / 3.0 + 0.4 / 3.0 + 1.0 / 3.0
    oracle_mses = {}
    for k in candidates:
        sq = 0.0
        for (_, f), (_, s) in zip(fit.iterrows(), select.iterrows()):
            w = f["minutes"] / (f["minutes"] + k)
            pred = w * f["vaep_per90_raw"] + (1 - w) * prior
            sq += (pred - s["vaep_per90_raw"]) ** 2
        oracle_mses[k] = sq / 3.0
    best_k, table = pv.tune_shrink_k(fit, select, candidates)
    assert best_k == min(oracle_mses, key=oracle_mses.get)
    assert best_k == 900.0
    for _, row in table.iterrows():
        assert abs(row["mse"] - oracle_mses[row["shrink_k"]]) < 1e-12


def test_stage3_efficient_frontier_fc_08_part_1_tuned_shrink_uses_training_only_means():
    """Group means come from the fit window, never the select window."""
    fit = pd.DataFrame([
        {"player_id": 1, "pos_group": "MID", "vaep_per90_raw": 1.0,
         "minutes": 90.0, "matches": 1},
        {"player_id": 2, "pos_group": "MID", "vaep_per90_raw": 0.0,
         "minutes": 90.0, "matches": 1},
    ])
    select = pd.DataFrame([
        {"player_id": 1, "vaep_per90_raw": 5.0, "minutes": 90.0},
        {"player_id": 2, "vaep_per90_raw": 5.0, "minutes": 90.0},
    ])
    # Fit-window group mean is 0.5; a select-window mean would be 5.0.
    # With k=900 and 90 minutes, w = 90/990, so player 1 must be
    # (90*1.0 + 900*0.5)/990 = 540/990 = 0.5454545...
    frame = pv.build_value_frame(fit, tuned_k=900.0, kappa=0.0)
    got = frame.loc[frame["player_id"] == 1, "tuned_shrink"].iloc[0]
    assert abs(got - 0.5454545454545454) < 1e-12
    best_k, _ = pv.tune_shrink_k(fit, select, [900.0])
    assert best_k == 900.0


def test_stage3_efficient_frontier_fc_08_part_1_hierarchical_mean_falls_back():
    """Thin role cells fall back to the group mean, thin groups to global."""
    frame = pd.DataFrame([
        {"player_id": 1, "pos_group": "DEF", "role": "CB",
         "vaep_per90_raw": 1.0},
        {"player_id": 2, "pos_group": "DEF", "role": "CB",
         "vaep_per90_raw": 1.2},
        {"player_id": 3, "pos_group": "DEF", "role": "FB",
         "vaep_per90_raw": 0.4},
        {"player_id": 4, "pos_group": "MID", "role": "CM",
         "vaep_per90_raw": 0.8},
    ])
    prior = pv.hierarchical_group_mean(
        frame, "vaep_per90_raw", ("pos_group", "role"), min_group_n=2)
    assert abs(prior.iloc[0] - 1.1) < 1e-12
    assert abs(prior.iloc[1] - 1.1) < 1e-12
    assert abs(prior.iloc[2] - (1.0 + 1.2 + 0.4) / 3.0) < 1e-12
    assert abs(prior.iloc[3] - (1.0 + 1.2 + 0.4 + 0.8) / 4.0) < 1e-12


def test_stage3_efficient_frontier_fc_08_part_1_uncertainty_kappa_zero_recovers_point():
    """kappa=0 recovers the tuned-shrink point estimate exactly."""
    fit = pd.DataFrame([
        {"player_id": 1, "pos_group": "FWD", "vaep_per90_raw": 1.8,
         "minutes": 90.0, "matches": 1, "se_per90": 0.5},
        {"player_id": 2, "pos_group": "FWD", "vaep_per90_raw": 0.2,
         "minutes": 900.0, "matches": 10, "se_per90": 0.1},
    ])
    frame = pv.build_value_frame(fit, tuned_k=900.0, kappa=0.0)
    assert (frame["uncertainty_aware"] - frame["tuned_shrink"]).abs().max() < 1e-12


def test_stage3_efficient_frontier_fc_08_part_1_uncertainty_penalizes_thin_samples():
    """Same raw and prior: the low-minutes player loses more at kappa=1."""
    fit = pd.DataFrame([
        {"player_id": 1, "pos_group": "FWD", "vaep_per90_raw": 1.0,
         "minutes": 90.0, "matches": 1, "se_per90": 0.9},
        {"player_id": 2, "pos_group": "FWD", "vaep_per90_raw": 1.0,
         "minutes": 900.0, "matches": 10, "se_per90": 0.1},
    ])
    frame = pv.build_value_frame(fit, tuned_k=900.0, kappa=1.0)
    loss_thin = frame.loc[frame["player_id"] == 1, "tuned_shrink"].iloc[0] - \
        frame.loc[frame["player_id"] == 1, "uncertainty_aware"].iloc[0]
    loss_thick = frame.loc[frame["player_id"] == 2, "tuned_shrink"].iloc[0] - \
        frame.loc[frame["player_id"] == 2, "uncertainty_aware"].iloc[0]
    assert abs(loss_thin - 0.9) < 1e-12
    assert abs(loss_thick - 0.1) < 1e-12
    assert loss_thin > loss_thick


def test_stage3_efficient_frontier_fc_08_part_1_group_mean_baseline_constant():
    """Constant group-mean baseline assigns one value per position group."""
    fit = pd.DataFrame([
        {"player_id": 1, "pos_group": "DEF", "vaep_per90_raw": 1.0,
         "minutes": 90.0, "matches": 1, "se_per90": 0.0},
        {"player_id": 2, "pos_group": "DEF", "vaep_per90_raw": 0.0,
         "minutes": 90.0, "matches": 1, "se_per90": 0.0},
        {"player_id": 3, "pos_group": "FWD", "vaep_per90_raw": 2.0,
         "minutes": 90.0, "matches": 1, "se_per90": 0.0},
    ])
    frame = pv.build_value_frame(fit, tuned_k=900.0, kappa=0.0)
    defs = frame.loc[frame["pos_group"] == "DEF", "group_mean"].unique()
    assert len(defs) == 1 and abs(defs[0] - 0.5) < 1e-12
    assert abs(frame.loc[frame["player_id"] == 3, "group_mean"].iloc[0] - 2.0) < 1e-12


def test_stage3_efficient_frontier_fc_08_part_1_exposure_oracle_hand_computed():
    """Hand-computed exposure: 8 of 10 matches at 90 minutes."""
    minutes = pd.DataFrame([
        {"player_id": 7, "match_id": m, "minutes": 90.0}
        for m in range(1, 9)
    ] + [
        {"player_id": 8, "match_id": m, "minutes": 90.0}
        for m in range(1, 11)
    ])
    history = px.player_exposure_history(minutes, team_match_ids=range(1, 11))
    row7 = history.loc[history["player_id"] == 7].iloc[0]
    row8 = history.loc[history["player_id"] == 8].iloc[0]
    assert abs(row7["participation_rate"] - 0.8) < 1e-12
    assert abs(row7["mean_minutes_when_played"] - 90.0) < 1e-12
    assert abs(row8["participation_rate"] - 1.0) < 1e-12
    pred = px.predict_exposure(history, n_future_matches=5)
    assert abs(pred.loc[pred["player_id"] == 7, "predicted_minutes"].iloc[0] - 360.0) < 1e-12
    assert abs(pred.loc[pred["player_id"] == 8, "predicted_minutes"].iloc[0] - 450.0) < 1e-12
    assert abs(px.expected_total_value(0.5, 360.0) - 2.0) < 1e-12


def test_stage3_efficient_frontier_fc_08_part_1_exposure_ignores_future_rows():
    """Post-cutoff rows must not change an availability estimate."""
    rows = pd.DataFrame([
        {"player_id": 7, "match_id": 1, "minutes": 90.0,
         "match_date": "2015-08-08"},
        {"player_id": 7, "match_id": 2, "minutes": 90.0,
         "match_date": "2015-08-15"},
        {"player_id": 7, "match_id": 3, "minutes": 90.0,
         "match_date": "2016-05-07"},
    ])
    past = px.exposure_before_cutoff(rows, "2015-11-01")
    assert len(past) == 2
    hist_past = px.player_exposure_history(
        past[["player_id", "match_id", "minutes"]], team_match_ids=[1, 2])
    hist_all = px.player_exposure_history(
        rows[["player_id", "match_id", "minutes"]], team_match_ids=[1, 2, 3])
    assert hist_past["participation_rate"].iloc[0] == 1.0
    assert hist_all["participation_rate"].iloc[0] == 1.0
    pred_past = px.predict_exposure(hist_past, 5)["predicted_minutes"].iloc[0]
    assert abs(pred_past - 450.0) < 1e-12


def test_stage3_efficient_frontier_fc_08_part_1_exposure_separates_rate_from_value():
    """Same intrinsic per-90, different availability, different totals."""
    minutes = pd.DataFrame([
        {"player_id": 7, "match_id": m, "minutes": 90.0} for m in range(1, 6)
    ] + [
        {"player_id": 8, "match_id": m, "minutes": 90.0} for m in range(1, 11)
    ])
    history = px.player_exposure_history(minutes, team_match_ids=range(1, 11))
    pred = px.predict_exposure(history, n_future_matches=10)
    total7 = px.expected_total_value(
        0.5, pred.loc[pred["player_id"] == 7, "predicted_minutes"].iloc[0])
    total8 = px.expected_total_value(
        0.5, pred.loc[pred["player_id"] == 8, "predicted_minutes"].iloc[0])
    assert abs(total7 - 2.5) < 1e-12
    assert abs(total8 - 5.0) < 1e-12
    assert total7 < total8


def test_stage3_efficient_frontier_fc_08_part_1_compare_baselines_five_rows():
    """Comparison covers all five baselines on genuinely later data."""
    fixture = _load_fixture()
    fit, select, validate = _fit_select_validate_frames(fixture)
    table = pv.compare_value_baselines(
        fit, select, validate,
        candidate_ks=[90.0, 300.0, 900.0, 2700.0],
        kappa_values=[0.0, 0.5, 1.0],
    )
    assert list(table["baseline"]) == [
        "raw", "group_mean", "fixed_shrink", "tuned_shrink",
        "uncertainty_aware",
    ]
    fixed = table.loc[table["baseline"] == "fixed_shrink"].iloc[0]
    assert fixed["selected_k"] == 900.0
    assert fixed["selected_kappa"] == 0.0
    assert np.isfinite(table["validation_mse"]).all()
    assert (table["n_scored"] > 0).all()
    # Independent oracle: realized validation total is a plain JSON sum.
    val_rows = [r for r in fixture["vaep_rows"]
                if r["match_date"] >= "2016-01-01"]
    scored_ids = set(validate.loc[validate["minutes"] > 0, "player_id"])
    realized = sum(r["vaep"] for r in val_rows
                   if r["player_id"] in scored_ids)
    assert abs(table["validation_total_realized"].iloc[0] - realized) < 1e-9


def test_stage3_efficient_frontier_fc_08_part_1_baseline_capture_fixture_totals():
    """Baseline capture: pinned first/second-half realized fixture totals."""
    fixture = _load_fixture()
    first = sum(r["vaep"] for r in fixture["vaep_rows"]
                if r["match_date"] < "2015-11-01")
    second = sum(r["vaep"] for r in fixture["vaep_rows"]
                 if r["match_date"] >= "2015-11-01")
    assert abs(first - 100.316) < 1e-9
    assert abs(second - 126.564) < 1e-9
    pm, mins, wmap = _fixture_ratings_frames(fixture, "2015-11-01")
    ratings = build_ratings(pm, mins, wmap, min_minutes=60, shrink_k=900.0)
    assert len(ratings) == 40
    assert ratings["minutes"].min() >= 60.0


def test_stage3_efficient_frontier_fc_08_part_1_invalid_inputs_fail_closed():
    """Negative minutes, non-positive k, and empty frames raise."""
    with pytest.raises(ValueError):
        pv.shrink_value(1.0, 0.5, -90.0, 900.0)
    with pytest.raises(ValueError):
        pv.shrink_value(1.0, 0.5, 90.0, 0.0)
    with pytest.raises(ValueError):
        pv.tune_shrink_k(pd.DataFrame([]), pd.DataFrame([]), [900.0])
    with pytest.raises(ValueError):
        px.predict_exposure(
            pd.DataFrame([{"player_id": 1, "participation_rate": 0.5,
                           "mean_minutes_when_played": 90.0}]),
            n_future_matches=-1)
    with pytest.raises(ValueError):
        px.exposure_before_cutoff(
            pd.DataFrame([{"player_id": 1, "match_id": 1, "minutes": 90.0}]),
            "2015-11-01")
