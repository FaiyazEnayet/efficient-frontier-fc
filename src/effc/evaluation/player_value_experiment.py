"""Player-value experiment: compare the five baselines end to end.

One stage runs on a fit/select/validate split of per-match VAEP rows:

* fit window: rows strictly before ``fit_cutoff``,
* select window: rows from ``fit_cutoff`` up to ``validate_start``,
* validate window: rows from ``validate_start`` on.

Shrink strength k and the uncertainty blend kappa are chosen on the
fit/select split only, then forecasts are rebuilt on all training rows
(fit plus select). Exposure is fitted on training rows only. The
validation window is scored exactly once, and the confirmatory stage
repeats the whole protocol at later cutoffs with disjoint windows.

Scoring goes through the part 1 independent oracle
(``evaluation.player_value_oracle``): held-forward per-player squared
and absolute error, minutes prediction quality, rank correlation and
top-k stability, players with missing later appearances, and
position-specific errors. Squad value is measured separately with the
optimizer: each baseline picks a 23-man squad under the wage budget by
expected total value (forecast per-90 times predicted minutes), and
realized total VAEP and regret against the oracle squad are reported.
"""

from __future__ import annotations

import pandas as pd

from effc.backtest.runner import squad_realized_score
from effc.evaluation import player_value_oracle as oracle_mod
from effc.models import player_exposure as exposure_mod
from effc.models import player_value as pv
from effc.portfolio.portfolio import select_squad

BASELINES = ("raw", "group_mean", "fixed_shrink", "empirical_bayes", "uncertainty_aware")
TOP_K = 10


def _split(rows: pd.DataFrame, fit_cutoff, validate_start):
    rows = rows.copy()
    rows["match_date"] = pd.to_datetime(rows["match_date"])
    fit = rows[rows["match_date"] < pd.to_datetime(fit_cutoff)]
    select = rows[
        (rows["match_date"] >= pd.to_datetime(fit_cutoff))
        & (rows["match_date"] < pd.to_datetime(validate_start))
    ]
    validate = rows[rows["match_date"] >= pd.to_datetime(validate_start)]
    train = rows[rows["match_date"] < pd.to_datetime(validate_start)]
    return fit, select, validate, train


def run_stage(
    vaep_rows: pd.DataFrame,
    players: pd.DataFrame,
    fit_cutoff,
    validate_start,
    budgets: list[float],
    k_grid: tuple[float, ...] = pv.DEFAULT_K_GRID,
    kappa_grid: tuple[float, ...] = pv.DEFAULT_KAPPA_GRID,
) -> dict:
    """Run one fit/select/validate stage and return every measured table."""
    vaep_rows = vaep_rows.copy()
    if "pos_group" not in vaep_rows.columns:
        vaep_rows = vaep_rows.merge(
            players[["player_id", "pos_group"]], on="player_id", how="left"
        )
    fit, select, validate, train = _split(vaep_rows, fit_cutoff, validate_start)
    if fit.empty or select.empty or validate.empty:
        raise ValueError("stage needs non-empty fit, select and validate windows")
    horizon = int(validate["match_id"].nunique())

    fit_agg = pv.aggregate_players(fit)
    select_agg = pv.aggregate_players(select)
    train_agg = pv.aggregate_players(train)
    valid_agg = pv.aggregate_players(validate)

    targets_fit, _ = pv.group_targets(fit_agg)
    chosen_k, k_scores = pv.select_shrink_k(fit_agg, select_agg, targets_fit, k_grid)
    tuned_fit = pv.forecast_tuned_shrink(fit_agg, targets_fit, chosen_k)
    realized_select = select_agg.set_index("player_id")["vaep_per90_raw"]
    chosen_kappa, kappa_scores = pv.select_kappa(
        tuned_fit, targets_fit, realized_select, kappa_grid
    )

    targets_train, _ = pv.group_targets(train_agg)
    forecasts = {
        "raw": pv.forecast_raw(train_agg),
        "group_mean": pv.forecast_group_mean(train_agg, targets_train),
        "fixed_shrink": pv.forecast_fixed_shrink(train_agg, targets_train),
        "empirical_bayes": pv.forecast_tuned_shrink(
            train_agg, targets_train, chosen_k
        ),
    }
    forecasts["uncertainty_aware"] = pv.forecast_uncertainty_aware(
        forecasts["empirical_bayes"], targets_train, chosen_kappa
    )

    exposure = exposure_mod.fit_exposure(train, validate_start, horizon)
    realized_minutes = (
        validate.groupby("player_id")["minutes"].sum().rename("realized_minutes")
    )
    exposure = exposure.merge(
        realized_minutes, on="player_id", how="left"
    )
    exposure["realized_minutes"] = exposure["realized_minutes"].fillna(0.0)

    realized_per90 = valid_agg.set_index("player_id")["vaep_per90_raw"]
    pos_group = train_agg.set_index("player_id")["pos_group"]
    minutes_quality = oracle_mod.minutes_prediction_quality(
        exposure.set_index("player_id")["pred_minutes"],
        exposure.set_index("player_id")["realized_minutes"],
    )

    wages = players.set_index("player_id")["wage_eur"]
    train_minutes = train_agg.set_index("player_id")["minutes"]
    realized_totals = valid_agg.set_index("player_id")["vaep"]
    oracle_frame = train_agg[["player_id", "pos_group"]].copy()
    oracle_frame["wage_eur"] = oracle_frame["player_id"].map(wages)
    oracle_frame["realized_total"] = oracle_frame["player_id"].map(
        realized_totals
    ).fillna(0.0)

    def _oracle_total(budget: float) -> float:
        oracle_squad = select_squad(
            oracle_frame, float(budget), value_col="realized_total"
        )
        score, _ = squad_realized_score(oracle_squad, validate)
        return score

    baseline_rows = []
    squad_rows = []
    position_rows = []
    for name in BASELINES:
        fc = forecasts[name]
        scored = oracle_mod.held_forward_errors(fc, realized_per90)
        topk = oracle_mod.top_k_overlap(fc, realized_per90, TOP_K)
        baseline_rows.append(
            {
                "baseline": name,
                "mse": scored["mse"],
                "mae": scored["mae"],
                "bias": scored["bias"],
                "n_scored": scored["n_scored"],
                "spearman": oracle_mod.rank_correlation(fc, realized_per90),
                "top10_overlap": topk["overlap_share"],
                "minutes_mae": minutes_quality["mae"],
            }
        )
        for group, cell in oracle_mod.errors_by_position(
            fc, realized_per90, pos_group
        ).items():
            position_rows.append(
                {
                    "baseline": name,
                    "pos_group": group,
                    "n_scored": cell["n"],
                    "mse": cell["mse"],
                    "mae": cell["mae"],
                }
            )
        totals = exposure_mod.predicted_totals(fc, exposure)
        ratings = train_agg[["player_id", "pos_group"]].copy()
        ratings["wage_eur"] = ratings["player_id"].map(wages)
        ratings["vaep_per90"] = ratings["player_id"].map(fc)
        ratings["exp_contrib"] = ratings["player_id"].map(
            totals.set_index("player_id")["pred_total_vaep"]
        )
        for budget in budgets:
            try:
                squad = select_squad(ratings, float(budget), value_col="exp_contrib")
                oracle_score = _oracle_total(float(budget))
            except RuntimeError:
                continue
            score, n_un = squad_realized_score(squad, validate)
            squad_rows.append(
                {
                    "baseline": name,
                    "budget": float(budget),
                    "realized_total": score,
                    "oracle_total": oracle_score,
                    "regret": oracle_score - score,
                    "n_unavailable": int(n_un),
                    "n_selected": int(len(squad)),
                }
            )

    # Incumbent squad policy: fixed shrink paired with training minutes,
    # the approximation the contract replaces with predicted exposure.
    incumbent = train_agg[["player_id", "pos_group"]].copy()
    incumbent["wage_eur"] = incumbent["player_id"].map(wages)
    incumbent["vaep_per90"] = incumbent["player_id"].map(forecasts["fixed_shrink"])
    incumbent["exp_contrib"] = (
        incumbent["player_id"].map(train_minutes) * incumbent["vaep_per90"] / 90.0
    )
    for budget in budgets:
        try:
            squad = select_squad(incumbent, float(budget), value_col="exp_contrib")
            oracle_score = _oracle_total(float(budget))
        except RuntimeError:
            continue
        score, n_un = squad_realized_score(squad, validate)
        squad_rows.append(
            {
                "baseline": "incumbent_first_half_minutes",
                "budget": float(budget),
                "realized_total": score,
                "oracle_total": oracle_score,
                "regret": oracle_score - score,
                "n_unavailable": int(n_un),
                "n_selected": int(len(squad)),
            }
        )

    missing_report = oracle_mod.missing_later_appearances(
        train_agg["player_id"], valid_agg["player_id"]
    )
    missing = train_agg[
        train_agg["player_id"].isin(missing_report["missing_ids"])
    ][["player_id", "pos_group", "minutes", "vaep_per90_raw"]].copy()
    missing["forecast_per90_tuned"] = missing["player_id"].map(
        forecasts["empirical_bayes"]
    )
    missing["pred_minutes"] = missing["player_id"].map(
        exposure.set_index("player_id")["pred_minutes"]
    )
    missing["realized_minutes"] = 0.0

    return {
        "chosen_k": chosen_k,
        "k_scores": k_scores,
        "chosen_kappa": chosen_kappa,
        "kappa_scores": kappa_scores,
        "horizon_matches": horizon,
        "forecasts": forecasts,
        "exposure": exposure,
        "baselines": pd.DataFrame(baseline_rows),
        "squads": pd.DataFrame(squad_rows),
        "missing": missing.reset_index(drop=True),
        "position_errors": pd.DataFrame(position_rows),
    }


def run_player_value_experiment(
    vaep_rows: pd.DataFrame,
    players: pd.DataFrame,
    fit_cutoff,
    validate_start,
    budgets: list[float],
    confirm_fit_cutoff=None,
    confirm_validate_start=None,
    k_grid: tuple[float, ...] = pv.DEFAULT_K_GRID,
    kappa_grid: tuple[float, ...] = pv.DEFAULT_KAPPA_GRID,
) -> dict:
    """Full experiment: validation stage plus confirmatory future stage.

    The confirmatory stage repeats the protocol at later cutoffs with
    disjoint windows, so its hyperparameters and exposure are selected
    from its own earlier data only. Pass both confirm cutoffs to run it;
    otherwise only the validation stage is returned.
    """
    out = run_stage(
        vaep_rows, players, fit_cutoff, validate_start, budgets, k_grid, kappa_grid
    )
    out["confirm"] = None
    if confirm_fit_cutoff is not None and confirm_validate_start is not None:
        out["confirm"] = run_stage(
            vaep_rows,
            players,
            confirm_fit_cutoff,
            confirm_validate_start,
            budgets,
            k_grid,
            kappa_grid,
        )
    return out
