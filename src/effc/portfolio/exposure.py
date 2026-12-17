"""Projected exposure from past minutes (Stage 3 U11 part 2).

Part 1 shipped the joint roster and starting-XI selection with
exposure as a caller-supplied input contract and estimated none of
it. This module adds the opt-in estimator that fills that contract
from past data, plus the separately evaluated comparison harness.
Nothing here activates by default: the joint and two-stage selectors
keep their part 1 defaults, and a caller passes estimated exposures
explicitly when they want them.

The estimate, per player, from past minutes ``m``:

    raw share        r = clip(m / reference_minutes, 0, 1)
    starter exposure s = clip((m + prior_strength_minutes * prior_mean)
                              / (reference_minutes
                                 + prior_strength_minutes), 0, 1)
    bench exposure     = bench_fraction * s

Minutes are past data and the result is a projection, not a promise.
``reference_minutes`` is the past-minutes total that counts as a full
match share: total minutes alone do not identify a per-match share
without a denominator (matches available, team minutes, or an
established-starter scale), so the denominator is an explicit caller
parameter rather than a hidden constant. The prior enters as
``prior_strength_minutes`` pseudo-minutes played at ``prior_mean``
share, so shrinkage pulls low-minute players up from their raw share
toward the prior and high-minute players down from a clipped full
share, while projected exposure still rises monotonically with past
minutes: more past minutes never projects less exposure.
Bench exposure is a fixed fraction of starter exposure, so bench
never exceeds starter for any player, which the joint contract
requires.

The comparison harness keeps selection and evaluation apart. Both
selections are made under one exposure vector and then scored under a
separately specified evaluation exposure, so a claimed improvement
has to survive a yardstick that is not the exact vector the joint
selection optimized. That guards against fitting the selection
vector itself; it does not turn a projected-exposure yardstick into
realized match outcomes, and results should be stated in those terms.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from effc.portfolio.portfolio import SQUAD_SIZE
from effc.portfolio.joint_selection import (
    compare_joint_vs_two_stage,
    evaluate_deployment,
    validate_joint_selection,
)

DEFAULT_REFERENCE_MINUTES = 900.0
DEFAULT_PRIOR_STRENGTH_MINUTES = 450.0
DEFAULT_PRIOR_MEAN = 0.5
DEFAULT_BENCH_FRACTION = 0.25


def _parameter(value, label, *, minimum, maximum=None, exclusive_minimum=False):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a number, got {value}")
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a number, got {value}") from None
    if not np.isfinite(value):
        raise ValueError(f"{label} must be finite, got {value}")
    if exclusive_minimum and value <= minimum:
        raise ValueError(f"{label} must exceed {minimum}, got {value}")
    if not exclusive_minimum and value < minimum:
        raise ValueError(f"{label} must be at least {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{label} must be at most {maximum}, got {value}")
    return value


def estimate_exposure(ratings, *, minutes_col="minutes",
                      reference_minutes=DEFAULT_REFERENCE_MINUTES,
                      prior_strength_minutes=DEFAULT_PRIOR_STRENGTH_MINUTES,
                      prior_mean=DEFAULT_PRIOR_MEAN,
                      bench_fraction=DEFAULT_BENCH_FRACTION):
    """Estimate per-player starter and bench exposure from past minutes.

    ``ratings`` needs ``player_id`` and the minutes column. Returns a
    dict with ``starter_exposure`` and ``bench_exposure`` Series keyed
    by player_id (ready to pass to ``select_joint_squad``,
    ``two_stage_baseline`` or ``evaluate_deployment``), the unshrunk
    ``raw_share`` Series, the parameters used, and a plain-language
    description of what was estimated.

    Fails closed: missing columns, an empty pool, missing or
    duplicate player ids, negative or non-finite minutes, a
    non-positive reference, negative prior strength, and a prior mean
    or bench fraction outside [0, 1] all raise before any estimate is
    returned. A prior strength of zero is allowed and means no
    shrinkage: starter exposure is the raw clipped share.
    """
    for col in ("player_id", minutes_col):
        if col not in ratings.columns:
            raise ValueError(f"ratings needs a {col} column")
    if len(ratings) == 0:
        raise ValueError("ratings is empty: no players to estimate for")
    if ratings["player_id"].isna().any():
        raise ValueError("ratings has missing player_id values")
    if ratings["player_id"].duplicated().any():
        raise ValueError("ratings has duplicate player_id values")
    reference_minutes = _parameter(
        reference_minutes, "reference_minutes", minimum=0.0,
        exclusive_minimum=True)
    prior_strength_minutes = _parameter(
        prior_strength_minutes, "prior_strength_minutes", minimum=0.0)
    prior_mean = _parameter(
        prior_mean, "prior_mean", minimum=0.0, maximum=1.0)
    bench_fraction = _parameter(
        bench_fraction, "bench_fraction", minimum=0.0, maximum=1.0)
    try:
        minutes = ratings[minutes_col].to_numpy(dtype=float)
    except (TypeError, ValueError):
        raise ValueError(
            f"{minutes_col} must be numeric minutes for every player"
        ) from None
    if not np.isfinite(minutes).all():
        raise ValueError(
            f"NaN or infinite {minutes_col}: cannot project exposure "
            "from missing past minutes")
    if (minutes < 0).any():
        raise ValueError(
            f"negative {minutes_col}: past minutes cannot be negative")

    raw_share = np.clip(minutes / reference_minutes, 0.0, 1.0)
    starter = np.clip(
        (minutes + prior_strength_minutes * prior_mean)
        / (reference_minutes + prior_strength_minutes),
        0.0, 1.0)
    bench = bench_fraction * starter

    index = pd.Index(ratings["player_id"].to_numpy(), name="player_id")
    return {
        "starter_exposure": pd.Series(starter, index=index,
                                      name="starter_exposure"),
        "bench_exposure": pd.Series(bench, index=index,
                                    name="bench_exposure"),
        "raw_share": pd.Series(raw_share, index=index, name="raw_share"),
        "parameters": {
            "minutes_col": minutes_col,
            "reference_minutes": reference_minutes,
            "prior_strength_minutes": prior_strength_minutes,
            "prior_mean": prior_mean,
            "bench_fraction": bench_fraction,
        },
        "description": (
            "projected share of a match from past minutes: past "
            "minutes plus prior pseudo-minutes at the prior mean, "
            "over reference plus prior-strength minutes, clipped to "
            "[0, 1]; bench exposure is the bench fraction of starter "
            "exposure, so bench never exceeds starter"
        ),
    }


def separately_evaluated_comparison(ratings, budget, *,
                                    selection_exposure,
                                    evaluation_exposure,
                                    formation="4-3-3", squad_size=SQUAD_SIZE,
                                    quota=None, bench_minimum=None,
                                    value_col="vaep_per90"):
    """Joint versus two-stage, selected on one exposure, scored on another.

    ``selection_exposure`` and ``evaluation_exposure`` are dicts as
    returned by ``estimate_exposure`` (or any mapping with
    ``starter_exposure`` and ``bench_exposure`` entries the selectors
    accept). Both selections are made under the selection exposure;
    both are then re-scored under the evaluation exposure with
    ``evaluate_deployment``. The returned dict carries both results,
    the selection-objective and evaluated-objective differences
    (joint minus two-stage), the roster overlap, and the feasibility
    violations of each selection (empty when feasible).

    An improvement claim from this harness is a claim under the
    evaluation yardstick only: projected deployment value per match
    under the evaluation exposure. It is not a claim about realized
    minutes or match outcomes, which need future data this harness
    does not have.
    """
    for label, exposure in (("selection_exposure", selection_exposure),
                            ("evaluation_exposure", evaluation_exposure)):
        for key in ("starter_exposure", "bench_exposure"):
            if key not in exposure:
                raise ValueError(f"{label} needs a {key} entry")
    comparison = compare_joint_vs_two_stage(
        ratings, budget, formation=formation, squad_size=squad_size,
        quota=quota, bench_minimum=bench_minimum,
        starter_exposure=selection_exposure["starter_exposure"],
        bench_exposure=selection_exposure["bench_exposure"],
        value_col=value_col)
    evaluated = {}
    violations = {}
    for method in ("joint", "two_stage"):
        result = comparison[method]
        evaluated[method] = evaluate_deployment(
            ratings, result["squad"]["player_id"].tolist(),
            result["xi"]["player_id"].tolist(),
            starter_exposure=evaluation_exposure["starter_exposure"],
            bench_exposure=evaluation_exposure["bench_exposure"],
            value_col=value_col)
        violations[method] = validate_joint_selection(
            result, ratings, budget, formation=formation,
            squad_size=squad_size, quota=quota,
            bench_minimum=bench_minimum)
    return {
        "joint": comparison["joint"],
        "two_stage": comparison["two_stage"],
        "selection_objective_difference": comparison[
            "objective_difference"],
        "evaluated": evaluated,
        "evaluated_objective_difference": float(
            evaluated["joint"]["objective"]
            - evaluated["two_stage"]["objective"]),
        "roster_overlap": comparison["roster_overlap"],
        "joint_only": comparison["joint_only"],
        "two_stage_only": comparison["two_stage_only"],
        "violations": violations,
    }
