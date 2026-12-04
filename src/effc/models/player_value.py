"""Player-value contract for Stage 3 U08 (part 1).

The shipped rating shrinks each player's observed VAEP/90 toward their
position-group mean with a fixed strength (``minutes / (minutes + 900)``)
that was never validated on genuinely earlier data, and future
contribution is approximated by first-half minutes times per-90, which
assumes stable exposure and availability.

Part 1 freezes that original shrinkage as the baseline every later
comparison must beat, records the candidate player-value baselines as
proposed specifications only, and states the leakage gate. No baseline
is promoted here: part 2 implements the models and runs the
experiments, selecting hyperparameters on training data only.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

# Frozen shipped values: build_ratings defaults. Part 2 must keep the
# fixed-shrink baseline at exactly these settings.
ORIGINAL_SHRINK_K = 900.0
ORIGINAL_MIN_MINUTES = 270.0
CONTRACT_VERSION = 1

#: Columns that prove a candidate ranking or tuning input looked at the
#: future. Second-half minutes, future availability and future role
#: assignments never enter ranking or parameter tuning.
FORBIDDEN_FUTURE_COLUMNS = (
    "second_half_minutes",
    "future_minutes",
    "future_availability",
    "future_role",
    "future_pos_group",
    "later_minutes",
    "realized_total",
    "realized_per90",
    "heldout_minutes",
    "validation_minutes",
    "test_minutes",
)

BASELINE_SPECS = [
    {
        "key": "raw",
        "name": "raw VAEP/90",
        "status": "proposed",
        "evaluated": False,
        "selected": False,
        "description": (
            "Unshrunk observed per-90 (total VAEP divided by minutes, "
            "times 90). No group information, no uncertainty."
        ),
        "required_inputs": ["vaep_total", "minutes"],
    },
    {
        "key": "group_mean",
        "name": "constant group mean",
        "status": "proposed",
        "evaluated": False,
        "selected": False,
        "description": (
            "Every player in a position group is rated at that group's "
            "mean per-90. The no-signal floor: any rating that cannot "
            "beat this on held-forward error adds nothing."
        ),
        "required_inputs": ["pos_group", "group_mean_per90"],
    },
    {
        "key": "fixed_shrink",
        "name": "fixed shrink (original)",
        "status": "proposed",
        "evaluated": False,
        "selected": False,
        "description": (
            "The shipped rule: minutes / (minutes + 900) weight on the "
            "observed per-90, the rest on the position-group mean. "
            "Frozen at shrink_k 900 and min_minutes 270; this is the "
            "baseline to beat, never a tuned challenger."
        ),
        "required_inputs": ["vaep_per90_raw", "group_mean_per90",
                            "minutes"],
        "shrink_k": ORIGINAL_SHRINK_K,
        "min_minutes": ORIGINAL_MIN_MINUTES,
    },
    {
        "key": "empirical_bayes",
        "name": "empirical-Bayes tuned shrink",
        "status": "proposed",
        "evaluated": False,
        "selected": False,
        "description": (
            "Hierarchical shrinkage with position and role effects (and "
            "season or league effects only where the data supports "
            "them). Shrinkage strength is estimated from training data "
            "only, never from the held-forward period."
        ),
        "required_inputs": ["vaep_per90_raw", "pos_group", "role",
                            "minutes"],
    },
    {
        "key": "uncertainty_aware",
        "name": "uncertainty-aware forecast",
        "status": "proposed",
        "evaluated": False,
        "selected": False,
        "description": (
            "A forecast that carries its own uncertainty: intrinsic "
            "per-90 value estimated separately from predicted future "
            "total exposure, with availability and participation "
            "estimated solely from past matches. Ranking uses expected "
            "total value, not a point per-90 alone."
        ),
        "required_inputs": ["vaep_per90_raw", "pos_group", "minutes",
                            "past_participation"],
    },
]


def fixed_shrink_rating(vaep_per90_raw, group_mean, minutes,
                        shrink_k: float = ORIGINAL_SHRINK_K):
    """The shipped shrinkage formula, as a pure function.

    Independent of ``ratings.build_ratings`` so the frozen baseline can
    be cross-checked without running the full rating pipeline. Weight
    is minutes / (minutes + shrink_k) on the observed per-90.
    """
    raw = np.asarray(vaep_per90_raw, dtype=float)
    mean = np.asarray(group_mean, dtype=float)
    mins = np.asarray(minutes, dtype=float)
    w = mins / (mins + float(shrink_k))
    return w * raw + (1.0 - w) * mean


def contract_digest() -> str:
    """Hash binding the frozen contract: version, baseline specs and
    the original shrinkage settings. Any change to the spec changes
    the digest, so a later run cannot silently redefine the baseline.
    """
    blob = json.dumps(
        {
            "contract_version": CONTRACT_VERSION,
            "original_shrink_k": ORIGINAL_SHRINK_K,
            "original_min_minutes": ORIGINAL_MIN_MINUTES,
            "baseline_specs": BASELINE_SPECS,
        },
        sort_keys=True,
    ).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def validate_candidate_columns(columns) -> bool:
    """Leakage gate for ranking and tuning inputs.

    Raises ValueError when any column name shows the candidate looked
    at the future: second-half minutes, future availability, future
    role assignments, realized totals, or held-out minutes. Returns
    True when the columns are clean. Scoring against realized values
    happens in the oracle only, never through this gate.
    """
    cols = [str(c).lower() for c in columns]
    bad = [c for c in cols if c in FORBIDDEN_FUTURE_COLUMNS]
    if bad:
        raise ValueError(
            "candidate inputs use future information: "
            f"{sorted(set(bad))}; second-half minutes, future "
            "availability and future role assignments never enter "
            "ranking or parameter tuning"
        )
    return True


def validate_no_u08_selection() -> bool:
    """Leakage gate: no U08 baseline is evaluated or selected yet.

    Returns True only while every baseline spec is still proposed,
    unevaluated and unselected. Part 2 flips statuses only after
    selection on the training split.
    """
    for spec in BASELINE_SPECS:
        if spec["evaluated"] or spec["selected"]:
            raise ValueError(
                f"baseline {spec['key']} ({spec['name']}) was evaluated "
                "or selected; the part 1 leakage gate forbids it"
            )
    return True


def leakage_gate_statement() -> str:
    return (
        "No U08 baseline is evaluated or selected on held-forward data "
        "in part 1. Second-half minutes, future availability and future "
        "role assignments never enter ranking or parameter tuning; "
        "hyperparameters are selected on training data only."
    )


def baseline_spec(key: str) -> dict:
    """The proposed specification for one baseline key."""
    for spec in BASELINE_SPECS:
        if spec["key"] == key:
            return dict(spec)
    raise KeyError(f"unknown player-value baseline key: {key!r}")


def group_means(ratings: pd.DataFrame) -> pd.Series:
    """Position-group mean of observed per-90, as the shipped code
    computes it: the plain sample mean of vaep_per90_raw within each
    pos_group. Part 2 validates whether these means are calibrated;
    part 1 records them as they are.
    """
    return ratings.groupby("pos_group")["vaep_per90_raw"].mean()
