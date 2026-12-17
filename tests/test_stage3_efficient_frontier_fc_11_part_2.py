"""Stage 3 U11 part 2: exposure from past minutes, separate evaluation.

Part 1 shipped joint roster and starting-XI selection with exposure
as a caller input and no estimate of it. Part 2 estimates projected
exposure from past minutes with shrinkage, then compares joint
against the retained two-stage baseline on the committed demo pool
with selection and evaluation exposures kept apart: selections are
made under shrunk exposure and scored under raw unshrunk share, and
the reverse, so any improvement has to survive a yardstick that is
not the exact vector the joint selection optimized.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from effc.portfolio.exposure import (
    estimate_exposure,
    separately_evaluated_comparison,
)
from effc.portfolio.joint_selection import (
    DEFAULT_BENCH_EXPOSURE,
    DEFAULT_STARTER_EXPOSURE,
    select_joint_squad,
    two_stage_baseline,
    validate_joint_selection,
)

DEMO_BUDGET = 500_000.0


def _demo():
    return pd.read_csv(
        Path(__file__).resolve().parents[1] / "demo" / "players.csv")


def _pool(minutes):
    return pd.DataFrame({
        "player_id": list(range(1, len(minutes) + 1)),
        "minutes": minutes,
    })


def test_stage3_efficient_frontier_fc_11_part_2_known_answers():
    """Hand-computed shrinkage: reference 900, strength 450, prior 0.5.

    Starter is (minutes + 450 * 0.5) / (900 + 450), clipped to [0, 1]:
    0 minutes: 225/1350 = 1/6. 450 minutes: 675/1350 = 0.5.
    900 minutes: 1125/1350 = 5/6. 1800 minutes: 2025/1350 clips to 1.
    Bench is a quarter of starter throughout.
    """
    out = estimate_exposure(_pool([0.0, 450.0, 900.0, 1800.0]))
    assert out["raw_share"].tolist() == pytest.approx(
        [0.0, 0.5, 1.0, 1.0])
    assert out["starter_exposure"].tolist() == pytest.approx(
        [1.0 / 6.0, 0.5, 5.0 / 6.0, 1.0])
    assert out["bench_exposure"].tolist() == pytest.approx(
        [1.0 / 24.0, 0.125, 5.0 / 24.0, 0.25])
    assert out["starter_exposure"].index.tolist() == [1, 2, 3, 4]


def test_stage3_efficient_frontier_fc_11_part_2_no_shrinkage_is_raw():
    out = estimate_exposure(_pool([0.0, 225.0, 900.0, 2700.0]),
                            prior_strength_minutes=0.0)
    assert out["starter_exposure"].tolist() == pytest.approx(
        [0.0, 0.25, 1.0, 1.0])


def test_stage3_efficient_frontier_fc_11_part_2_bounds_and_monotonicity():
    minutes = np.linspace(0.0, 5000.0, 101)
    out = estimate_exposure(_pool(minutes))
    starter = out["starter_exposure"].to_numpy()
    bench = out["bench_exposure"].to_numpy()
    assert (starter >= 0).all() and (starter <= 1).all()
    assert (bench >= 0).all() and (bench <= starter).all()
    # More past minutes never projects less exposure.
    assert (np.diff(starter) >= -1e-12).all()
    # Stronger shrinkage pulls a high-minute player closer to the prior.
    strong = estimate_exposure(_pool([900.0]),
                               prior_strength_minutes=4500.0)
    weak = estimate_exposure(_pool([900.0]),
                             prior_strength_minutes=45.0)
    assert strong["starter_exposure"].iloc[0] < \
        weak["starter_exposure"].iloc[0]


def test_stage3_efficient_frontier_fc_11_part_2_fail_closed():
    with pytest.raises(ValueError, match="minutes column"):
        estimate_exposure(pd.DataFrame({"player_id": [1]}))
    with pytest.raises(ValueError, match="empty"):
        estimate_exposure(_pool([]))
    with pytest.raises(ValueError, match="duplicate"):
        estimate_exposure(pd.DataFrame(
            {"player_id": [1, 1], "minutes": [90.0, 90.0]}))
    with pytest.raises(ValueError, match="missing player_id"):
        estimate_exposure(pd.DataFrame(
            {"player_id": [1, None], "minutes": [90.0, 90.0]}))
    with pytest.raises(ValueError, match="negative"):
        estimate_exposure(_pool([-1.0]))
    with pytest.raises(ValueError, match="NaN or infinite"):
        estimate_exposure(_pool([float("nan")]))
    with pytest.raises(ValueError, match="reference_minutes"):
        estimate_exposure(_pool([90.0]), reference_minutes=0.0)
    with pytest.raises(ValueError, match="prior_strength_minutes"):
        estimate_exposure(_pool([90.0]), prior_strength_minutes=-1.0)
    with pytest.raises(ValueError, match="prior_mean"):
        estimate_exposure(_pool([90.0]), prior_mean=1.5)
    with pytest.raises(ValueError, match="bench_fraction"):
        estimate_exposure(_pool([90.0]), bench_fraction=1.5)
    with pytest.raises(ValueError, match="bench_fraction"):
        estimate_exposure(_pool([90.0]), bench_fraction=float("inf"))


def test_stage3_efficient_frontier_fc_11_part_2_defaults_unchanged():
    """Estimation is opt-in: part 1 selector defaults stay as shipped."""
    assert DEFAULT_STARTER_EXPOSURE == 1.0
    assert DEFAULT_BENCH_EXPOSURE == 0.25
    demo = _demo()
    baseline = two_stage_baseline(demo, DEMO_BUDGET)
    # The part 1 baseline capture, unchanged by part 2.
    assert baseline["objective"] == pytest.approx(6.304940, abs=1e-6)
    assert validate_joint_selection(baseline, demo, DEMO_BUDGET) == []
    joint = select_joint_squad(demo, DEMO_BUDGET)
    assert validate_joint_selection(joint, demo, DEMO_BUDGET) == []


def test_stage3_efficient_frontier_fc_11_part_2_demo_separate_evaluation():
    """Demo pool: select shrunk, score raw; then select raw, score shrunk.

    Settings: 4-3-3, 23-man squad, 500,000 EUR/week budget (the part 1
    demo settings). Exposure: reference 900 past minutes, prior
    strength 450 minutes, prior mean 0.5, bench fraction 0.25; the raw
    variant drops shrinkage only. Both rosters and XIs are feasible,
    and the joint selection scores ahead of the separately evaluated
    two-stage baseline in both directions on this pool and yardstick.
    """
    demo = _demo()
    shrunk = estimate_exposure(demo)
    raw = estimate_exposure(demo, prior_strength_minutes=0.0)
    assert (shrunk["bench_exposure"]
            <= shrunk["starter_exposure"]).all()
    assert (raw["bench_exposure"] <= raw["starter_exposure"]).all()

    forward = separately_evaluated_comparison(
        demo, DEMO_BUDGET, selection_exposure=shrunk,
        evaluation_exposure=raw)
    assert forward["violations"] == {"joint": [], "two_stage": []}
    assert forward["joint"]["objective"] == pytest.approx(
        4.672573, abs=1e-6)
    assert forward["two_stage"]["objective"] == pytest.approx(
        3.727416, abs=1e-6)
    assert forward["evaluated"]["joint"]["objective"] == pytest.approx(
        4.549921, abs=1e-6)
    assert forward["evaluated"]["two_stage"]["objective"] == \
        pytest.approx(3.426078, abs=1e-6)
    assert forward["evaluated_objective_difference"] == pytest.approx(
        1.123842, abs=1e-6)
    assert forward["roster_overlap"] == 13

    reverse = separately_evaluated_comparison(
        demo, DEMO_BUDGET, selection_exposure=raw,
        evaluation_exposure=shrunk)
    assert reverse["violations"] == {"joint": [], "two_stage": []}
    assert reverse["joint"]["objective"] == pytest.approx(
        4.568913, abs=1e-6)
    assert reverse["two_stage"]["objective"] == pytest.approx(
        3.426078, abs=1e-6)
    assert reverse["evaluated"]["joint"]["objective"] == pytest.approx(
        4.636893, abs=1e-6)
    assert reverse["evaluated"]["two_stage"]["objective"] == \
        pytest.approx(3.727416, abs=1e-6)
    assert reverse["evaluated_objective_difference"] == pytest.approx(
        0.909477, abs=1e-6)
    assert reverse["roster_overlap"] == 11


def test_stage3_efficient_frontier_fc_11_part_2_sensitivity_grid():
    """The separate-evaluation gap holds across a predeclared grid.

    Selection shrinkage strength and bench fraction vary; evaluation
    stays at raw unshrunk share with bench fraction 0.25, so no grid
    cell is scored on the exact vector it optimized. Reference scale
    varies separately in the last two cells.
    """
    demo = _demo()
    raw = estimate_exposure(demo, prior_strength_minutes=0.0)
    cells = [
        {"prior_strength_minutes": strength, "bench_fraction": fraction}
        for strength in (225.0, 900.0, 1800.0)
        for fraction in (0.1, 0.5)
    ] + [
        {"reference_minutes": 450.0},
        {"reference_minutes": 2700.0},
    ]
    differences = []
    for kwargs in cells:
        selection = estimate_exposure(demo, **kwargs)
        result = separately_evaluated_comparison(
            demo, DEMO_BUDGET, selection_exposure=selection,
            evaluation_exposure=raw)
        assert result["violations"] == {"joint": [], "two_stage": []}
        differences.append(result["evaluated_objective_difference"])
    assert min(differences) > 0.75
    assert differences[-1] == pytest.approx(0.759488, abs=1e-6)
