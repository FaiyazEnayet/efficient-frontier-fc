"""Budget sensitivity planner tests on a hand-checkable fixture.

Same six-player pool as the squad explanation tests (value, wage):
1 MID X (10, 50), 2 MID X (9, 50), 3 FWD Y (8, 50), 4 FWD Y (7.5, 40),
5 MID Z (6, 10), 6 FWD Z (5, 10). Squad of 3, at least one MID and
one FWD, at most two per club.

By hand across the grid: budget 50 is infeasible (the cheapest legal
squad is {4, 5, 6} at a wage bill of 60). Budget 60 picks {4, 5, 6}
for 18.5 with the budget and the club Z cap binding. Budget 80 picks
{1, 5, 6} for 21 at a wage bill of 70, so the budget stops binding
while club Z still caps. Budget 100 picks {1, 4, 5} for 23.5, wage
bill exactly 100. Budget 120 ties {1, 2, 6} and {1, 3, 5} for 24 at
110. Budget 140 picks {1, 2, 4} for 26.5, wage bill exactly 140.
Budget 150 picks {1, 2, 3} for 27, and budget 200 keeps that squad
with 50 of slack, so 150 is the plateau. Segment gains are 2.5, 2.5,
0.5, 2.5, 0.5, 0.0; the best marginal return per budget unit is the
first segment (60 to 80 at 0.125), with later ties losing to it.
"""

import pandas as pd
import pytest

from effc.portfolio.budget_sensitivity import (
    budget_sensitivity,
    budget_sensitivity_table,
    make_budget_grid,
)
from effc.portfolio.explain import explain_squad

GRID = [200.0, 50.0, 100.0, 150.0, 60.0, 140.0, 120.0, 80.0]


def _pool():
    return pd.DataFrame(
        {
            "player_id": [1, 2, 3, 4, 5, 6],
            "player": ["A", "B", "C", "D", "E", "F"],
            "team": ["X", "X", "Y", "Y", "Z", "Z"],
            "pos_group": ["MID", "MID", "FWD", "FWD", "MID", "FWD"],
            "vaep_per90": [10.0, 9.0, 8.0, 7.5, 6.0, 5.0],
            "wage_eur": [50.0, 50.0, 50.0, 40.0, 10.0, 10.0],
        }
    )


def _plan(**overrides):
    kwargs = dict(
        budgets=GRID,
        squad_size=3,
        quota={"MID": 1, "FWD": 1},
        max_per_club=2,
    )
    kwargs.update(overrides)
    return budget_sensitivity(_pool(), **kwargs)


def _by_budget(report):
    return {row["budget"]: row for row in report["rows"]}


def test_grid_is_sorted_and_objectives_match_hand_solves():
    report = _plan()
    assert report["budgets"] == sorted(GRID)
    rows = _by_budget(report)
    assert rows[50.0]["feasible"] is False
    assert rows[50.0]["reason"] == "milp_infeasible"
    assert rows[50.0]["expected_points"] is None
    expected = {
        60.0: ({(4, 5, 6)}, 18.5, 60.0),
        80.0: ({(1, 5, 6)}, 21.0, 70.0),
        100.0: ({(1, 4, 5)}, 23.5, 100.0),
        # Budget 120 has two exact optima scoring 24.0 at wage bill 110.0.
        120.0: ({(1, 2, 6), (1, 3, 5)}, 24.0, 110.0),
        140.0: ({(1, 2, 4)}, 26.5, 140.0),
        150.0: ({(1, 2, 3)}, 27.0, 150.0),
        200.0: ({(1, 2, 3)}, 27.0, 150.0),
    }
    for budget, (allowed_ids, points, bill) in expected.items():
        row = rows[budget]
        assert row["feasible"] is True
        assert tuple(row["selected_player_ids"]) in allowed_ids
        assert row["expected_points"] == pytest.approx(points)
        assert row["objective_value"] == pytest.approx(points)
        assert row["wage_bill"] == pytest.approx(bill)
        assert row["budget_slack"] == pytest.approx(budget - bill)


def test_binding_constraints_move_with_the_budget():
    rows = _by_budget(_plan())
    assert "budget" in rows[60.0]["binding_constraints"]
    assert "club:Z" in rows[60.0]["binding_constraints"]
    # Slack appears at 80 and 120, so the budget stops binding there
    # while a club cap takes over.
    assert "budget" not in rows[80.0]["binding_constraints"]
    assert "club:Z" in rows[80.0]["binding_constraints"]
    assert "budget" in rows[100.0]["binding_constraints"]
    assert "budget" not in rows[120.0]["binding_constraints"]
    assert "quota:FWD" in rows[120.0]["binding_constraints"]
    if rows[120.0]["selected_player_ids"] == [1, 2, 6]:
        assert "club:X" in rows[120.0]["binding_constraints"]
    else:
        assert "club:X" not in rows[120.0]["binding_constraints"]
    assert "budget" in rows[150.0]["binding_constraints"]
    assert "budget" not in rows[200.0]["binding_constraints"]
    assert "quota:FWD" in rows[200.0]["binding_constraints"]


def test_segments_report_gains_turnover_and_binding_changes():
    report = _plan()
    gains = [s["objective_gain"] for s in report["segments"]]
    assert gains == pytest.approx([2.5, 2.5, 0.5, 2.5, 0.5, 0.0])
    last_upgrade = report["segments"][-2]
    assert (last_upgrade["from_budget"], last_upgrade["to_budget"]) == (
        140.0,
        150.0,
    )
    assert last_upgrade["entered_player_ids"] == [3]
    assert last_upgrade["exited_player_ids"] == [4]
    plateau_step = report["segments"][-1]
    assert plateau_step["objective_gain_per_budget_unit"] == 0.0
    assert "budget" in plateau_step["binding_removed"]
    assert plateau_step["entered_player_ids"] == []


def test_highlights_find_feasibility_plateau_and_best_segment():
    highlights = _plan()["highlights"]
    assert highlights["first_feasible_budget"] == 60.0
    assert highlights["plateau_budget"] == 150.0
    best = highlights["best_marginal_segment"]
    assert (best["from_budget"], best["to_budget"]) == (60.0, 80.0)
    assert best["objective_gain_per_budget_unit"] == pytest.approx(0.125)
    counts = highlights["binding_constraint_counts"]
    assert counts["budget"] == 4
    assert counts["squad_size"] == 7


def test_reference_deltas_and_default_reference():
    report = _plan()
    assert report["reference_budget"] == 60.0
    rows = _by_budget(report)
    assert rows[150.0]["budget_delta_vs_reference"] == 90.0
    assert rows[150.0]["objective_delta_vs_reference"] == pytest.approx(
        8.5
    )
    assert rows[50.0]["objective_delta_vs_reference"] is None

    anchored = _plan(reference_budget=100.0)
    assert anchored["reference_budget"] == 100.0
    anchored_rows = _by_budget(anchored)
    assert anchored_rows[150.0][
        "expected_points_delta_vs_reference"
    ] == pytest.approx(3.5)
    with pytest.raises(ValueError, match="one of the grid"):
        _plan(reference_budget=90.0)
    with pytest.raises(ValueError, match="must be feasible"):
        _plan(reference_budget=50.0)


def test_planner_matches_explanation_and_never_mutates_input():
    pool = _pool()
    before = pool.copy(deep=True)
    report = budget_sensitivity(
        pool,
        budgets=[150.0, 150.0, 100.0],
        squad_size=3,
        quota={"MID": 1, "FWD": 1},
        max_per_club=2,
    )
    assert report["budgets"] == [100.0, 150.0]
    explained = explain_squad(
        pool,
        budget=150.0,
        squad_size=3,
        quota={"MID": 1, "FWD": 1},
        max_per_club=2,
    )
    row = _by_budget(report)[150.0]
    assert row["selected_player_ids"] == explained["selected_player_ids"]
    assert row["binding_constraints"] == explained["binding_constraints"]
    assert "player_marginals" not in row
    pd.testing.assert_frame_equal(pool, before)

    with_marginals = _plan(budgets=[150.0], include_marginals=True)
    marginal_row = with_marginals["rows"][0]
    assert marginal_row["best_rejected_swap"]["in_player_id"] == 4
    assert len(marginal_row["player_marginals"]) == 3


def test_adjusted_objective_and_expected_points_are_both_reported():
    # kappa 1 with uncertainty only on player 1 (2.0) cuts the
    # objective at budget 150 to 25 while expected points stay 27.
    uncertainty = pd.Series(
        {1: 2.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0, 6: 0.0}
    )
    report = _plan(
        budgets=[150.0, 200.0], kappa=1.0, uncertainty=uncertainty
    )
    rows = _by_budget(report)
    assert rows[150.0]["objective_value"] == pytest.approx(25.0)
    assert rows[150.0]["expected_points"] == pytest.approx(27.0)
    assert report["segments"][0]["objective_gain"] == pytest.approx(0.0)


def test_all_infeasible_grid_is_a_report_not_an_error():
    report = _plan(budgets=[10.0, 20.0])
    assert report["reference_budget"] is None
    assert report["segments"] == []
    assert report["highlights"]["first_feasible_budget"] is None
    assert report["highlights"]["plateau_budget"] is None
    assert "No budget on the grid" in report["summary"]


def test_make_budget_grid_shifts_around_the_base():
    assert make_budget_grid(100.0) == pytest.approx(
        [80.0, 90.0, 100.0, 110.0, 120.0]
    )
    assert make_budget_grid(100.0, fractions=[0.5, -0.5, 0.5]) == [50.0, 150.0]
    with pytest.raises(ValueError, match="above -1"):
        make_budget_grid(100.0, fractions=[-1.0])
    with pytest.raises(ValueError, match="nonnegative"):
        make_budget_grid(-5.0)


def test_table_flattens_the_report_for_csv():
    table = budget_sensitivity_table(_plan())
    assert table["budget"].tolist() == sorted(GRID)
    feasible = table[table["budget"] == 150.0].iloc[0]
    assert feasible["expected_points"] == pytest.approx(27.0)
    assert "budget" in feasible["binding_constraints"].split(";")
    assert feasible["selected_player_ids"] == "1;2;3"
    infeasible = table[table["budget"] == 50.0].iloc[0]
    assert bool(infeasible["feasible"]) is False
    assert infeasible["reason"] == "milp_infeasible"


def test_invalid_grids_raise_before_planning():
    for budgets in ([], [-1.0], [float("nan")], [float("inf")], [True], "150"):
        with pytest.raises(ValueError):
            _plan(budgets=budgets)
    with pytest.raises(ValueError, match="formation or quota"):
        budget_sensitivity(
            _pool(),
            budgets=[150.0],
            quota={"MID": 1},
            formation={"MID": 2, "FWD": 1},
        )
