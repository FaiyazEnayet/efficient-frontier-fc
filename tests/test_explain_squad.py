"""Explain-the-chosen-squad tests on a hand-checkable fixture.

Pool (value, wage): 1 MID X (10, 50), 2 MID X (9, 50), 3 FWD Y (8, 50),
4 FWD Y (7.5, 40), 5 MID Z (6, 10), 6 FWD Z (5, 10). Budget 150,
squad of 3, at least one MID and one FWD, at most two per club.

By hand the optimum is {1, 2, 3}: value 27, wage bill exactly 150, so
the budget binds, club X sits at its cap of two, and the single FWD
meets the FWD minimum exactly while MID (two against a minimum of
one) does not bind. Resolve-based marginals: without 1 the best squad
is {2, 3, 4} at 24.5 (loss 2.5), without 2 it is {1, 3, 4} at 25.5
(loss 1.5), without 3 it is {1, 2, 4} at 26.5 (loss 0.5). The best
rejected one-for-one swap is 4 for 3, margin 0.5.
"""

import pandas as pd
import pytest

from effc.portfolio.explain import explain_squad
from effc.portfolio.portfolio import select_squad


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


def _explain(**overrides):
    kwargs = dict(
        budget=150.0,
        squad_size=3,
        quota={"MID": 1, "FWD": 1},
        max_per_club=2,
    )
    kwargs.update(overrides)
    return explain_squad(_pool(), **kwargs)


def test_binding_constraints_are_the_hand_checked_ones():
    report = _explain()
    assert report["selected_player_ids"] == [1, 2, 3]
    assert report["objective_value"] == pytest.approx(27.0)
    assert report["wage_bill"] == pytest.approx(150.0)
    assert report["budget_slack"] == pytest.approx(0.0)
    assert set(report["binding_constraints"]) == {
        "budget",
        "squad_size",
        "quota:FWD",
        "club:X",
    }
    by_name = {c["name"]: c for c in report["constraints"]}
    assert by_name["quota:MID"]["binding"] is False
    assert by_name["quota:MID"]["slack"] == pytest.approx(1.0)
    assert by_name["club:Y"]["binding"] is False
    assert by_name["club:Z"]["actual"] == 0


def test_resolve_based_marginals_match_hand_resolves():
    report = _explain()
    assert report["method"]["marginal_values"] == "resolve_based"
    marginals = {
        m["player_id"]: m["resolve_based_marginal_value"]
        for m in report["player_marginals"]
    }
    assert marginals == {
        1: pytest.approx(2.5),
        2: pytest.approx(1.5),
        3: pytest.approx(0.5),
    }
    assert all(
        "resolve-based" in m["marginal_note"]
        for m in report["player_marginals"]
    )


def test_best_rejected_swap_and_margin():
    swap = _explain()["best_rejected_swap"]
    assert swap["out_player_id"] == 3
    assert swap["in_player_id"] == 4
    assert swap["objective_delta"] == pytest.approx(-0.5)
    assert swap["margin"] == pytest.approx(0.5)
    assert swap["wage_bill_after"] == pytest.approx(140.0)


def test_explanation_never_changes_the_selected_squad():
    pool = _pool()
    before = pool.copy(deep=True)
    plain = select_squad(
        pool, budget=150.0, squad_size=3, quota={"MID": 1, "FWD": 1}
    )
    report = explain_squad(
        pool, budget=150.0, squad_size=3, quota={"MID": 1, "FWD": 1}
    )
    again = explain_squad(
        pool, budget=150.0, squad_size=3, quota={"MID": 1, "FWD": 1}
    )
    assert report["selected_player_ids"] == sorted(
        plain["player_id"].tolist()
    )
    assert again["selected_player_ids"] == report["selected_player_ids"]
    pd.testing.assert_frame_equal(pool, before)


def test_formation_counts_bind_exactly():
    report = explain_squad(
        _pool(),
        budget=150.0,
        formation={"MID": 2, "FWD": 1},
        max_per_club=2,
    )
    assert report["selected_player_ids"] == [1, 2, 3]
    assert report["squad_size"] == 3
    assert {"formation:MID", "formation:FWD"} <= set(
        report["binding_constraints"]
    )
    # A swap that breaks the formation is not a rejected swap: the
    # best formation-legal swap is still 4 for 3.
    assert report["best_rejected_swap"]["in_player_id"] == 4


def test_club_cap_of_one_reselects_and_binds():
    # One per club forces three different clubs: {1, 3, 5} at 24.
    report = _explain(max_per_club=1)
    assert report["selected_player_ids"] == [1, 3, 5]
    assert report["objective_value"] == pytest.approx(24.0)
    assert {"club:X", "club:Y", "club:Z"} <= set(
        report["binding_constraints"]
    )
    assert "budget" not in report["binding_constraints"]


def test_no_feasible_squad_without_a_player_reports_none_marginal():
    pool = _pool().iloc[:3].copy()
    report = explain_squad(
        pool, budget=150.0, squad_size=3, quota={"MID": 1, "FWD": 1}
    )
    assert report["selected_player_ids"] == [1, 2, 3]
    assert all(
        m["resolve_based_marginal_value"] is None
        for m in report["player_marginals"]
    )
    assert report["best_rejected_swap"] is None


def test_adjusted_objective_flows_into_marginals():
    # kappa 1 with uncertainty only on player 1 (2.0) cuts the
    # objective to 25 and player 1's marginal to 0.5: without 1 the
    # best squad {2, 3, 4} still scores 24.5.
    uncertainty = pd.Series(
        {1: 2.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0, 6: 0.0}
    )
    report = _explain(kappa=1.0, uncertainty=uncertainty)
    assert report["selected_player_ids"] == [1, 2, 3]
    assert report["objective_value"] == pytest.approx(25.0)
    assert report["raw_value_total"] == pytest.approx(27.0)
    marginals = {
        m["player_id"]: m["resolve_based_marginal_value"]
        for m in report["player_marginals"]
    }
    assert marginals[1] == pytest.approx(0.5)


def test_invalid_explanation_inputs_raise():
    with pytest.raises(ValueError, match="formation or quota"):
        explain_squad(
            _pool(), budget=150.0, quota={"MID": 1},
            formation={"MID": 2, "FWD": 1},
        )
    with pytest.raises(ValueError, match="does not match formation"):
        explain_squad(
            _pool(), budget=150.0, squad_size=4,
            formation={"MID": 2, "FWD": 1},
        )
    with pytest.raises(ValueError, match="unknown formation"):
        explain_squad(_pool(), budget=150.0, formation="9-9-9")
    with pytest.raises(ValueError, match="max_per_club must be positive"):
        _explain(max_per_club=0)
    with pytest.raises(ValueError, match="needs a club column"):
        explain_squad(
            _pool(), budget=150.0, squad_size=3, quota={},
            max_per_club=2, club_col="club",
        )
