"""Offline unit and end-to-end smoke tests for the canonical event adapter."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from effc.data import (
    MATCH_COLUMNS,
    MINUTES_COLUMNS,
    CanonicalEvent,
    EventSourceAdapter,
    FixtureEventAdapter,
    StatsBombAdapter,
    get_event_adapter,
    register_event_adapter,
    statsbomb_event_to_canonical,
    validate_canonical_events,
)
from effc.data import statsbomb as sb
from effc.ratings.ratings import build_ratings
from effc.vaep.features import ACTION_TYPES, featurize_match
from effc.vaep.models import train_goal_models
from effc.vaep.values import add_vaep, player_match_vaep

REPO_ROOT = Path(__file__).resolve().parent.parent
SYNTHETIC_DIR = REPO_ROOT / "tests" / "fixtures" / "synthetic_match"
EXCERPT_PATH = (
    REPO_ROOT / "tests" / "fixtures" / "statsbomb" / "events_3895320_excerpt.json"
)


def _synthetic_pos_group(pos: str | None) -> str:
    if not pos:
        return "MID"
    p = pos.lower()
    if "goalkeeper" in p:
        return "GK"
    if "back" in p:
        return "DEF"
    if "forward" in p or "wing" in p:
        return "FWD"
    return "MID"


def test_adapters_satisfy_protocol():
    sb_adapter = StatsBombAdapter()
    fx_adapter = FixtureEventAdapter(SYNTHETIC_DIR)
    assert isinstance(sb_adapter, EventSourceAdapter)
    assert isinstance(fx_adapter, EventSourceAdapter)
    assert sb_adapter.name == "statsbomb"
    assert fx_adapter.name == "fixture"


def test_registry_builtin_and_custom():
    assert isinstance(get_event_adapter("statsbomb"), StatsBombAdapter)
    fx = get_event_adapter("fixture", fixture_dir=SYNTHETIC_DIR)
    assert isinstance(fx, FixtureEventAdapter)

    with pytest.raises(ValueError, match="unknown event source"):
        get_event_adapter("nonexistent_source")

    class _DummyAdapter:
        name = "dummy_test"

        def list_matches(self):
            return pd.DataFrame(columns=list(MATCH_COLUMNS))

        def load_events(self, match_id: int):
            return []

        def load_canonical_events(self, match_id: int):
            return []

        def minutes_played(self, match_id: int):
            return pd.DataFrame(columns=list(MINUTES_COLUMNS))

    register_event_adapter("dummy_test", _DummyAdapter)
    assert isinstance(get_event_adapter("dummy_test"), EventSourceAdapter)

    with pytest.raises(ValueError, match="non-empty"):
        register_event_adapter("   ", _DummyAdapter)


def test_statsbomb_adapter_delegates_unchanged(monkeypatch):
    calls: list[tuple[str, object]] = []
    fake_matches = pd.DataFrame(
        [
            {
                "match_id": 1,
                "competition_id": 9,
                "season_id": 281,
                "season_name": "2023/2024",
                "match_date": "2024-01-01",
                "home_team": "Home",
                "away_team": "Away",
            }
        ]
    )
    fake_events = [
        {
            "id": "e1",
            "index": 1,
            "period": 1,
            "minute": 0,
            "second": 5,
            "type": {"name": "Pass"},
            "team": {"name": "Home"},
            "player": {"id": 10, "name": "Player A"},
            "location": [60.0, 40.0],
            "pass": {"end_location": [72.0, 38.0]},
        }
    ]
    fake_minutes = pd.DataFrame(
        [
            {
                "match_id": 1,
                "player_id": 10,
                "player": "Player A",
                "team": "Home",
                "position": "CM",
                "minutes": 95.0,
            }
        ]
    )

    monkeypatch.setattr(sb, "list_matches", lambda pool=None: (calls.append(("list", pool)), fake_matches)[1])
    monkeypatch.setattr(sb, "load_events", lambda mid: (calls.append(("events", mid)), fake_events)[1])
    monkeypatch.setattr(sb, "minutes_played", lambda mid: (calls.append(("minutes", mid)), fake_minutes)[1])

    adapter = StatsBombAdapter(pool=[(9, 281)])
    pd.testing.assert_frame_equal(adapter.list_matches(), fake_matches)
    assert adapter.load_events(1) == fake_events
    canonical = adapter.load_canonical_events(1)
    assert len(canonical) == 1
    assert canonical[0].type_name == "Pass"
    assert canonical[0].end_location == (72.0, 38.0)
    pd.testing.assert_frame_equal(adapter.minutes_played(1), fake_minutes)
    assert calls == [("list", [(9, 281)]), ("events", 1), ("events", 1), ("minutes", 1)]


def test_statsbomb_roundtrip_preserves_featurize_match_exactly():
    raw_events = json.loads(EXCERPT_PATH.read_text(encoding="utf-8"))
    canonical = [statsbomb_event_to_canonical(ev) for ev in raw_events]
    rebuilt = [ev.to_statsbomb_dict() for ev in canonical]

    df_raw = featurize_match(raw_events, match_id=3895320)
    df_rebuilt = featurize_match(rebuilt, match_id=3895320)

    pd.testing.assert_frame_equal(df_raw, df_rebuilt)
    assert df_raw.attrs.get("own_goals") == df_rebuilt.attrs.get("own_goals")


def test_validate_canonical_events_rejects_bad_inputs():
    valid = CanonicalEvent(
        id="ok-1",
        index=1,
        period=1,
        minute=0,
        second=10,
        type_name="Pass",
        team_name="Northbridge FC",
        location=(60.0, 40.0),
        end_location=(75.0, 35.0),
    )
    validate_canonical_events([valid])

    with pytest.raises(ValueError, match="type_name"):
        validate_canonical_events(
            [CanonicalEvent("b1", 1, 1, 0, 0, "", "Northbridge FC")]
        )
    with pytest.raises(ValueError, match="team_name"):
        validate_canonical_events([CanonicalEvent("b2", 1, 1, 0, 0, "Pass", "")])
    with pytest.raises(ValueError, match="period"):
        validate_canonical_events(
            [CanonicalEvent("b3", 1, 0, 0, 0, "Pass", "Northbridge FC")]
        )
    with pytest.raises(ValueError, match="duplicate event index"):
        validate_canonical_events([valid, valid])
    with pytest.raises(ValueError, match="bounds"):
        validate_canonical_events(
            [
                CanonicalEvent(
                    "b4", 1, 1, 0, 0, "Pass", "Northbridge FC", location=(125.0, 40.0)
                )
            ]
        )
    with pytest.raises(ValueError, match="non-finite"):
        validate_canonical_events(
            [
                CanonicalEvent(
                    "b5",
                    1,
                    1,
                    0,
                    0,
                    "Pass",
                    "Northbridge FC",
                    end_location=(float("nan"), 40.0),
                )
            ]
        )


def test_synthetic_fixture_schema_and_coverage():
    adapter = FixtureEventAdapter(SYNTHETIC_DIR)
    matches = adapter.list_matches()
    assert tuple(matches.columns) == MATCH_COLUMNS
    assert len(matches) == 2

    seen_types: set[str] = set()
    for mid in matches["match_id"].tolist():
        canonical = adapter.load_canonical_events(int(mid))
        assert len(canonical) >= 30
        seen_types.update(ev.type_name for ev in canonical)

        minutes = adapter.minutes_played(int(mid))
        assert tuple(minutes.columns) == MINUTES_COLUMNS
        assert (minutes["minutes"] > 0).all()
        assert len(minutes) == 12

    assert set(ACTION_TYPES).issubset(seen_types)
    assert "Own Goal For" in seen_types
    assert "Own Goal Against" in seen_types


def test_synthetic_fixture_end_to_end_pipeline_offline_and_deterministic():
    wages = pd.read_csv(SYNTHETIC_DIR / "wages.csv").rename(
        columns={"long_name": "player"}
    )

    def _run_once() -> tuple[pd.DataFrame, pd.DataFrame]:
        adapter = FixtureEventAdapter(SYNTHETIC_DIR)
        matches = adapter.list_matches()

        frames = []
        minutes_frames = []
        for mid in matches["match_id"].tolist():
            mid = int(mid)
            canonical = adapter.load_canonical_events(mid)
            events = [ev.to_statsbomb_dict() for ev in canonical]
            df = featurize_match(events, match_id=mid)
            df["match_id"] = mid
            frames.append(df)
            minutes_frames.append(adapter.minutes_played(mid))

        minutes = pd.concat(minutes_frames, ignore_index=True)
        models = train_goal_models(frames, seed=42)
        valued_frames = [add_vaep(df, models) for df in frames]
        pmv = pd.concat(
            [player_match_vaep(vf) for vf in valued_frames],
            ignore_index=True,
        )

        roster = (
            minutes[["player", "team", "position"]]
            .drop_duplicates(subset=["player", "team"])
            .merge(wages, on="player", how="left")
        )
        roster["value_eur"] = roster["wage_eur"] * 52.0
        roster["pos_group"] = roster["position"].map(_synthetic_pos_group)
        roster["matched"] = True
        roster["match_type"] = "exact"
        roster["wage_source"] = "synthetic_fixture"

        ratings = build_ratings(pmv, minutes, roster, min_minutes=1.0)
        return pmv, ratings

    pmv_1, ratings_1 = _run_once()
    pmv_2, ratings_2 = _run_once()

    assert not pmv_1.empty
    assert not ratings_1.empty
    assert {"vaep", "vaep_off", "vaep_def"}.issubset(pmv_1.columns)
    assert ratings_1["vaep_per90"].notna().all()
    pd.testing.assert_frame_equal(pmv_1, pmv_2)
    pd.testing.assert_frame_equal(ratings_1, ratings_2)
