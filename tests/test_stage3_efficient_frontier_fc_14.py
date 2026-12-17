"""Stage 3 efficient-frontier-fc U14: performance engineering,
reproducibility and operational scaling.

What is pinned here: the opt-in stage profiler emits structured
records (wall, CPU, peak RSS, solver statistics passthrough); cached
artifacts are written atomically with a versioned SHA-256 sidecar and
corruption is detected explicitly, never silently reused; the MILP
coefficient-reuse frontier sweep returns selections and values
identical to the default per-budget path on the committed demo pool
and on a penalized synthetic pool; and a clean rebuild of the demo
frontier at a fixed budget reproduces the published value within a
documented tolerance. No test asserts on speed: timings are measured
by scripts/profile_frontier.py and reported with their context, not
gated in CI where they would flake.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from effc.analysis.cache_integrity import (
    CacheCorruptionError,
    atomic_write_bytes,
    read_cached_bytes,
    sha256_bytes,
    sidecar_path,
    verify_cached_file,
    write_cached_bytes,
)
from effc.analysis.profiling import (
    peak_rss_mb,
    stage_timer,
    summarize_records,
)
from effc.portfolio.portfolio import efficient_frontier, select_squad

ROOT = Path(__file__).resolve().parent.parent
DEMO_BUDGETS = [300_000.0, 500_000.0, 700_000.0, 1_000_000.0]
# Published demo/frontier.csv value at the 500,000 EUR/week budget.
# A clean rebuild must land within this absolute tolerance; the wage
# bill and squad size must match exactly.
PUBLISHED_500K_VAEP = 9.66036245249122
REBUILD_TOLERANCE = 1e-6


def _demo_pool():
    return pd.read_csv(ROOT / "demo" / "players.csv")


# ---------------------------------------------------------------------------
# Profiler
# ---------------------------------------------------------------------------

def test_stage_timer_record_structure_with_fake_clocks():
    wall = iter([10.0, 12.5])
    cpu = iter([3.0, 4.25])
    rss = iter([100.0, 130.0])
    records = []
    with stage_timer(
        "solve", records,
        clock=lambda: next(wall),
        cpu_clock=lambda: next(cpu),
        rss_fn=lambda: next(rss),
    ) as handle:
        handle.set_solver_stats({"status": 0, "mip_gap": 0.0})
        handle.set_metadata(budget=500_000.0)
    assert len(records) == 1
    record = records[0]
    assert handle.record is record
    assert record["stage"] == "solve"
    assert record["seconds"] == 2.5
    assert record["cpu_seconds"] == 1.25
    assert record["peak_rss_mb"] == 130.0
    assert record["peak_rss_delta_mb"] == 30.0
    assert record["solver"] == {"status": 0, "mip_gap": 0.0}
    assert record["metadata"] == {"budget": 500_000.0}
    assert record["error"] is None
    json.dumps(record)  # records are JSON-serializable


def test_stage_timer_records_errors_and_reraises():
    records = []
    with pytest.raises(RuntimeError, match="boom"):
        with stage_timer("failing_stage", records):
            raise RuntimeError("boom")
    assert len(records) == 1
    assert records[0]["error"] == "RuntimeError"
    assert records[0]["seconds"] >= 0.0
    assert records[0]["cpu_seconds"] >= 0.0
    assert records[0]["peak_rss_mb"] > 0.0


def test_stage_timer_rejects_empty_name_and_peak_rss_is_positive():
    with pytest.raises(ValueError):
        with stage_timer("  "):
            pass
    assert peak_rss_mb() > 0.0


def test_summarize_records_names_the_bottleneck():
    records = [
        {"stage": "load", "seconds": 1.0},
        {"stage": "solve", "seconds": 3.0},
        {"stage": "write", "seconds": 1.0},
    ]
    summary = summarize_records(records)
    assert summary["n_stages"] == 3
    assert summary["total_seconds"] == 5.0
    assert summary["bottleneck_stage"] == "solve"
    assert summary["bottleneck_seconds"] == 3.0
    assert summary["bottleneck_share"] == pytest.approx(0.6)
    assert summarize_records([])["bottleneck_stage"] is None


# ---------------------------------------------------------------------------
# Cache integrity and atomic writes
# ---------------------------------------------------------------------------

def test_atomic_write_replaces_and_leaves_no_temp_files(tmp_path):
    target = tmp_path / "nested" / "artifact.bin"
    atomic_write_bytes(str(target), b"first")
    assert target.read_bytes() == b"first"
    atomic_write_bytes(str(target), b"second-longer")
    assert target.read_bytes() == b"second-longer"
    assert [p.name for p in target.parent.iterdir()] == ["artifact.bin"]


def test_cached_bytes_round_trip_and_sidecar_schema(tmp_path):
    target = str(tmp_path / "models.pkl")
    data = b"cached-bundle-bytes"
    record = write_cached_bytes(target, data)
    assert record["schema_version"] == 1
    assert record["algorithm"] == "sha256"
    assert record["sha256"] == sha256_bytes(data)
    assert record["size_bytes"] == len(data)
    sidecar = json.loads(Path(sidecar_path(target)).read_text())
    assert sidecar == record
    result = verify_cached_file(target)
    assert result["status"] == "ok"
    assert result["expected_sha256"] == result["actual_sha256"]
    assert read_cached_bytes(target) == data


def test_cache_corruption_is_detected_never_reused(tmp_path):
    target = tmp_path / "oof.pkl"
    write_cached_bytes(str(target), b"original-bytes")
    raw = bytearray(target.read_bytes())
    raw[0] ^= 0xFF  # same size, different bytes: only the hash catches it
    target.write_bytes(bytes(raw))
    result = verify_cached_file(str(target))
    assert result["status"] == "corrupt"
    assert result["expected_sha256"] != result["actual_sha256"]
    with pytest.raises(CacheCorruptionError) as excinfo:
        read_cached_bytes(str(target))
    assert excinfo.value.status == "corrupt"


def test_truncated_cache_is_detected(tmp_path):
    target = tmp_path / "oof.pkl"
    write_cached_bytes(str(target), b"0123456789")
    target.write_bytes(b"0123")
    assert verify_cached_file(str(target))["status"] == "corrupt"
    with pytest.raises(CacheCorruptionError):
        read_cached_bytes(str(target))


def test_missing_sidecar_and_invalid_sidecar_are_explicit(tmp_path):
    target = tmp_path / "models.pkl"
    target.write_bytes(b"bytes without a sidecar")
    assert verify_cached_file(str(target))["status"] == "missing_sidecar"
    with pytest.raises(CacheCorruptionError) as excinfo:
        read_cached_bytes(str(target))
    assert excinfo.value.status == "missing_sidecar"

    write_cached_bytes(str(target), b"bytes")
    Path(sidecar_path(str(target))).write_text("not json")
    assert verify_cached_file(str(target))["status"] == "invalid_sidecar"
    with pytest.raises(CacheCorruptionError):
        read_cached_bytes(str(target))


def test_missing_cache_file_status_and_read_error(tmp_path):
    target = str(tmp_path / "absent.pkl")
    assert verify_cached_file(target)["status"] == "missing"
    with pytest.raises(FileNotFoundError):
        read_cached_bytes(target)


def test_stale_sidecar_after_rewrite_without_sidecar_update(tmp_path):
    # Simulates an interrupted write_cached_bytes: new data landed,
    # the old sidecar is still there. Verification must fail.
    target = str(tmp_path / "models.pkl")
    write_cached_bytes(target, b"version one")
    atomic_write_bytes(target, b"version two!")
    assert verify_cached_file(target)["status"] == "corrupt"


# ---------------------------------------------------------------------------
# MILP coefficient reuse equivalence
# ---------------------------------------------------------------------------

def test_reuse_frontier_matches_default_on_demo_pool():
    players = _demo_pool()
    default = efficient_frontier(players, np.array(DEMO_BUDGETS))
    reuse = efficient_frontier(
        players, np.array(DEMO_BUDGETS), reuse_coefficients=True
    )
    pd.testing.assert_frame_equal(default, reuse, check_exact=True)
    assert len(reuse) == len(DEMO_BUDGETS)
    assert (reuse["n_players"] == 23).all()
    assert (reuse["wage_bill"] <= reuse["budget"]).all()


def test_reuse_selections_match_select_squad_on_demo_pool():
    players = _demo_pool()
    for budget in DEMO_BUDGETS:
        squad = select_squad(players, budget)
        row = efficient_frontier(
            players, np.array([budget]), reuse_coefficients=True
        ).iloc[0]
        assert row["exp_vaep_per90"] == squad["vaep_per90"].sum()
        assert row["wage_bill"] == squad["wage_eur"].sum()
        assert row["n_players"] == len(squad)


def _penalized_pool():
    rng = np.random.default_rng(14)
    groups = (["GK"] * 4 + ["DEF"] * 10 + ["MID"] * 10 + ["FWD"] * 6)
    players = pd.DataFrame({
        "player_id": range(1, 31),
        "pos_group": groups,
        "vaep_per90": rng.uniform(0.0, 0.4, 30),
        "wage_eur": rng.uniform(5_000.0, 90_000.0, 30),
    })
    idio = pd.Series(rng.uniform(0.0, 0.01, 30), index=players["player_id"])
    unc = pd.Series(rng.uniform(0.0, 0.05, 30), index=players["player_id"])
    return players, idio, unc


def test_reuse_frontier_matches_default_with_penalties():
    players, idio, unc = _penalized_pool()
    budgets = np.array([250_000.0, 400_000.0, 700_000.0])
    kwargs = dict(gamma=2.0, idio_var=idio, kappa=1.5, uncertainty=unc)
    default = efficient_frontier(players, budgets, **kwargs)
    reuse = efficient_frontier(
        players, budgets, reuse_coefficients=True, **kwargs
    )
    pd.testing.assert_frame_equal(default, reuse, check_exact=True)


def test_reuse_frontier_skips_infeasible_and_rejects_bad_inputs():
    players = _demo_pool()
    budgets = np.array([1.0, 500_000.0])  # first budget buys nobody
    default = efficient_frontier(players, budgets)
    reuse = efficient_frontier(players, budgets, reuse_coefficients=True)
    pd.testing.assert_frame_equal(default, reuse, check_exact=True)
    assert list(reuse["budget"]) == [500_000.0]

    with pytest.raises(ValueError, match="NaN budget"):
        efficient_frontier(
            players, np.array([500_000.0, np.nan]), reuse_coefficients=True
        )
    with pytest.raises(ValueError, match="kappa"):
        efficient_frontier(
            players, np.array([500_000.0]),
            reuse_coefficients=True, kappa=-1.0,
        )
    empty = efficient_frontier(
        players, np.array([]), reuse_coefficients=True
    )
    assert len(empty) == 0


def test_profile_records_collect_solver_statistics_on_reuse_path():
    players = _demo_pool()
    records = []
    out = efficient_frontier(
        players, np.array([500_000.0, 700_000.0]),
        reuse_coefficients=True, profile_records=records,
    )
    assert len(out) == 2
    assert len(records) == 2
    for record, budget in zip(records, [500_000.0, 700_000.0]):
        assert record["stage"] == "frontier_budget"
        assert record["metadata"]["budget"] == budget
        assert record["seconds"] >= 0.0
        assert record["cpu_seconds"] >= 0.0
        assert record["peak_rss_mb"] > 0.0
        assert record["error"] is None
        solver = record["solver"]
        assert solver["status"] == 0
        # HiGHS stops at its default mip tolerance, so the reported
        # gap is small but not exactly zero.
        assert 0.0 <= solver["mip_gap"] < 1e-3
        assert solver["mip_node_count"] >= 0
        assert solver["objective"] == pytest.approx(
            out.loc[out["budget"] == budget, "exp_vaep_per90"].iloc[0],
            abs=1e-6,
        )
    json.dumps(records)


def test_profile_records_on_default_path_have_no_solver_stats():
    players = _demo_pool()
    records = []
    efficient_frontier(
        players, np.array([500_000.0]), profile_records=records
    )
    assert len(records) == 1
    assert records[0]["solver"] is None
    assert records[0]["seconds"] >= 0.0


# ---------------------------------------------------------------------------
# Reproducibility: clean rebuild against the published value
# ---------------------------------------------------------------------------

def test_clean_rebuild_reproduces_published_demo_value():
    players = _demo_pool()
    first = efficient_frontier(
        players, np.array([500_000.0]), reuse_coefficients=True
    ).iloc[0]
    second = efficient_frontier(
        players, np.array([500_000.0]), reuse_coefficients=True
    ).iloc[0]
    # Two clean rebuilds agree exactly with each other and with the
    # published demo frontier within the documented tolerance.
    assert first["exp_vaep_per90"] == second["exp_vaep_per90"]
    assert abs(first["exp_vaep_per90"] - PUBLISHED_500K_VAEP) <= (
        REBUILD_TOLERANCE
    )
    assert first["wage_bill"] == 500_000.0
    assert first["n_players"] == 23


def test_rebuilt_frontier_cache_round_trip_and_corruption(tmp_path):
    players = _demo_pool()
    frontier = efficient_frontier(
        players, np.array(DEMO_BUDGETS), reuse_coefficients=True
    )
    target = str(tmp_path / "frontier.csv")
    write_cached_bytes(target, frontier.to_csv(index=False).encode("utf-8"))
    assert verify_cached_file(target)["status"] == "ok"
    restored = pd.read_csv(
        Path(target), dtype={"budget": float}
    )
    pd.testing.assert_frame_equal(
        frontier.reset_index(drop=True), restored,
        check_exact=False, atol=1e-12,
    )
    raw = bytearray(Path(target).read_bytes())
    raw[-2] ^= 0x01
    Path(target).write_bytes(bytes(raw))
    assert verify_cached_file(target)["status"] == "corrupt"
    with pytest.raises(CacheCorruptionError):
        read_cached_bytes(target)
