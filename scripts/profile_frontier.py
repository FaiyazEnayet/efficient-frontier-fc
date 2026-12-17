"""Profile the efficient-frontier sweep on the committed demo pool.

Opt-in measurement tool (Stage 3 U14); nothing runs it by default.
It times loading the demo pool, the default frontier sweep (inputs
validated and MILP coefficients rebuilt per budget), the
coefficient-reuse sweep (built once, re-solved per budget), and a
cache write plus hash verification of the frontier table. Each
sweep is repeated and the median wall time reported, with the
per-budget solver records of the final reuse sweep summarized so
the bottleneck is measured, not assumed. The two sweeps must agree
exactly or the script fails.

Usage: python scripts/profile_frontier.py [--reps 5]
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import tempfile
from pathlib import Path

import pandas as pd
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from effc.analysis.cache_integrity import verify_cached_file, write_cached_bytes
from effc.analysis.profiling import stage_timer, summarize_records
from effc.portfolio.portfolio import efficient_frontier

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=5)
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be positive")

    records: list = []
    with stage_timer("load_demo_pool", records):
        players = pd.read_csv(ROOT / "demo" / "players.csv")
        published = pd.read_csv(ROOT / "demo" / "frontier.csv")
    budgets = published["budget"].to_numpy(dtype=float)

    default_times, reuse_times = [], []
    default_out = reuse_out = None
    budget_records: list = []
    for rep in range(args.reps):
        sweep_records: list = []
        with stage_timer("frontier_default_sweep", sweep_records):
            default_out = efficient_frontier(players, budgets)
        default_times.append(sweep_records[-1]["seconds"])
        budget_records = []
        with stage_timer("frontier_reuse_sweep", sweep_records):
            reuse_out = efficient_frontier(
                players, budgets,
                reuse_coefficients=True, profile_records=budget_records,
            )
        reuse_times.append(sweep_records[-1]["seconds"])
        records.extend(sweep_records)

    pd.testing.assert_frame_equal(default_out, reuse_out, check_exact=True)

    with tempfile.TemporaryDirectory() as tmp:
        cache_path = str(Path(tmp) / "frontier.csv")
        with stage_timer("cache_write_and_verify", records):
            write_cached_bytes(
                cache_path, reuse_out.to_csv(index=False).encode("utf-8")
            )
            status = verify_cached_file(cache_path)["status"]
    if status != "ok":
        raise SystemExit(f"cache verification failed: {status}")

    solver_seconds = sum(r["seconds"] for r in budget_records)
    report = {
        "context": {
            "python": platform.python_version(),
            "scipy": scipy.__version__,
            "machine": platform.machine(),
            "pool_players": int(len(players)),
            "budgets": int(len(budgets)),
            "budget_min": float(budgets.min()),
            "budget_max": float(budgets.max()),
            "reps": args.reps,
        },
        "median_seconds": {
            "frontier_default_sweep": statistics.median(default_times),
            "frontier_reuse_sweep": statistics.median(reuse_times),
        },
        "all_seconds": {
            "frontier_default_sweep": default_times,
            "frontier_reuse_sweep": reuse_times,
        },
        "reuse_sweep_solver_stage_seconds_final_rep": solver_seconds,
        "reuse_sweep_non_solver_seconds_final_rep": (
            reuse_times[-1] - solver_seconds
        ),
        "budget_records_summary": summarize_records(budget_records),
        "slowest_budget_final_rep": max(
            budget_records, key=lambda r: r["seconds"]
        )["metadata"]["budget"],
        "solver_nodes_total_final_rep": sum(
            r["solver"]["mip_node_count"] or 0 for r in budget_records
        ),
        "solver_gap_max_final_rep": max(
            r["solver"]["mip_gap"] or 0.0 for r in budget_records
        ),
        "stage_records": records,
        "cache_status": status,
        "sweeps_identical": True,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
