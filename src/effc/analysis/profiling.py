"""Opt-in stage profiling (Stage 3 U14).

Nothing in the package profiles by default. A caller wraps a stage in
``stage_timer`` and gets back a JSON-serializable record with the
stage name, wall seconds, CPU seconds and peak resident memory.
Solver statistics (status, gap, node count, dual bound) can be
attached to the record by the code that ran the solver, so a profile
of a frontier sweep shows where time actually went instead of where
it was assumed to go.

Peak RSS comes from ``resource.getrusage`` and is a process-wide
high-water mark, not a per-stage allocation measure: the delta
between stage entry and exit is reported as ``peak_rss_delta_mb``
and is zero whenever an earlier stage already set the high-water
mark. Read it as "this stage pushed the process peak up by at most
this much", never as the stage's own footprint.
"""

from __future__ import annotations

import platform
import resource
import time
from contextlib import contextmanager


def peak_rss_mb() -> float:
    """Process peak resident set size in mebibytes.

    ``ru_maxrss`` is in kibibytes on Linux and bytes on macOS.
    """
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


class _StageHandle:
    """Handle yielded by ``stage_timer`` for attaching stage detail."""

    def __init__(self, name: str):
        self.name = name
        self.solver_stats: dict | None = None
        self.metadata: dict = {}
        self.record: dict | None = None

    def set_solver_stats(self, stats: dict) -> None:
        """Attach solver statistics (status, gap, nodes, bound)."""
        self.solver_stats = dict(stats)

    def set_metadata(self, **items) -> None:
        self.metadata.update(items)


@contextmanager
def stage_timer(
    name: str,
    records: list | None = None,
    *,
    clock=time.perf_counter,
    cpu_clock=time.process_time,
    rss_fn=peak_rss_mb,
):
    """Time one stage and emit a structured record.

    The record is appended to ``records`` when a list is given and is
    always available as ``handle.record`` after the block exits,
    including when the block raises (the record then carries an
    ``error`` field naming the exception type, and the exception
    propagates). Clocks and the RSS reader are injectable so tests
    can pin the arithmetic exactly instead of asserting on timing.
    """
    if not name or not str(name).strip():
        raise ValueError("stage name must be non-empty")
    handle = _StageHandle(str(name))
    wall_start = clock()
    cpu_start = cpu_clock()
    rss_start = rss_fn()
    error = None
    try:
        yield handle
    except BaseException as exc:  # record, then propagate unchanged
        error = type(exc).__name__
        raise
    finally:
        rss_end = rss_fn()
        record = {
            "stage": handle.name,
            "seconds": float(clock() - wall_start),
            "cpu_seconds": float(cpu_clock() - cpu_start),
            "peak_rss_mb": float(rss_end),
            "peak_rss_delta_mb": float(max(0.0, rss_end - rss_start)),
            "solver": handle.solver_stats,
            "metadata": dict(handle.metadata),
            "error": error,
        }
        handle.record = record
        if records is not None:
            records.append(record)


def summarize_records(records: list) -> dict:
    """Total time and the bottleneck stage over profile records.

    The bottleneck is the stage with the largest wall time; its share
    is that time over the summed stage times (stages may nest, so the
    share is a ranking aid, not a partition of total runtime).
    """
    if not records:
        return {
            "n_stages": 0,
            "total_seconds": 0.0,
            "bottleneck_stage": None,
            "bottleneck_seconds": 0.0,
            "bottleneck_share": 0.0,
        }
    total = float(sum(float(r["seconds"]) for r in records))
    worst = max(records, key=lambda r: float(r["seconds"]))
    worst_seconds = float(worst["seconds"])
    return {
        "n_stages": len(records),
        "total_seconds": total,
        "bottleneck_stage": worst["stage"],
        "bottleneck_seconds": worst_seconds,
        "bottleneck_share": (worst_seconds / total) if total > 0 else 0.0,
    }
