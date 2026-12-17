"""Content-hash integrity for cached artifacts (Stage 3 U14).

The model caches in ``effc.vaep.improved`` are keyed by fingerprints
of their inputs (config, seed, match IDs, frame content digest) and
carry a hit/miss manifest, but the cached file bytes themselves are
loaded without any integrity check: a truncated or corrupted pickle
at the expected path would be reused or fail deep inside unpickling.
These helpers close that gap on an opt-in basis. Nothing calls them
by default and no published value changes; the integration point for
a cache writer is to store bytes with ``write_cached_bytes`` and to
gate reuse on ``verify_cached_file`` (or read through
``read_cached_bytes``, which refuses anything but a verified file).

A cached artifact is the data file plus a typed, versioned sidecar
``<path>.sha256.json`` recording the schema version, algorithm,
SHA-256 of the data bytes and their size. Writes are atomic: bytes
land in a temporary file in the same directory, are flushed and
fsynced, then moved over the target with ``os.replace``. The data
file is written before its sidecar, so an interrupted write leaves a
missing or stale sidecar, which verification reports explicitly
instead of silently reusing the artifact.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile

SCHEMA_VERSION = 1
SIDECAR_SUFFIX = ".sha256.json"
_CHUNK = 1024 * 1024


class CacheCorruptionError(RuntimeError):
    """A cached artifact failed integrity verification.

    ``status`` is the machine-readable verification status (for
    example ``"corrupt"`` or ``"missing_sidecar"``); the message
    names the path and what mismatched.
    """

    def __init__(self, status: str, detail: str = ""):
        self.status = status
        msg = f"cached artifact failed integrity check ({status})"
        if detail:
            msg += f": {detail}"
        super().__init__(msg)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sidecar_path(path: str) -> str:
    return str(path) + SIDECAR_SUFFIX


def atomic_write_bytes(path: str, data: bytes) -> None:
    """Write ``data`` to ``path`` atomically.

    The temporary file lives in the target directory (same
    filesystem, so the rename is atomic), is fsynced before the
    rename, and the directory is fsynced after it on a best-effort
    basis. A failure leaves the previous target untouched and no
    temporary file behind.
    """
    path = str(path)
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".tmp-", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass  # directory fsync is best-effort (unsupported on some systems)


def write_cached_bytes(path: str, data: bytes) -> dict:
    """Atomically write a cached artifact plus its hash sidecar.

    Returns the sidecar record. Data first, sidecar second: a crash
    between the two is detected at verification time, never reused.
    """
    path = str(path)
    record = {
        "schema_version": SCHEMA_VERSION,
        "algorithm": "sha256",
        "sha256": sha256_bytes(data),
        "size_bytes": len(data),
    }
    atomic_write_bytes(path, data)
    atomic_write_bytes(
        sidecar_path(path),
        json.dumps(record, indent=2, sort_keys=True).encode("utf-8"),
    )
    return record


def verify_cached_file(path: str) -> dict:
    """Verify a cached artifact against its sidecar; never raises
    for a corrupt artifact, it reports a status instead.

    Statuses: ``ok``, ``missing`` (no data file), ``missing_sidecar``,
    ``invalid_sidecar`` (unparseable or wrong schema), ``corrupt``
    (size or hash mismatch). The result carries the expected and
    actual hashes whenever both are known.
    """
    path = str(path)
    result = {
        "path": path,
        "status": None,
        "expected_sha256": None,
        "actual_sha256": None,
        "size_bytes": None,
    }
    if not os.path.exists(path):
        result["status"] = "missing"
        return result
    result["size_bytes"] = os.path.getsize(path)
    sidecar = sidecar_path(path)
    if not os.path.exists(sidecar):
        result["status"] = "missing_sidecar"
        result["actual_sha256"] = sha256_file(path)
        return result
    try:
        with open(sidecar, "rb") as fh:
            record = json.loads(fh.read().decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        result["status"] = "invalid_sidecar"
        return result
    if (
        not isinstance(record, dict)
        or record.get("schema_version") != SCHEMA_VERSION
        or record.get("algorithm") != "sha256"
        or not isinstance(record.get("sha256"), str)
        or len(record["sha256"]) != 64
        or not isinstance(record.get("size_bytes"), int)
    ):
        result["status"] = "invalid_sidecar"
        return result
    result["expected_sha256"] = record["sha256"]
    result["actual_sha256"] = sha256_file(path)
    if record["size_bytes"] != result["size_bytes"]:
        result["status"] = "corrupt"
        return result
    result["status"] = (
        "ok" if result["actual_sha256"] == record["sha256"] else "corrupt"
    )
    return result


def read_cached_bytes(path: str) -> bytes:
    """Read a cached artifact only if it verifies.

    A missing data file raises ``FileNotFoundError``; every other
    non-ok status raises ``CacheCorruptionError``. Corrupt bytes are
    never returned to the caller.
    """
    result = verify_cached_file(path)
    if result["status"] == "missing":
        raise FileNotFoundError(str(path))
    if result["status"] != "ok":
        raise CacheCorruptionError(
            result["status"],
            f"{path} (expected sha256 {result['expected_sha256']}, "
            f"actual {result['actual_sha256']})",
        )
    with open(path, "rb") as fh:
        return fh.read()
