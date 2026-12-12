# Copyright (c) 2026, Minghua Shen.
"""Persistent, best-effort cache for CPU reference (golden) tensors.

The cache is deliberately independent from pytest and NPU state.  Callers pass
case metadata, the CPU inputs used by the reference, and a function that
returns a mapping of tensors.  A cache failure only causes a recomputation.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import tarfile
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
from tests.common.timing import add


_FORMAT_VERSION = 2
_DEFAULT_CACHE_DIR = "/var/cache/flash-attention-npu/golden_cache"
_RETRY_HANDLERS: dict[int, Callable[[], bool]] = {}

# While a golden compute is in flight the interval is already reported as
# "golden", so the reference wrapper stays quiet and "ref" means work done
# outside the cache -- the two parts stay disjoint for the CI reporter.
_GOLDEN_COMPUTE_DEPTH = 0


@contextlib.contextmanager
def _golden_compute():
    global _GOLDEN_COMPUTE_DEPTH
    _GOLDEN_COMPUTE_DEPTH += 1
    try:
        yield
    finally:
        _GOLDEN_COMPUTE_DEPTH -= 1


def register_retry(
    values: Mapping[str, torch.Tensor], refresh_fn: Callable[[], Mapping[str, torch.Tensor]]
) -> None:
    """Associate cached tensors with a one-shot refresh callback."""
    used = False

    def retry() -> bool:
        nonlocal used
        if used:
            return False
        used = True
        refreshed = refresh_fn()
        for name, value in values.items():
            # detach(): a grad-carrying refresh would graft the reference graph
            # onto the cached tensor and keep it alive.
            value.copy_(refreshed[name].detach().to(device=value.device, dtype=value.dtype))
        for value in values.values():
            _RETRY_HANDLERS.pop(id(value), None)
        return True

    for value in values.values():
        _RETRY_HANDLERS[id(value)] = retry


def clear_retry_handlers() -> None:
    """Release inputs and cached tensors held by unused retries after each test."""
    _RETRY_HANDLERS.clear()


def retry_cached_value(value: torch.Tensor) -> bool:
    current = value
    while isinstance(current, torch.Tensor):
        handler = _RETRY_HANDLERS.get(id(current))
        if handler is not None:
            return handler()
        current = getattr(current, "_base", None)
    return False


def _record_cache_event(event: str, nodeid: str) -> None:
    """Append a best-effort cache event for CI observability."""
    stats_file = os.environ.get("GOLDEN_CACHE_STATS_FILE")
    if not stats_file:
        return
    test_file = os.environ.get("GOLDEN_CACHE_TEST_FILE", "")
    scope = "selftest" if Path(test_file).name == "test_golden_cache.py" else "test"
    safe_nodeid = str(nodeid).replace("\t", " ").replace("\n", " ")
    try:
        path = Path(stats_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            stream.write(f"{event}\t{scope}\t{os.getpid()}\t{safe_nodeid}\n")
            stream.flush()
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


def _env_bool(name: str, default: bool = False) -> bool:
    return os.environ.get(name, "1" if default else "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _json_value(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    return repr(value)


def _tensor_digest(tensor: torch.Tensor) -> dict[str, Any]:
    cpu = tensor.detach().to(device="cpu").contiguous()
    data = cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
    return {
        "dtype": str(cpu.dtype),
        "shape": list(cpu.shape),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def input_digest(inputs: Any) -> Any:
    """Return a deterministic, content-based digest description for inputs."""
    if isinstance(inputs, torch.Tensor):
        return _tensor_digest(inputs)
    if isinstance(inputs, Mapping):
        return {str(key): input_digest(inputs[key]) for key in sorted(inputs, key=str)}
    if isinstance(inputs, (list, tuple)):
        return [input_digest(item) for item in inputs]
    return _json_value(inputs)


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(_json_value(value), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _source_digest(paths: list[str] | tuple[str, ...] | None) -> str:
    hasher = hashlib.sha256()
    for path in sorted(paths or ()):
        hasher.update(path.encode())
        try:
            hasher.update(Path(path).read_bytes())
        except OSError:
            hasher.update(b"<missing>")
    return hasher.hexdigest()


def _cache_root() -> Path:
    return Path(os.environ.get("GOLDEN_CACHE_DIR", _DEFAULT_CACHE_DIR))


def _cache_enabled() -> bool:
    return os.environ.get("GOLDEN_CACHE_MODE", "off").strip().lower() not in {
        "off",
        "0",
        "false",
        "disabled",
    }


def _safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in "._-" else "_" for char in value)


def _cache_limits() -> tuple[int, int]:
    def get(name: str, default: int) -> int:
        try:
            return max(0, int(os.environ.get(name, default)))
        except ValueError:
            return default

    return (
        get("GOLDEN_CACHE_MAX_BYTES", 40 * 1024**3),
        get("GOLDEN_CACHE_MAX_AGE_DAYS", 30),
    )


@contextlib.contextmanager
def _exclusive_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / "golden_cache.lock"
    with lock_path.open("a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


@contextlib.contextmanager
def _case_lock(root: Path, case_hash: str):
    locks = root / "locks"
    try:
        locks.mkdir(parents=True, exist_ok=True)
        lock_file = (locks / f"{case_hash}.lock").open("a+")
    except OSError:
        # The cache is optional.  A read-only or unavailable mount must not
        # prevent the reference computation from running.
        yield
        return
    try:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        except OSError:
            yield
            return
        try:
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    finally:
        lock_file.close()


def _load_artifact(path: Path, expected: dict[str, Any]) -> dict[str, torch.Tensor]:
    with tempfile.TemporaryDirectory(prefix="golden-read-", dir=path.parent) as temp:
        with tarfile.open(path, "r:gz") as archive:
            members = archive.getmembers()
            for member in members:
                if not member.isfile() or Path(member.name).name != member.name:
                    raise ValueError("cache archive contains an unsupported member")
                target = Path(temp, member.name).resolve()
                if not str(target).startswith(str(Path(temp).resolve()) + os.sep):
                    raise ValueError("cache archive contains an unsafe path")
            archive.extractall(temp)
        metadata = json.loads(Path(temp, "metadata.json").read_text())
        if metadata != expected:
            raise ValueError("cache metadata does not match current case")
        result: dict[str, torch.Tensor] = {}
        for tensor_path in sorted(Path(temp).glob("*.pt")):
            with tensor_path.open("rb") as stream:
                try:
                    result[tensor_path.stem] = torch.load(
                        stream, map_location="cpu", weights_only=True
                    )
                except TypeError:  # torch versions before weights_only
                    stream.seek(0)
                    result[tensor_path.stem] = torch.load(stream, map_location="cpu")
        if not result:
            raise ValueError("cache artifact contains no tensors")
        expected_names = set(expected["value_names"])
        if set(result) != expected_names:
            raise ValueError(
                f"cache artifact tensors {sorted(result)} do not match "
                f"expected {sorted(expected_names)}"
            )
        return result


def _write_artifact(
    path: Path,
    metadata: dict[str, Any],
    values: Mapping[str, torch.Tensor],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=".case-", suffix=".tar.gz", dir=path.parent, delete=False
    ) as tmp:
        temp_path = Path(tmp.name)
    try:
        with tempfile.TemporaryDirectory(prefix="golden-write-", dir=path.parent) as temp:
            Path(temp, "metadata.json").write_text(
                json.dumps(metadata, sort_keys=True, separators=(",", ":"))
            )
            for name, value in values.items():
                if not isinstance(value, torch.Tensor):
                    raise TypeError(f"golden value {name!r} is not a tensor")
                with Path(temp, f"{_safe_name(name)}.pt").open("wb") as stream:
                    torch.save(value.detach().to(device="cpu"), stream)
            with tarfile.open(temp_path, "w:gz") as archive:
                for child in sorted(Path(temp).iterdir()):
                    archive.add(child, arcname=child.name)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def _evict(root: Path, newest: Path) -> None:
    """Bound disk usage by age and size while preserving the just-written case."""
    interval = int(os.environ.get("GOLDEN_CACHE_EVICT_INTERVAL_SECONDS", "60"))
    stamp = root / "last_eviction"
    if interval > 0 and stamp.is_file() and time.time() - stamp.stat().st_mtime < interval:
        return
    max_bytes, max_age_days = _cache_limits()
    cutoff = time.time() - max_age_days * 86400 if max_age_days else None
    artifacts = []
    namespaces = [root / "v2", *root.glob("common_*")]
    for path in (
        artifact
        for namespace in namespaces
        if namespace.is_dir()
        for artifact in namespace.rglob("case_*.tar.gz")
    ):
        try:
            stat = path.stat()
        except OSError:
            continue
        if path != newest and cutoff is not None and stat.st_mtime < cutoff:
            path.unlink(missing_ok=True)
        else:
            artifacts.append((stat.st_mtime, stat.st_size, path))
    total = sum(size for _, size, _ in artifacts)
    if max_bytes and total > max_bytes:
        for _, size, path in sorted(artifacts):
            if total <= max_bytes:
                break
            if path != newest:
                path.unlink(missing_ok=True)
                total -= size
    stamp.touch()


def get_or_compute_golden(
    *,
    nodeid: str,
    api_name: str = "reference",
    metadata: Mapping[str, Any],
    inputs: Any,
    compute_fn: Callable[[], Mapping[str, torch.Tensor]],
    expected_keys: tuple[str, ...],
    source_files: list[str] | tuple[str, ...] | None = None,
    force_refresh: bool = False,
    return_status: bool = False,
) -> dict[str, torch.Tensor] | tuple[dict[str, torch.Tensor], str]:
    """Load a case artifact or compute and atomically persist it.

    ``compute_fn`` is called only on a miss, a damaged artifact, or when
    ``GOLDEN_CACHE_REFRESH=1`` is set.  Returned tensors are detached CPU
    tensors on a cache hit and retain the caller's tensors on a miss.
    """
    timing_state = getattr(get_or_compute_golden, "_ci_timing_state", None)
    started = time.perf_counter()
    if not _cache_enabled():
        _record_cache_event("disabled", nodeid)
        with _golden_compute():
            result = dict(compute_fn())
        if timing_state is not None:
            add(timing_state, "golden", time.perf_counter() - started, "golden=disabled")
        return (result, "disabled") if return_status else result

    value_names = sorted(set(expected_keys))
    if len(value_names) != len(expected_keys):
        raise ValueError("expected_keys must contain unique names")
    if not isinstance(api_name, str) or not api_name.strip():
        raise ValueError("api_name must be a nonempty string")
    # Only the active pytest node has a repeat-independent ID. Explicit IDs
    # supplied by callers remain distinct, and events keep the execution ID.
    case_id = nodeid
    if nodeid == os.environ.get("GOLDEN_CACHE_NODEID"):
        case_id = os.environ.get("GOLDEN_CACHE_CASE_ID", nodeid)
    case_metadata = {
        "format_version": _FORMAT_VERSION,
        "nodeid": case_id,
        "api_name": api_name,
        "metadata": _json_value(dict(metadata)),
        "inputs": input_digest(inputs),
        "source_digest": _source_digest(source_files),
        "runtime": {"torch": torch.__version__},
        "value_names": value_names,
    }
    common_hash = _sha256_json(
        {"source": case_metadata["source_digest"], "runtime": case_metadata["runtime"]}
    )[:16]
    seed = _safe_name(str(dict(metadata).get("seed", os.environ.get("CI_TORCH_SEED", "per-case"))))
    test_hash = _sha256_json(case_id.split("::", 1)[0])[:16]
    api_hash = _sha256_json(api_name)[:16]
    case_hash = _sha256_json(case_metadata)[:32]
    root = _cache_root()
    artifact = (
        root
        / "v2"
        / f"common_{common_hash}_seed_{seed}"
        / f"test_{test_hash}"
        / f"api_{_safe_name(api_name)[:48]}_{api_hash}"
        / f"case_{case_hash}.tar.gz"
    )

    refresh = force_refresh or _env_bool("GOLDEN_CACHE_REFRESH")

    def load_cached(report_error: bool) -> dict[str, torch.Tensor] | None:
        if not artifact.is_file():
            return None
        try:
            result = _load_artifact(artifact, case_metadata)
            with contextlib.suppress(OSError):
                os.utime(artifact, None)
            _record_cache_event("hit", nodeid)
            print(f"[golden-cache] hit {nodeid}")
            if timing_state is not None:
                add(timing_state, "golden", time.perf_counter() - started, "golden=hit")
            return result
        except Exception as exc:  # cache is an optimization, never a test failure
            if report_error:
                _record_cache_event("read_error", nodeid)
                if timing_state is not None:
                    timing_state["events"].append("golden=read_error")
                warnings.warn(
                    f"golden cache read failed for {nodeid}: {exc}; recomputing",
                    RuntimeWarning,
                )
            return None

    if not refresh:
        cached = load_cached(report_error=True)
        if cached is not None:
            return (cached, "hit") if return_status else cached

    with _case_lock(root, case_hash):
        if not refresh:
            cached = load_cached(report_error=False)
            if cached is not None:
                return (cached, "hit") if return_status else cached
        _record_cache_event("refresh" if refresh else "miss", nodeid)
        with _golden_compute():
            values = dict(compute_fn())
        if set(values) != set(value_names):
            raise ValueError(
                f"computed golden tensors {sorted(values)} do not match expected {value_names}"
            )
        try:
            with _exclusive_lock(root):
                _write_artifact(artifact, case_metadata, values)
                _evict(root, artifact)
            _record_cache_event("write_ok", nodeid)
            print(f"[golden-cache] {'refresh' if refresh else 'miss'} {nodeid}")
        except Exception as exc:
            _record_cache_event("write_error", nodeid)
            warnings.warn(
                f"golden cache write failed for {nodeid}: {exc}; continuing",
                RuntimeWarning,
            )
    status = "refresh" if refresh else "miss"
    if timing_state is not None:
        recovered = "read_error->" if "golden=read_error" in timing_state["events"] else ""
        add(timing_state, "golden", time.perf_counter() - started, "golden=" + recovered + status)
    return (values, status) if return_status else values


def golden_compute_in_progress() -> bool:
    """True while ``get_or_compute_golden`` is running its ``compute_fn``."""
    return _GOLDEN_COMPUTE_DEPTH > 0


__all__ = [
    "clear_retry_handlers",
    "get_or_compute_golden",
    "golden_compute_in_progress",
    "input_digest",
    "register_retry",
    "retry_cached_value",
]
