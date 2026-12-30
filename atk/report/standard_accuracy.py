# Copyright (c) 2026, Minghua Shen.

"""Run ATK's standard comparison and retain named sweep verdicts."""

from collections import deque
from concurrent.futures import CancelledError, ThreadPoolExecutor
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
from threading import Condition
import time
import traceback

STANDARD_NAME = "cv_fused_double_benchmark"
ACCURACY_LEVEL = os.getenv("ATK_ACCURACY_LEVEL", "L2")
if ACCURACY_LEVEL not in ("L0", "L2"):
    raise ValueError(f"Unknown ATK_ACCURACY_LEVEL: {ACCURACY_LEVEL}")
ACCURACY = {
    STANDARD_NAME: {
        "max_re_ratio": 10.0 if ACCURACY_LEVEL == "L0" else 2.0,
        "avg_re_ratio": 2.0 if ACCURACY_LEVEL == "L0" else 1.2,
        "root_mean_squared_ratio": 2.0 if ACCURACY_LEVEL == "L0" else 1.2,
    }
}


def require_standard():
    from atk.tasks.post_process import AccuracyFactory

    try:
        return AccuracyFactory.get_accuracy(STANDARD_NAME)
    except KeyError:
        # Some binary ATK wheels do not auto-discover their extension modules.
        try:
            importlib.import_module("atk.tasks.post_process.cv_fused_double_benchmark_compare")
            return AccuracyFactory.get_accuracy(STANDARD_NAME)
        except (ImportError, KeyError) as exc:
            raise RuntimeError(
                f"ATK comparator {STANDARD_NAME!r} is not registered. "
                "Install the ATK precision provider that supplies it in this Python environment."
            ) from exc


def case_spec(config):
    spec = json.loads(next(item.range_values for item in config.inputs if item.name == "case_spec"))
    # ATK loop copies retain the original ID in default_seed and the frozen spec.
    # Give each copy its own RNG seed and artifact directory, keeping the first run intact.
    if config.id != spec["id"] and config.default_seed == spec["id"]:
        spec.update(id=config.id, seed=config.id)
    return spec


def register_case_reporting(case_dir, write_json):
    """Publish case results after the native comparator returns in the ATK worker."""
    from atk.tasks.post_process import ACCURACY_REGISTRY

    native = require_standard()
    if getattr(native, "_flash_attention_case_reporting", False):
        return

    class CaseReportingAccuracy(native):
        _flash_attention_case_reporting = True

        def precision_compare_for_case(self, main_node, remote_node, is_npu=False, device_id=0):
            results = super().precision_compare_for_case(main_node, remote_node, is_npu, device_id)
            spec = case_spec(self.case_config)
            publish_case_result(spec, case_dir(spec), write_json, results)
            return results

    ACCURACY_REGISTRY.register_with_key(STANDARD_NAME, CaseReportingAccuracy)


def numeric_names(outputs):
    return sorted(name for name in outputs if not name.endswith("_cache") and name != "metadata_ok")


def numeric_outputs(spec, outputs):
    import torch

    values = {name: outputs[name] for name in numeric_names(outputs)}
    if spec["api"] == "varlen" and spec.get("seqused_q") is not None:
        used = torch.cat(
            [torch.arange(n) < u for n, u in zip(spec["q_lengths"], spec["seqused_q"])]
        )
        for name in ("out", "lse"):
            if name in values:
                values[name] = values[name][:, used] if name == "lse" else values[name][used]
    # KV-cache LSE uses +inf for fully masked rows. Compare the sentinel
    # positions exactly in collect_metrics and avoid inf - inf in error ratios.
    if "k_cache" in outputs and "lse" in values:
        values["lse"] = values["lse"].masked_fill(torch.isposinf(values["lse"]), 0)
    return values


def read_case_error(folder):
    error_file = folder / "error.json"
    return json.loads(error_file.read_text()) if error_file.is_file() else None


def has_partial_forward(folder, error):
    return (
        error is not None
        and error.get("stage") == "npu_backward"
        and (folder / "actual.pt").is_file()
    )


def forward_outputs(outputs):
    return {name: outputs[name] for name in ("out", "lse") if name in outputs}


class _ForwardBuffer:
    """Pass FP64 forward tensors from high to low in batch order for one case."""

    def __init__(self):
        self._condition = Condition()
        self._pending = deque()
        self._closed = False

    def publish(self, batch, out, prob, raw):
        with self._condition:
            # Limit the number of large score matrices held ahead of the consumer.
            self._condition.wait_for(lambda: self._closed or len(self._pending) < 2)
            if self._closed:
                raise CancelledError("Low-precision backward stopped consuming FP64 results")
            self._pending.append((batch, out, prob, raw))
            self._condition.notify()

    def take(self, batch):
        with self._condition:
            self._condition.wait_for(lambda: self._closed or self._pending)
            if not self._pending:
                raise CancelledError("FP64 forward stopped before producing all results")
            if self._pending[0][0] != batch:
                raise RuntimeError(f"Missing FP64 forward for batch element {batch}")
            _, out, prob, raw = self._pending.popleft()
            self._condition.notify()
            return out, prob, raw

    def close(self):
        # Either model may fail while the other is waiting for data or space.
        with self._condition:
            self._closed = True
            self._condition.notify_all()


def _compute_references(context, compute_reference):
    """Run both CPU models on the same read-only inputs, one in each thread."""
    import torch

    shared = _ForwardBuffer() if context["spec"].get("backward") else None
    if shared is not None:
        # Never add synchronization objects to the saved inputs or the caller's dict.
        context = dict(context, _fp64_forward=shared)

    def run(low_precision):
        started = time.monotonic()
        # Grad mode is thread-local. Keep the original mode in both callbacks.
        try:
            with torch.enable_grad():
                result = compute_reference(context, low_precision=low_precision)
        finally:
            if shared is not None:
                shared.close()
        return result, time.monotonic() - started

    with ThreadPoolExecutor(max_workers=1) as pool:
        high = pool.submit(run, False)
        try:
            low_result, low_s = run(True)
        except CancelledError:
            # Propagate the producer's error. A failing consumer keeps its own exception.
            high.result()
            raise
        high_result, high_s = high.result()
    return {"low": low_result, "high": high_result}, {"low": low_s, "high": high_s}


def run_accuracy_api(api, run_npu, compute_reference, case_dir, save_tensor, write_json):
    import torch

    task = api.task_result
    spec = case_spec(task.case_config)
    folder = case_dir(spec)
    error_file = folder / "error.json"
    if api.device == "npu":
        abort_file = os.getenv("FLASH_ATTN_BATCH_ABORT_FILE")
        if abort_file and Path(abort_file).is_file():
            raise SystemExit(86)
        try:
            return tuple(numeric_outputs(spec, run_npu(spec)).values())
        except Exception as exc:
            if (folder / "inputs.pt").is_file() and not error_file.exists():
                write_json(error_file, dict(stage="npu", traceback=traceback.format_exc()))
            interrupted = "507015" in str(exc) or "aicore" in str(exc).lower()
            if interrupted and abort_file:
                Path(abort_file).touch()
            error = read_case_error(folder)
            if has_partial_forward(folder, error) and (not interrupted or abort_file):
                # ATK can compare the saved CPU tensors before the next NPU case exits.
                try:
                    actual = torch.load(folder / "actual.pt", map_location="cpu", weights_only=True)
                    return tuple(numeric_outputs(spec, forward_outputs(actual)).values())
                except Exception:
                    error["forward_diagnostic_traceback"] = traceback.format_exc()
                    write_json(error_file, error)
            publish_case_result(spec, folder, write_json)
            if interrupted:
                raise SystemExit(86) from exc
            return torch.zeros(1)
    if api.device != "cpu":
        raise RuntimeError(f"Unsupported backend: {api.device}")

    error = read_case_error(folder)
    if error is not None and not has_partial_forward(folder, error):
        return torch.zeros(1)
    started = time.monotonic()
    try:
        phase = "high" if task.is_benchmark_task else "low"
        path = folder / "references.pt"
        times_path = folder / "cpu.json"
        # ATK calls us twice in --single_process mode, in either phase order.
        # run_npu clears both files before each attempt, including CT rounds.
        references, times = {}, {}
        if path.exists():
            references = torch.load(path, map_location="cpu", weights_only=True)
            times = json.loads(times_path.read_text())
        if phase not in references:
            context = torch.load(folder / "inputs.pt", map_location="cpu", weights_only=True)
            if error is not None:
                context["spec"] = context["spec"] | {"backward": False}
            if os.getenv("ATK_PARALLEL_REFERENCE") == "1":
                references, times = _compute_references(context, compute_reference)
            else:
                with torch.enable_grad():
                    references[phase] = compute_reference(context, low_precision=phase == "low")
                times[phase] = time.monotonic() - started
            save_tensor(path, references)
        reference = references[phase]
        # low and high overlap. Sum only the elapsed time of the two ATK calls.
        times["duration_s"] = times.get("duration_s", 0.0) + (time.monotonic() - started)
        write_json(times_path, times)
        return tuple(numeric_outputs(spec, reference).values())
    except Exception:
        if error is None:
            error = dict(stage="cpu", reference_traceback=traceback.format_exc())
        else:
            error["forward_diagnostic_traceback"] = traceback.format_exc()
        write_json(error_file, error)
        publish_case_result(spec, folder, write_json)
        return torch.zeros(1)


def collect_metrics(actual, references, results):
    import torch

    if set(references) != {"high", "low"}:
        raise ValueError("ATK did not run both CPU benchmark phases")
    high, low = references["high"], references["low"]
    if set(actual) != set(high) or set(actual) != set(low):
        raise ValueError("NPU and CPU named output sets differ")
    metrics = {}
    names = numeric_names(actual)
    for result in results:
        item = result.model_dump()
        match = re.fullmatch(r"output_(\d+)\.pt", item.get("filename") or "")
        if not match or type(item.get("result")) is not bool:
            raise ValueError(f"Invalid ATK accuracy record: {item}")
        index = int(match[1])
        if index >= len(names) or names[index] in metrics:
            raise ValueError(f"Unexpected or duplicate ATK output index {index}")
        name = names[index]
        same_shape = actual[name].shape == high[name].shape == low[name].shape
        metric = {"passed": item["result"] and same_shape, "atk": item}
        native_ratios = item.get("new_benchmark_indicate") or {}
        for native, key in (
            ("最大相对误差比例", "max_re_ratio"),
            ("平均相对误差比例", "avg_re_ratio"),
            ("均方根误差比例", "root_mean_squared_ratio"),
        ):
            if native in native_ratios:
                metric[key] = native_ratios[native]
        if not same_shape:
            metric["reason"] = "Named output shapes differ"
        elif name == "lse" and "k_cache" in actual:
            mask = torch.isposinf(high[name])
            if not all(torch.equal(torch.isposinf(x[name]), mask) for x in (actual, low)):
                metric["passed"] = False
                metric["reason"] = "KV-cache LSE +inf positions differ"
        metrics[name] = metric
    if set(metrics) != set(names):
        raise ValueError("ATK report is missing one or more numerical output verdicts")
    for name in actual.keys() - metrics.keys():
        metrics[name] = {"passed": torch.equal(actual[name], high[name]), "exact": True}
    return metrics


def publish_case_result(spec, folder, write_json, results=None):
    import torch

    if not (folder / "inputs.pt").is_file() or (folder / "result.json").is_file():
        return
    metrics, error = {}, None
    try:
        error = read_case_error(folder)
        if results is None and error is None:
            return
        if results is not None and (error is None or has_partial_forward(folder, error)):
            actual = torch.load(folder / "actual.pt", map_location="cpu", weights_only=True)
            refs = torch.load(folder / "references.pt", map_location="cpu", weights_only=True)
            if error is not None:
                actual = forward_outputs(actual)
            metrics = collect_metrics(actual, refs, results)
    except Exception:
        if error is None:
            error = dict(stage="comparison", traceback=traceback.format_exc())
        else:
            error["forward_diagnostic_traceback"] = traceback.format_exc()
    status = (
        "error" if error else "passed" if all(v["passed"] for v in metrics.values()) else "failed"
    )
    api, case_id = spec["api"], spec["id"]
    result = dict(
        api=api,
        id=case_id,
        seed=spec["seed"],
        status=status,
        metrics=metrics,
        error=error,
        reproduce=f"bash atk/sweep/run.sh --api {api} --case-id {case_id}",
        artifact_dir=str(folder),
    )
    for phase in ("npu", "cpu"):
        path = folder / f"{phase}.json"
        if path.is_file():
            result[f"{phase}_duration_s"] = json.loads(path.read_text())["duration_s"]
    write_json(folder / "result.json", result)
    write_json(folder.parents[2] / "results" / f"{api}_{case_id:04d}.json", result)
    # Rechecks retain reports and the initial failure, not 30 extra tensor dumps.
    if (status == "passed" or os.getenv("FLASH_ATTN_CT_ROUND") == "1") and os.getenv(
        "FLASH_ATTN_KEEP_PASS_DATA"
    ) != "1":
        for name in ("inputs.pt", "actual.pt", "references.pt"):
            (folder / name).unlink(missing_ok=True)


def monitor_batch(proc, run_dir, batch, log_path):
    api = batch[0]["api"]
    pending = {spec["id"]: run_dir / "results" / f"{api}_{spec['id']:04d}.json" for spec in batch}
    last_update = time.monotonic()
    while True:
        for case_id, path in list(pending.items()):
            if not path.is_file():
                continue
            result = json.loads(path.read_text())
            del pending[case_id]
            last_update = time.monotonic()
            detail = "" if result["status"] == "passed" else f"; details={path}"
            print(
                f"[{api} {case_id:04d}] {result['status']} "
                f"({len(batch) - len(pending)}/{len(batch)} in batch){detail}",
                flush=True,
            )
        if proc.poll() is not None:
            # The worker can finish publishing between the scan and poll.
            if any(path.is_file() for path in pending.values()):
                continue
            return
        if time.monotonic() - last_update >= 20:
            print(f"[{api}] ATK batch running; log={log_path}", flush=True)
            last_update = time.monotonic()
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
