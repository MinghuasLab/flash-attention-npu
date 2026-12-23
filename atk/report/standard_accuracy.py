# Copyright (c) 2026, Minghua Shen.

"""Run ATK's standard comparison and retain named sweep verdicts."""

import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import traceback

STANDARD_NAME = "cv_fused_double_benchmark"
ACCURACY = {
    STANDARD_NAME: {
        "max_re_ratio": 2.0,
        "avg_re_ratio": 1.2,
        "root_mean_squared_ratio": 1.2,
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


def valid_outputs(spec, outputs):
    import torch

    values = {name: outputs[name] for name in numeric_names(outputs)}
    if spec["api"] in ("varlen", "scheduler") and spec.get("seqused_q") is not None:
        used = torch.cat(
            [torch.arange(n) < u for n, u in zip(spec["q_lengths"], spec["seqused_q"])]
        )
        for name in ("out", "lse"):
            if name in values:
                tensor = values[name]
                if name == "lse":
                    if tensor.ndim == 3:
                        tensor = tensor.transpose(0, 1).flatten(1)
                    values[name] = tensor[:, used]
                else:
                    values[name] = tensor.reshape(-1, *tensor.shape[-2:])[used]
    return values


def finite_domain(name, actual, high, low):
    """Separate signed Inf/NaN agreement from finite numerical ratios."""
    finite = actual.isfinite() & high.isfinite() & low.isfinite()
    same_high = (actual == high) | (actual.isnan() & high.isnan())
    same_low = (actual == low) | (actual.isnan() & low.isnan())
    # LSE sentinels are structural. A NaN in just one reference is also
    # a failure, even when the remaining two tensors happen to be identical.
    strict = (name == "lse") | actual.isnan() | high.isnan() | low.isnan()
    strict |= high.isinf() & low.isinf()
    # Only the stored FP16/BF16 result may cross an overflow boundary.
    # An incorrect Benchmark infinity cannot hide behind a matching Golden.
    match = same_low & (~strict | same_high)
    return finite, int((~finite & ~match).sum())


def numeric_outputs(spec, outputs, domains=None):
    values = valid_outputs(spec, outputs)
    for name, value in values.items():
        mask = (domains or {}).get(name)
        if mask is None:
            mask = value.isfinite()
        if not mask.all() or not value.numel():
            # A fully special tensor has only a structural verdict. Give ATK
            # a neutral scalar and always check the original tensors below.
            values[name] = value[mask] if mask.any() else value.new_zeros(1)
    return values


def _special_domains(spec, actual, folder, compute_reference, save_tensor, write_json):
    """Freeze one common selection before ATK serializes the three outputs.

    Ordinary cases and matching LSE sentinels retain independent CPU phases.
    Near FP16 overflow, the references can disagree on which rows overflow.
    Compute them once here and let the CPU phases reuse the saved pair.
    """
    import torch

    path = folder / "finite_masks.pt"
    path.unlink(missing_ok=True)
    values = valid_outputs(spec, actual)
    # Dropout amplification can overflow only the FP64 result on FP16 store.
    # A finite device tensor alone cannot determine the common domain then.
    amplified = spec.get("dtype") == "fp16" and spec.get("dropout_p", 0) > 0
    if not amplified and all(x.isfinite().all() for name, x in values.items() if name != "lse"):
        return None
    context = torch.load(folder / "inputs.pt", map_location="cpu", weights_only=True)
    if amplified and spec.get("arch", 910) == 910 and "FA_ATK_VECTOR_DEVICE" not in os.environ:
        # Run only elementary vector operations on this worker's current card.
        # Keep standalone CPU reference calls and the FP64 oracle device-free.
        if hasattr(torch, "npu") and torch.npu.is_initialized():
            context["spec"] = dict(
                context["spec"], vector_device=f"npu:{torch.npu.current_device()}"
            )
    references, times = {}, {}
    with torch.enable_grad():
        for phase in ("high", "low"):
            started = time.monotonic()
            references[phase] = compute_reference(context, low_precision=phase == "low")
            times[phase] = time.monotonic() - started
    high, low = (valid_outputs(spec, references[n]) for n in ("high", "low"))
    masks = {n: finite_domain(n, x, high[n], low[n])[0] for n, x in values.items()}
    save_tensor(path, masks)
    save_tensor(folder / "references.pt", references)
    write_json(folder / "cpu.json", times)
    return masks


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
            actual = run_npu(spec)
            domains = _special_domains(
                spec, actual, folder, compute_reference, save_tensor, write_json
            )
            return tuple(numeric_outputs(spec, actual, domains).values())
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
        mask_path = folder / "finite_masks.pt"
        references = (
            torch.load(path, map_location="cpu", weights_only=True) if path.exists() else {}
        )
        times_path = folder / "cpu.json"
        times = json.loads(times_path.read_text()) if times_path.exists() else {}
        domains = None
        if phase in references and mask_path.exists():
            domains = torch.load(mask_path, map_location="cpu", weights_only=True)
            reference = references[phase]
        else:
            context = torch.load(folder / "inputs.pt", map_location="cpu", weights_only=True)
            if error is not None:
                context["spec"] = context["spec"] | {"backward": False}
            with torch.enable_grad():
                reference = compute_reference(context, low_precision=phase == "low")
            references[phase] = reference
            save_tensor(path, references)
            times[phase] = time.monotonic() - started
        times["duration_s"] = sum(times[n] for n in ("high", "low") if n in times)
        write_json(times_path, times)
        return tuple(numeric_outputs(spec, reference, domains).values())
    except Exception:
        if error is None:
            error = dict(stage="cpu", reference_traceback=traceback.format_exc())
        else:
            error["forward_diagnostic_traceback"] = traceback.format_exc()
        write_json(error_file, error)
        publish_case_result(spec, folder, write_json)
        return torch.zeros(1)


def collect_metrics(actual, references, results, spec=None):
    import torch

    if set(references) != {"high", "low"}:
        raise ValueError("ATK did not run both CPU benchmark phases")
    high, low = references["high"], references["low"]
    if set(actual) != set(high) or set(actual) != set(low):
        raise ValueError("NPU and CPU named output sets differ")
    metrics = {}
    names = numeric_names(actual)
    live = [valid_outputs(spec, x) if spec else x for x in (actual, high, low)]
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
        else:
            finite, invalid = finite_domain(name, *(x[name] for x in live))
            metric.update(finite_count=int(finite.sum()), special_failures=invalid)
            if invalid:
                metric.update(passed=False, reason="Inf/NaN positions or signs differ")
        metrics[name] = metric
    if set(metrics) != set(names):
        raise ValueError("ATK report is missing one or more numerical output verdicts")
    for name in actual.keys() - metrics.keys():
        metrics[name] = {
            "passed": all(torch.equal(actual[name], ref[name]) for ref in (high, low)),
            "exact": True,
        }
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
            metrics = collect_metrics(actual, refs, results, spec)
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
    if status == "passed" and os.getenv("FLASH_ATTN_KEEP_PASS_DATA") != "1":
        for name in ("inputs.pt", "actual.pt", "references.pt", "finite_masks.pt"):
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
