# Copyright (c) 2026, Minghua Shen.

"""ATK public execution and comparison plugins (NPU first, CPU second)."""

import json
import os
import time
import traceback

import torch

from atk.configs.results_config import AccuracyConfig
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.post_process import ACCURACY_REGISTRY
from atk.tasks.post_process.base_compare import BaseAccuracyCompare

from execution import case_dir, run_npu, save_tensor, write_json
from reference import compute_reference, dual_metrics
from specs import ACCURACY, API_TYPE


def get_spec(case_config):
    return json.loads(next(x.range_values for x in case_config.inputs if x.name == "case_spec"))


@register(API_TYPE)
class FlashApi(BaseApi):
    def __call__(self, input_data, with_output=False):
        spec = get_spec(self.task_result.case_config)
        folder = case_dir(spec)
        if self.device == "npu":
            try:
                output = run_npu(spec)
            except Exception as exc:
                # ATK's serial runner otherwise aborts its entire batch when
                # an operator raises. The comparator marks this case as error,
                # never passed, and the original traceback stays in error.json.
                if "507015" in str(exc) or "aicore" in str(exc).lower():
                    # The stream is poisoned after an AICore fault. A fresh
                    # process is required before any subsequent case can run.
                    raise SystemExit(86) from exc
                output = torch.zeros(1)
        elif self.device == "cpu":
            if (folder / "error.json").exists() and not (folder / "actual.pt").exists():
                return torch.zeros(1)
            started = time.monotonic()
            try:
                context = torch.load(folder / "inputs.pt", map_location="cpu", weights_only=True)
                with torch.enable_grad():
                    high = compute_reference(context)
                    low = compute_reference(context, low_precision=True)
                save_tensor(folder / "references.pt", dict(high=high, low=low))
                write_json(folder / "cpu.json", dict(duration_s=time.monotonic() - started))
                output = high["out"]
            except Exception:
                error_file = folder / "error.json"
                error = (
                    json.loads(error_file.read_text()) if error_file.exists() else dict(stage="cpu")
                )
                error["reference_traceback"] = traceback.format_exc()
                write_json(error_file, error)
                output = torch.zeros(1)
        else:
            raise RuntimeError(f"Unsupported backend: {self.device}")
        return output if with_output else None


@ACCURACY_REGISTRY.register(ACCURACY)
class FlashCompare(BaseAccuracyCompare):
    def compute_accuracy_result(self, local_output, remote_output, data_file):
        raise NotImplementedError("The case comparator keeps named outputs and their shapes")

    def precision_compare_for_case(self, main_node, remote_node, is_npu=False, device_id=0):
        spec = get_spec(self.case_config)
        folder = case_dir(spec)
        metrics, error = {}, None
        status = "passed"
        try:
            if (folder / "error.json").exists():
                error = json.loads((folder / "error.json").read_text())
                status = "error"
            if (folder / "actual.pt").exists() and (folder / "references.pt").exists():
                actual = torch.load(folder / "actual.pt", map_location="cpu", weights_only=True)
                refs = torch.load(folder / "references.pt", map_location="cpu", weights_only=True)
                if not set(actual) <= set(refs["high"]) or not set(actual) <= set(refs["low"]):
                    raise AssertionError("Named output sets differ")
                if not error and (
                    set(actual) != set(refs["high"]) or set(actual) != set(refs["low"])
                ):
                    raise AssertionError("Missing named outputs")
                for name in actual:
                    values = [actual[name], refs["high"][name], refs["low"][name]]
                    if (
                        spec["api"] == "varlen"
                        and spec.get("seqused_q") is not None
                        and name in ("out", "lse")
                    ):
                        # Values outside seqused_q are not defined by the API.
                        used = torch.cat(
                            [
                                torch.arange(n) < u
                                for n, u in zip(spec["q_lengths"], spec["seqused_q"])
                            ]
                        )
                        values = [x[:, used] if name == "lse" else x[used] for x in values]
                    metrics[name] = dual_metrics(
                        *values,
                        softcap=spec["softcap"],
                        exact=name.endswith("_cache"),
                        backward=name in ("dq", "dk", "dv"),
                    )
                if not error:
                    status = "passed" if all(x["passed"] for x in metrics.values()) else "failed"
            elif not error:
                raise FileNotFoundError("Missing actual/reference artifacts")
        except Exception:
            status = "error"
            error = dict(stage="comparison", traceback=traceback.format_exc())
        result = dict(
            api=spec["api"],
            id=spec["id"],
            seed=spec["seed"],
            status=status,
            metrics=metrics,
            error=error,
            reproduce=f"bash atk/sweep/run.sh --api {spec['api']} --case-id {spec['id']}",
            artifact_dir=str(folder),
        )
        for phase in ("npu", "cpu"):
            p = folder / f"{phase}.json"
            if p.exists():
                result[f"{phase}_duration_s"] = json.loads(p.read_text())["duration_s"]
        write_json(folder / "result.json", result)
        run_dir = folder.parents[2]
        write_json(run_dir / "results" / f"{spec['api']}_{spec['id']:04d}.json", result)
        # Keep complete input/output tensors for every failure. Seeds and specs
        # suffice to reproduce passing cases, without retaining hundreds of GB.
        if status == "passed" and os.environ.get("FLASH_ATTN_KEEP_PASS_DATA") != "1":
            for name in ("inputs.pt", "actual.pt", "references.pt"):
                (folder / name).unlink(missing_ok=True)
        if metrics:
            results = [
                AccuracyConfig(
                    filename=name,
                    result=m["passed"],
                    max_abs_diff=m.get("max_error"),
                    error_info=None if m["passed"] else json.dumps(m),
                )
                for name, m in metrics.items()
            ]
            if status == "error":
                results.append(
                    AccuracyConfig(filename="execution", result=False, error_info=json.dumps(error))
                )
            return results
        return [AccuracyConfig(filename="case", result=False, error_info=json.dumps(error))]
