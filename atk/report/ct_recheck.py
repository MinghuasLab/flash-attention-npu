# Copyright (c) 2026, Minghua Shen.

"""Recheck ATK numerical failures on the worker that owns the NPU."""

import ast
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

ROUNDS = 30


def _read(path):
    return json.loads(path.read_text())


def _read_records(report):
    """Read legacy arrays and wrapped ATK reports without modifying the original."""
    data = _read(report)
    if isinstance(data, dict):
        data = data.get("statistic")
    if not isinstance(data, list):
        raise ValueError("Expected ATK records or an ATK report with a statistic array")
    return data


def _precision_failure(result):
    if result["status"] != "failed" or result.get("error"):
        return False
    failed = [m for m in result["metrics"].values() if not m["passed"]]
    # Exact cache/metadata, shape and infinity-mask checks cannot be waived by CT.
    return bool(failed) and all(
        not m.get("reason")
        and not m.get("exact")
        and m.get("atk", {}).get("result") is False
        and m["atk"].get("new_benchmark_indicate")
        for m in failed
    )


def _validate_rounds(folder, original, records, targets):
    results = [_read(path) for path in (folder / "results").glob("*.json")]
    ids = {r["id"] for r in results}
    if not (
        len(records) == len(results) == len(ids) == ROUNDS
        and ids == {int(r["编号"]) for r in records}
        and all(r["运行结果"] == "SUCCESS" for r in records)
        and len({r["seed"] for r in results}) == ROUNDS
        and original["id"] in ids
    ):
        raise ValueError("Incomplete or duplicated ATK rounds")

    def parameters(spec):
        return {k: v for k, v in spec.items() if k not in ("id", "seed")}

    for r in results:
        if r.get("error") or (r["status"] != "passed" and not _precision_failure(r)):
            raise ValueError(f"Non-numerical failure in round {r['id']}")
        for name, filename in targets.items():
            if r["metrics"][name]["atk"]["filename"] != filename:
                raise ValueError(f"Unexpected ATK file for {name} in round {r['id']}")
        spec = _read(folder / "cases" / original["api"] / f"{r['id']:04d}" / "spec.json")
        if (
            r["api"] != original["api"]
            or (spec["id"], spec["seed"]) != (r["id"], r["seed"])
            or parameters(spec) != parameters(original)
            or (r["id"] == original["id"] and r["seed"] != original["seed"])
        ):
            raise ValueError(f"Unexpected configuration in round {r['id']}")
    return Counter(r["status"] for r in results)


def _select_outputs(records, targets):
    # ATK serializes precision details as Python literals in its JSON report.
    # Keep output_info_list intact: CT looks up the dtype by the original file index.
    filenames = set(targets.values())
    if not filenames or len(filenames) != len(targets):
        raise ValueError("Missing or duplicate ATK target filenames")
    for row in records:
        details = row["精度详情"]
        if isinstance(details, str):
            try:
                details = json.loads(details)
            except json.JSONDecodeError:
                details = ast.literal_eval(details)
        if not isinstance(details, dict):
            raise ValueError(f"Invalid ATK precision details in round {row['编号']}")
        selected = {}
        for node, items in details.items():
            matches = [item for item in items if item["filename"] in filenames]
            if matches:
                selected[node] = matches
        found = [item["filename"] for items in selected.values() for item in items]
        if sorted(found) != sorted(filenames):
            raise ValueError(f"Missing or duplicate ATK output in round {row['编号']}")
        row["精度详情"] = json.dumps(selected, ensure_ascii=False, allow_nan=False)


def _ct_verdict(log, code, outputs):
    # CT can skip invalid records. Require every selected output and all three metrics.
    if code == 1 and "检查完成。总用例: 1, 失败: 1, 通过: 0" in log:
        return "failed"
    sections = re.split(r"输出: (output_\d+)\b", log)
    if (
        code != 0
        or "检查完成。总用例: 1, 失败: 0, 通过: 1" not in log
        or not outputs
        or sorted(sections[1::2]) != sorted(outputs)
    ):
        raise ValueError(f"CT exit={code}, missing or incomplete CT verdict; see ct.log")
    expected = sorted((key, str(ROUNDS)) for key in ("MARE", "MERE", "RMSE"))
    for name, section in zip(sections[1::2], sections[2::2]):
        metrics = re.findall(r"\[PASS\] (MARE|MERE|RMSE)\(.*?N=(\d+)\b", section)
        if sorted(metrics) != expected:
            raise ValueError(f"Missing or incomplete CT metrics for {name}; see ct.log")
    return "passed"


def _run(folder, spec, case, command, env, targets):
    folder.mkdir(parents=True)
    (folder / "input.json").write_text(json.dumps([case]))
    # Reuse both nodes, plugin, device, wheel and flags from the initial batch.
    cmd = command + ["--loop_nums", str(ROUNDS)]
    cmd[cmd.index("-c") + 1] = str(folder / "input.json")
    node_index = cmd.index("-n") + 1
    nodes = Path(cmd[node_index])
    (folder / "nodes.yaml").write_text(nodes.read_text().replace(str(nodes.parent), str(folder)))
    cmd[node_index] = str(folder / "nodes.yaml")
    env = env | {"FLASH_ATTN_RUN_DIR": str(folder), "FLASH_ATTN_CT_ROUND": "1"}
    with (folder / "atk.log").open("w") as log:
        subprocess.run(
            cmd, env=env, cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=7500
        )
    (report,) = (folder / "atk_output").glob("*/report/*reports*.json")
    records = _read_records(report)
    counts = _validate_rounds(folder, spec, records, targets)
    # Freeze the initial failure set across all seeds, including passing rounds.
    # The complete native ATK report remains available for diagnostics.
    _select_outputs(records, targets)
    ct_input = folder / "ct_input.json"
    ct_input.write_text(json.dumps(records, ensure_ascii=False))
    with (folder / "ct.log").open("w") as log:
        ct = subprocess.run(
            ["ct", "dual", "analyze", str(ct_input)],
            env=env,
            cwd=folder,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=600,
        )
    outputs = [Path(filename).stem for filename in targets.values()]
    status = _ct_verdict((folder / "ct.log").read_text(), ct.returncode, outputs)
    return dict(status=status, counts=counts, exit_code=ct.returncode)


def recheck_batch(run_dir, batch, cases, command, env):
    for spec in batch:
        key = f"{spec['api']}_{spec['id']:04d}"
        path = run_dir / "results" / f"{key}.json"
        if not path.exists():
            continue
        result = _read(path)
        if not _precision_failure(result):
            continue
        folder = run_dir / "ct_recheck" / key
        metrics = result["metrics"]
        failed = sorted(name for name, m in metrics.items() if not m["passed"])
        print(
            f"CT recheck {key}: outputs={','.join(failed)}, {ROUNDS} rounds "
            f"on NPU {env['ASCEND_RT_VISIBLE_DEVICES']}",
            flush=True,
        )
        try:
            targets = {name: metrics[name]["atk"]["filename"] for name in failed}
            ct = _run(folder, spec, cases[spec["id"]], command, env, targets)
        except (
            OSError,
            ValueError,
            SyntaxError,
            TypeError,
            KeyError,
            subprocess.SubprocessError,
        ) as exc:
            ct = dict(status="error", message=str(exc))
            result["error"] = dict(stage="ct_recheck", message=str(exc))
        ct.update(rounds=ROUNDS, directory=str(folder), checked_outputs=failed)
        # cases/<api>/<id>/result.json retains the unmodified first verdict.
        result.update(atk_status=result["status"], status=ct["status"], ct_recheck=ct)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        temporary.replace(path)
        print(f"CT recheck {key}: {ct}", flush=True)
