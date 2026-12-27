#!/usr/bin/env python3
# Copyright (c) 2026, Minghua Shen.

"""Consolidate ATK per-batch reports and named-output verdicts."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shlex

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

from run import summarize
from specs import VERSION


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    environment = json.loads((root / "environment.json").read_text())
    specs = json.loads((root / "selection.json").read_text())
    summary = summarize(root, specs)
    rows = []
    for spec in specs:
        device = environment.get("case_devices", {}).get(
            f"{spec['api']}_{spec['id']:04d}", environment["device"]
        )
        replay_options = f"--device {device} --repo {shlex.quote(environment['repo'])}"
        path = root / "results" / f"{spec['api']}_{spec['id']:04d}.json"
        r = json.loads(path.read_text()) if path.exists() else dict(status="not_executed")
        failed = [name for name, m in r.get("metrics", {}).items() if not m["passed"]]
        error = r.get("error") or {}
        trace = error.get("traceback", error.get("reference_traceback", ""))
        # Keep the complete traceback in the case artifact; report a useful
        # exception line rather than the final C++ stack-frame address.
        cause = next(
            (
                line
                for line in trace.splitlines()
                if line.startswith(
                    ("RuntimeError:", "AssertionError:", "ValueError:", "FileNotFoundError:")
                )
            ),
            "",
        )
        row = dict(
            api=spec["api"],
            case_id=spec["id"],
            dtype=spec["dtype"],
            mode=spec["mode"],
            status=r["status"],
            atk_status=r.get("atk_status", r["status"]),
            ct_status=r.get("ct_recheck", {}).get("status", ""),
            ct_rounds=r.get("ct_recheck", {}).get("rounds", ""),
            ct_checked_outputs=",".join(r.get("ct_recheck", {}).get("checked_outputs", [])),
            ct_directory=r.get("ct_recheck", {}).get("directory", ""),
            failed_outputs=",".join(failed),
            error_stage=error.get("stage", ""),
            error_message=cause or error.get("message", ""),
            npu_duration_s=r.get("npu_duration_s"),
            cpu_duration_s=r.get("cpu_duration_s"),
            reproduce=f"bash atk/sweep/run.sh --api {spec['api']} --case-id {spec['id']} {replay_options}",
            artifact=str(root / "cases" / spec["api"] / f"{spec['id']:04d}"),
            parameters=json.dumps(spec, ensure_ascii=False),
            metrics=json.dumps(r.get("metrics", {}), ensure_ascii=False),
        )
        # Flat parameter columns make Excel filtering useful without opening
        # the full JSON configuration for every failed case.
        for name in (
            "seed",
            "batch",
            "heads",
            "kv_heads",
            "dim",
            "sq",
            "sk",
            "max_q",
            "max_k",
            "layout",
            "paged",
            "page_size",
            "backward",
            "dropout_p",
            "softmax_scale",
            "softcap",
            "causal",
            "alibi",
            "deterministic",
            "return_aux",
            "cache_kind",
            "append",
            "new_length",
            "metadata",
            "num_splits",
            "distribution",
        ):
            row[name] = spec[name]
        row["window_size"] = str(spec["window"])
        row["q_lengths"] = str(spec["q_lengths"])
        row["k_lengths"] = str(spec["k_lengths"])
        rows.append(row)
    with (root / "results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root / "results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    wb = Workbook()
    sheet = wb.active
    sheet.title = "Summary"
    sheet.append(["interface", "expected", "passed", "failed", "error", "not_executed"])
    for api, counts in summary["interfaces"].items():
        sheet.append([api, sum(counts.values()), *counts.values()])
    sheet.append(["TOTAL", len(specs), *summary["totals"].values()])
    for title, values in (
        ("All cases", rows),
        ("Failures", [r for r in rows if r["status"] != "passed"]),
    ):
        sheet = wb.create_sheet(title)
        sheet.append(list(rows[0]))
        for row in values:
            sheet.append(list(row.values()))
        sheet.auto_filter.ref = sheet.dimensions
        sheet.freeze_panes = "A2"
    for sheet in wb:
        sheet.freeze_panes = "A2"
        for cell in sheet[1]:
            cell.font = Font(color="FFFFFF", bold=True)
            cell.fill = PatternFill("solid", fgColor="24476B")
        for col in sheet.columns:
            sheet.column_dimensions[col[0].column_letter].width = min(
                65, max(14, len(str(col[0].value)) + 2)
            )
    wb.save(root / "report.xlsx")
    groups = Counter(
        (r["api"], r["error_message"] or r["failed_outputs"])
        for r in rows
        if r["status"] != "passed"
    )
    lines = [
        f"# ATK {VERSION} 执行结果",
        "",
        "每接口的合法配置来自冻结清单；失败后没有更换参数。",
        "",
        "| 接口 | 通过 | 数值失败 | 执行错误 | 未执行 |",
        "|---|---:|---:|---:|---:|",
    ]
    for api, counts in summary["interfaces"].items():
        lines.append(
            f"| {api} | {counts['passed']} | {counts['failed']} | {counts['error']} | {counts['not_executed']} |"
        )
    rechecks = Counter(r["ct_status"] for r in rows if r["ct_status"])
    if rechecks:
        lines += [
            "",
            f"CT 复检共 {sum(rechecks.values())} 例，通过 {rechecks['passed']} 例，"
            f"失败 {rechecks['failed']} 例，执行错误 {rechecks['error']} 例。",
            "ATK 初判结果保留在 atk_status 和 failed_outputs。CT 只复检初判失败的输出，ct_status 记录复检结论。",
        ]
    lines += [
        "",
        "ATK 原生分批 Excel/JSON 报告在 `atk_output/*/report/`。汇总表为 `report.xlsx`，逐例参数和判据在 `results.csv` / `results.json`。",
        "",
        "执行异常作为 ATK 精度不通过项返回，以便 ATK 继续后续用例；本汇总单独列为 error。ATK 的 task success 表示任务流程完成，不表示数值全部通过。",
        "",
        "## 失败分组",
        "",
        "| 接口 | 阶段或未通过项 | 数量 |",
        "|---|---|---:|",
    ]
    for (api, group), count in groups.most_common():
        lines.append(f"| {api} | {group.replace(chr(10), ' ').replace('|', '/')} | {count} |")
    lines += [
        "",
        "每条失败的 `cases/<接口>/<ID>/` 中保存了参数、输入、已取得的输出、参考结果或完整异常。",
        "复现示例：`bash atk/sweep/run.sh --repo /path/to/flash-attention-npu --device 0 --api fixed --case-id 22`。",
        "",
    ]
    (root / "REPORT.md").write_text("\n".join(lines))
    print(json.dumps(summary, indent=2))
    print(root / "report.xlsx")


if __name__ == "__main__":
    main()
