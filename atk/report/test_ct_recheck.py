# Copyright (c) 2026, Minghua Shen.

"""CPU-only checks for the Nightly ATK -> CT decision."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ct_recheck as ct


def ratio_failure():
    return {
        "passed": False,
        "atk": {
            "result": False,
            "filename": "output_0.pt",
            "new_benchmark_indicate": {"最大相对误差比例": 3.0},
        },
    }


def ct_log(n=30):
    return (
        "输出: output_0\n"
        + "".join(
            f"[PASS] {metric}(ratio) | N={n} | Median=0.2\n" for metric in ("MARE", "MERE", "RMSE")
        )
        + "检查完成。总用例: 1, 失败: 0, 通过: 1"
    )


class TestRecheck(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.setup_trial("default")

    def setup_trial(self, name):
        self.root = self.base / name
        (self.root / "results").mkdir(parents=True)
        self.path = self.root / "results" / "fixed_0005.json"
        self.spec = dict(api="fixed", id=5, seed=123, dtype="fp16")
        self.result = dict(status="failed", metrics={"out": ratio_failure()})
        self.env = {"ASCEND_RT_VISIBLE_DEVICES": "3", "ATK_WHEEL_SITE": "/wheel"}
        nodes = self.root / "nodes.yaml"
        nodes.write_text(f"output_path: {self.root}")
        self.command = ["atk", "task", "-c", "batch.json", "-n", str(nodes)]

    def run_batch(self):
        self.path.write_text(json.dumps(self.result))
        ct.recheck_batch(self.root, [self.spec], {5: self.spec}, self.command, self.env)
        return json.loads(self.path.read_text())

    @patch.object(ct, "_run")
    def test_only_precision_failures_are_eligible(self, run):
        for status in ("passed", "error", "not_executed"):
            self.result = dict(status=status)
            self.assertEqual(self.run_batch(), self.result)
        for extra in (dict(exact=True), dict(reason="Named output shapes differ"), dict(atk={})):
            self.result = dict(status="failed", metrics={"out": ratio_failure() | extra})
            self.assertEqual(self.run_batch(), self.result)
        run.assert_not_called()

    def fake_atk(self, cmd, env, cwd, **kwargs):
        self.assertEqual(cmd[-2:], ["--loop_nums", "30"])
        self.assertEqual(env["ASCEND_RT_VISIBLE_DEVICES"], "3")
        self.assertEqual(env["ATK_WHEEL_SITE"], "/wheel")
        self.assertEqual(env["FLASH_ATTN_RUN_DIR"], str(cwd))
        self.assertIn(str(cwd), Path(cmd[cmd.index("-n") + 1]).read_text())
        self.assertEqual(json.loads(Path(cmd[cmd.index("-c") + 1]).read_text()), [self.spec])
        report = cwd / "atk_output/test/report"
        report.mkdir(parents=True)
        (cwd / "results").mkdir()
        rows = []
        for i in range(5, 35):
            spec = self.spec | dict(id=i, seed=118 + i)
            folder = cwd / "cases/fixed" / f"{i:04d}"
            folder.mkdir(parents=True)
            (folder / "spec.json").write_text(json.dumps(spec))
            result = spec | (self.result if i == 5 else dict(status="passed"))
            (cwd / "results" / f"fixed_{i:04d}.json").write_text(json.dumps(result))
            rows.append({"编号": i, "运行结果": "SUCCESS"})
        (report / "input_reports_0.json").write_text(json.dumps(rows))

    def test_ct_decision_and_incomplete_output(self):
        for code, log, status in (
            (0, ct_log(), "passed"),
            (1, "检查完成。总用例: 1, 失败: 1, 通过: 0", "failed"),
            (0, ct_log(29), "error"),
            (0, "", "error"),
            (2, ct_log(), "error"),
        ):
            with self.subTest(code=code, status=status):
                self.setup_trial(f"trial-{code}-{status}-{len(log)}")

                def fake(cmd, **kwargs):
                    if cmd[0] == "atk":
                        return self.fake_atk(cmd, **kwargs)
                    self.assertEqual(cmd[:3], ["ct", "dual", "analyze"])
                    kwargs["stdout"].write(log)
                    return subprocess.CompletedProcess(cmd, code)

                with patch.object(ct.subprocess, "run", side_effect=fake):
                    result = self.run_batch()
                self.assertEqual(result["atk_status"], "failed")
                self.assertEqual(result["status"], status)
                self.assertEqual(result["metrics"], self.result["metrics"])

    def test_every_output_needs_complete_metrics(self):
        log = ct_log().replace("输出: output_0", "输出: output_0\n输出: output_1")
        log += ct_log().split("\n", 1)[1]
        with self.assertRaises(ValueError):
            ct._ct_verdict(log, 0, ["output_0", "output_1"])

    def test_no_ct_on_invalid_rounds(self):
        for field, value in (("seed", 123), ("dtype", "bf16"), ("status", "error")):

            def corrupt(cmd, **kwargs):
                self.fake_atk(cmd, **kwargs)
                path = kwargs["cwd"] / (
                    "cases/fixed/0006/spec.json" if field == "dtype" else "results/fixed_0006.json"
                )
                path.write_text(json.dumps(json.loads(path.read_text()) | {field: value}))

            with (
                self.subTest(field=field),
                patch.object(ct.subprocess, "run", side_effect=corrupt) as run,
            ):
                self.setup_trial(field)
                self.assertEqual(self.run_batch()["status"], "error")
                self.assertEqual(run.call_count, 1)

    def test_missing_tool_cannot_turn_red_green(self):
        with patch.object(ct.subprocess, "run", side_effect=FileNotFoundError("atk")):
            result = self.run_batch()
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error"]["stage"], "ct_recheck")
