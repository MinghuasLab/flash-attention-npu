# Copyright (c) 2026, Minghua Shen.

"""Offline tests for weekly discovery and promotion. No Docker daemon required."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from ci import resolve_ci_image as resolver


class DiscoveryTest(unittest.TestCase):
    def test_metadata_timeout_retries(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b"ok"
        with (
            patch.object(resolver, "urlopen", side_effect=[TimeoutError(), response]),
            patch.object(resolver.time, "sleep"),
        ):
            self.assertEqual(resolver.fetch(resolver.CPU_INDEX)[0], b"ok")

    def test_tag_pages_and_platform(self):
        tag = "9.3.0_20261210144800-950-openeuler24.03-py3.12"
        index = b'{"manifests":[{"platform":{"os":"linux","architecture":"amd64"}}]}'
        digest = "sha256:" + hashlib.sha256(index).hexdigest()
        pages = [
            (b'{"token":"anonymous"}', {}),
            (
                json.dumps({"tags": [tag.replace("1210", "1203"), "", "latest"]}),
                {"Link": '<?last=x>; rel="next"'},
            ),
            (
                json.dumps(
                    {
                        "tags": [
                            tag,
                            tag.replace("1210", "1310"),
                            tag + "-test",
                            tag.replace("950", "910b"),
                            tag.replace("9.3.0", "10.0.0"),
                        ]
                    }
                ),
                {},
            ),
            (index, {"Docker-Content-Digest": digest}),
        ]
        with patch.object(resolver, "fetch", side_effect=pages):
            image = resolver.cann_image("950", "amd64")
            self.assertEqual(image["tag"], tag)
            self.assertTrue(image["base"].endswith("@" + digest))
        with patch.object(resolver, "fetch", side_effect=pages), self.assertRaises(ValueError):
            resolver.cann_image("950", "arm64")
        pages[-1] = (index, {"Docker-Content-Digest": "sha256:bad"})
        with patch.object(resolver, "fetch", side_effect=pages), self.assertRaises(ValueError):
            resolver.cann_image("950", "amd64")

    def test_sort_by_numeric_version_then_build_date(self):
        tag = "9.10.0_20261210144800-910b-openeuler24.03-py3.12"
        older = tag.replace("9.10.0", "9.9.9")
        self.assertEqual(
            resolver.latest_tag([older, tag, tag.replace("1210", "1209")], "910b"), tag
        )
        with self.assertRaises(ValueError):
            resolver.latest_tag([tag.replace("9.10.0", "9.2.3"), tag.replace("910b", "a3")], "910b")

    def test_match_wheels(self):
        suffix = "-cp312-cp312-manylinux_2_28_aarch64.whl"
        filename = "torch_npu-2.12.0.post3" + suffix
        sha = "a" * 64
        release = {
            "info": {"version": "2.12.0.post3", "requires_dist": ["torch==2.12.0.*"]},
            "urls": [
                {
                    "filename": filename,
                    "url": "https://files.pythonhosted.org/packages/" + filename,
                    "digests": {"sha256": sha},
                    "yanked": False,
                }
            ],
        }
        url = "https://download.pytorch.org/whl/cpu/torch-2.12.0%2Bcpu" + suffix + "#sha256=" + sha
        index = f'<a href="{url}"></a>'
        self.assertEqual(resolver.wheel_pair(release, index, "aarch64")["torch_url"], url)
        with self.assertRaises(ValueError):
            resolver.wheel_pair(release, index, "x86_64")
        with self.assertRaises(ValueError):
            resolver.wheel_pair(release, index.replace("2.12", "2.14"), "aarch64")
        release["urls"][0]["yanked"] = True
        with self.assertRaises(ValueError):
            resolver.wheel_pair(release, index, "aarch64")


# A tag is a file containing an image ID. All Docker commands not explicitly
# expected by this test fail, including attempts to delete another job's image.
DOCKER = r"""#!/bin/bash
set -eu
case "$1 $2" in
    "image inspect")
        if [[ $4 == *Labels* ]]; then
            cat labels
        else
            cat "$5"
        fi ;;
    "info --format") echo "$PWD" ;;
    "build --pull=false")
        [[ $4 == "$CI_DOCKER_IMAGE-candidate-test" ]]
        [[ $FAIL != build ]]
        echo candidate-id > "$4"
        for arg in "$@"; do
            if [[ $arg == fa.ci.inputs=* ]]; then
                printf '{"fa.ci.inputs":"%s"}' "${arg#*=}" > new-labels
            fi
        done ;;
    "run --rm") [[ $FAIL != atk && " $* " == *" candidate-id "* ]] ;;
    "tag "*)
        if [[ $3 == "$CI_DOCKER_IMAGE-previous" ]]; then
            [[ $FAIL != backup ]]
        else
            [[ $3 == "$CI_DOCKER_IMAGE" && -f "$CI_DOCKER_IMAGE-previous" ]]
        fi
        echo "$2" > "$3" ;;
    "image rm")
        [[ $3 == "$CI_DOCKER_IMAGE-candidate-test" ]]
        rm -f "$3" ;;
    *) exit 2 ;;
esac
"""

VALIDATE = r"""
set -eu
[[ $CI_DOCKER_IMAGE == candidate-id && $CI_MODE == full && $GOLDEN_CACHE_MODE == off ]]
[[ $FAIL != test ]]
if [[ $FAIL == race ]]; then echo concurrent > "$LIVE"; fi
printf 'v3_group 10 0 1\nv4_group 2 0 0\nTOTAL 12 0 1\n' > "$CI_TEST_LOG_DIR_HOST/summary.txt"
if [[ $FAIL == skipped ]]; then echo 'v2_group 0 0 2' >> "$CI_TEST_LOG_DIR_HOST/summary.txt"; fi
"""


class UpdateTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        ci = self.root / "ci"
        ci.mkdir()
        shutil.copy(Path(__file__).with_name("update_ci_image.sh"), ci)
        (ci / "Dockerfile.weekly").touch()
        (ci / "run_ci_container.sh").write_text(VALIDATE)
        shutil.copy(resolver.__file__, ci / "discovery.py")
        (ci / "resolve_ci_image.py").write_text(
            """import discovery
discovery.resolve = lambda chip: {"base":"base","tag":"9.3.0_20261210144800",
    "torch":"2.14.0","torch_npu":"2.14.0","torch_url":"u","npu_url":"v"}
discovery.main()
"""
        )
        for name, script in {
            "docker": DOCKER,
            "df": "#!/bin/bash\nif [[ $FAIL == space ]]; then echo disk 1 1 10; else echo disk 1 1 999999999; fi",
            "uname": '#!/bin/bash\necho "$CPU"',
        }.items():
            (self.root / name).write_text(script)
            (self.root / name).chmod(0o755)
        self.live = self.root / "fa-npu-ci:950-cann9.1-torch2.9"
        self.live.write_text("old")
        (self.root / "labels").write_text("{}")

    def update(self, mode="update", fail="", cpu="x86_64"):
        result = subprocess.run(
            ["bash", "ci/update_ci_image.sh", mode],
            cwd=self.root,
            env=dict(
                os.environ,
                PATH=f"{self.root}:{os.environ['PATH']}",
                CPU=cpu,
                FAIL=fail,
                LIVE=self.live.name,
                CI_DOCKER_IMAGE=self.live.name,
                CI_CONTAINER_SCOPE="test",
                CI_TEST_LOG_DIR_HOST=str(self.root),
                GITHUB_STEP_SUMMARY="",
            ),
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode == 0, not fail, result.stdout + result.stderr)
        self.assertFalse(list(self.root.glob("*-candidate-test")))

    def test_promote_skip_and_rollback(self):
        self.update()
        self.assertEqual(self.live.read_text().strip(), "candidate-id")
        (self.root / "new-labels").replace(self.root / "labels")
        self.update()
        self.assertFalse((self.root / "new-labels").exists())
        self.update("rollback")
        self.assertEqual(self.live.read_text().strip(), "old")

    def test_failures_never_promote(self):
        self.update("validate")
        self.assertEqual(self.live.read_text(), "old")
        for failure in ("space", "build", "atk", "test", "backup"):
            with self.subTest(failure=failure):
                self.update(fail=failure)
                self.assertEqual(self.live.read_text(), "old")
        self.update(fail="race")
        self.assertEqual(self.live.read_text().strip(), "concurrent")

    def test_reject_downgrades(self):
        for key, newer in (
            ("cann", "9.3.0_20261211120000"),
            ("torch", "2.15.0"),
            ("torch_npu", "2.14.0.post1"),
        ):
            with self.subTest(key=key):
                (self.root / "labels").write_text(json.dumps({"fa.ci." + key: newer}))
                self.update(fail="downgrade")
                self.assertEqual(self.live.read_text(), "old")
                self.assertFalse((self.root / "new-labels").exists())

    def test_910_needs_fa2_passes(self):
        self.live = self.root / "fa-npu-ci:910b-cann9.1-torch2.9"
        self.live.write_text("old")
        self.update(cpu="aarch64", fail="skipped")
        self.assertEqual(self.live.read_text(), "old")
