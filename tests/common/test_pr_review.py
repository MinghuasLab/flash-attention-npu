# Copyright (c) 2026, Minghua Shen.

"""Offline tests for the trusted PR review workflow and NPU CI admission."""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from ci import pr_review as review


REPO = "example/project"
HEAD, BASE, NEW_BASE = "a" * 40, "b" * 40, "c" * 40
SNAPSHOT = {"repository": REPO, "number": 7, "head_sha": HEAD, "base_sha": BASE, "base_ref": "main"}
EARLY, NOW, LATE = (f"2026-01-01T00:00:0{i}Z" for i in range(3))
DIFF = """diff --git a/window.py b/window.py
--- a/window.py
+++ b/window.py
@@ -1,2 +1,2 @@
 def span(left, right):
-    return left, right
+    return left, left
"""


def finding(path="window.py", line=2, body="The right bound uses left."):
    return dict(category="review", path=path, line=line, side="RIGHT", severity="high", body=body)


def report(*items, security="allow", copyright="allow", required=True):
    def audit(decision, note):
        if not required:
            return dict(status="skipped", recommendation=None, rationale=None, evidence=[])
        evidence = []
        if decision == "deny":
            evidence.append(dict(path="window.py", line=2, note=note))
        return dict(
            status="completed", recommendation=decision, rationale="Checked", evidence=evidence
        )

    return {
        "schema_version": 2,
        "pr": SNAPSHOT.copy(),
        "audit_required": required,
        "security_audit": dict(
            audit(security, "Unverified input"), entry_bypass_found=False, residual_risks=[]
        ),
        "copyright_audit": audit(copyright, "Missing header"),
        "review": {"inline_comments": list(items), "cross_cutting": []},
    }


def followup(*, matches=(), fixed=(), duplicates=()):
    return dict(matches=list(matches), fixed=list(fixed), duplicates=list(duplicates))


class ReviewResultTests(unittest.TestCase):
    def test_accepts_progress_around_one_result(self):
        answer = {"fixed": [1], "note": 'See [README] and {"key": "value"}'}
        payload = json.dumps(answer)
        for text in (
            f"\ufeffReading diff...\n{payload}",
            f"[INFO] [1/2] Reading [README.md](README.md)\n{payload}[done]",
            f"Checking {{path}}\n```json\n{payload}\n```",
        ):
            with self.subTest(text=text):
                self.assertEqual(review.parse_answer(text), answer)

    def test_rejects_ambiguous_or_malformed_results(self):
        for text in (
            "",
            "no result",
            "{} {}",
            "[INFO] {} [done] {}",
            "[{}]",
            "[] {}",
            "{} [1]",
            '[INFO] {"n":1,"n":2}',
            '{"n":NaN}',
            '{"x":{}',
            '[broken {"fixed":[]}]',
            '{} {"unfinished":',
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                review.parse_answer(text)

    def test_rejects_wrong_snapshot_and_inconsistent_audits(self):
        for key, value in (
            ("number", 8),
            ("head_sha", BASE),
            ("base_sha", NEW_BASE),
            ("base_ref", "dev"),
        ):
            result = report()
            result["pr"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                review.validate_result(result, SNAPSHOT, True, DIFF)
        for field, change in (
            ("security_audit", {"entry_bypass_found": True}),
            ("copyright_audit", {"recommendation": "deny", "evidence": []}),
            ("copyright_audit", {"evidence": [{"path": "window.py", "note": "Missing header"}]}),
        ):
            result = report()
            result[field].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                review.validate_result(result, SNAPSHOT, True, DIFF)

    def test_bad_anchors_fall_back_without_dropping_valid_findings(self):
        result = report(
            finding(), finding(line=1), finding("other.py"), finding() | {"side": "LEFT"}, None
        )
        result["followup"] = {"fixed": ["old"]}
        review.validate_result(result, SNAPSHOT, True, DIFF)
        self.assertNotIn("followup", result)
        self.assertTrue(result["review"]["incomplete"])
        self.assertEqual(
            [i["line"] for i in result["review"]["inline_comments"]], [2, None, None, None]
        )

    def test_cross_file_identity_and_full_coverage(self):
        result = report(copyright="deny")
        result["copyright_audit"]["evidence"].append(dict(path="mask.py", note="Missing header"))
        paths = [["mask.py", "window.py"], ["window.py", "mask.py"], ["mask.py", "other.py"]]
        result["review"]["cross_cutting"] = [
            dict(related_paths=p, severity="high", title="Headers", detail="Missing") for p in paths
        ]
        review.validate_result(result, SNAPSHOT, True, DIFF)
        current = list(review.findings(result))
        self.assertEqual(len(current), 4)
        self.assertTrue(review.has_duplicate_candidates(current))
        self.assertFalse(review.has_duplicate_candidates(current[:2] + current[3:]))
        pairs = [["current", i, "current", [1, 2]] for i in (3, 4)]
        checked = review.check_followup(followup(duplicates=pairs), current, [])
        self.assertEqual(checked["duplicates"], [3])

    def test_recheck_cannot_hide_an_audit_or_resolve_a_matched_thread(self):
        current = list(review.findings(report(finding(), security="deny")))
        opened = [finding() | {"id": "old"}]
        for answer in (
            followup(duplicates=[["current", 1, "current", [2]]]),
            followup(matches=[[1, 1]]),
            followup(matches=[[2, 1]], fixed=[1]),
            followup(fixed=[True]),
            followup(fixed=[2]),
        ):
            with self.subTest(answer=answer), self.assertRaises(ValueError):
                review.check_followup(answer, current, opened)

    def test_card_trimming_preserves_open_links_and_resolution_ids(self):
        ids = [str(i) for i in range(12)]
        threads = [{"id": i, "url": f"https://pr/{i}"} for i in ids]
        links = {
            "review": [(finding(), "https://pr/open")],
            "resolved": [(finding(), thread["url"]) for thread in threads],
            "fixed_ids": ids,
        }
        card = f"{review.CARD_MARKER}{HEAD} -->\n" + review.render_review(links)
        with patch.object(review, "CARD_LIMIT", 500):
            body = review.limit_card(card)
            self.assertLessEqual(len(body), review.CARD_LIMIT)
        self.assertIn("https://pr/open", body)
        self.assertLess(body.count("AI 复核通过"), len(ids))
        history, _ = review.discussion_history([{"body": body}], threads)
        self.assertEqual({i["id"] for i in history if i["ai_resolved"]}, set(ids))


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.event = self.root / "event.json"
        self.output = self.root / "outputs"
        self.event.write_text(json.dumps({"inputs": {"pr_number": "7", "head_sha": HEAD}}))
        env = {
            "GITHUB_EVENT_PATH": str(self.event),
            "GITHUB_EVENT_NAME": "workflow_dispatch",
            "GITHUB_OUTPUT": str(self.output),
            "GITHUB_REPOSITORY": REPO,
            "GITHUB_RUN_ID": "123",
            "GITHUB_SERVER_URL": "https://github.example",
            "GH_TOKEN": "github",
            "CURSOR_API_KEY": "cursor",
        }
        stack.enter_context(patch.dict(os.environ, env, clear=True))
        stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(redirect_stderr(io.StringIO()))
        self.pr = {
            "number": 7,
            "state": "open",
            "mergeable": True,
            "user": {"id": 1},
            "head": {"sha": HEAD},
            "base": {"sha": BASE, "ref": "main"},
        }
        self.comments, self.statuses, self.threads = [], [], []
        self.ancestors = {BASE: BASE}
        self.permission = "read"
        stack.enter_context(patch.object(review, "gh_json", self.github))
        stack.enter_context(patch.object(review, "run", self.checkout))
        self.agent = stack.enter_context(patch.object(subprocess, "Popen"))
        self.inline = stack.enter_context(patch.object(subprocess, "run"))
        self.inline.return_value = subprocess.CompletedProcess([], 1, stderr="HTTP 422")

    def github(self, *args, env=None, payload=None):
        """Keep GitHub responses in memory across prepare, review, publish and gate."""
        if args[0] == "graphql":
            if self.threads is None:
                return [{"errors": ["unavailable"]}]
            pr = {"reviewThreads": {"nodes": self.threads}}
            return [{"data": {"repository": {"pullRequest": pr}}}]
        path = args[-1]
        if path == f"repos/{REPO}/pulls/7":
            return self.pr
        if "/compare/" in path:
            base = path.split("/compare/")[1].split("...")[0]
            return {"merge_base_commit": {"sha": self.ancestors[base]}}
        if path.endswith("/permission"):
            return {"permission": self.permission}
        if path.endswith("/comments?per_page=100"):
            return [self.comments.copy()]
        if path == f"repos/{REPO}/commits/{HEAD}/statuses?per_page=100":
            return [self.statuses.copy()]
        if args[:3] == ("--method", "POST", f"repos/{REPO}/statuses/{HEAD}"):
            fields = dict(pair.split("=", 1) for pair in args[4::2])
            self.statuses.insert(0, dict(fields, creator={"login": review.BOT}, created_at=NOW))
            return self.statuses[0]
        if payload is not None and "/issues/" in path:
            index = int(path.split("/")[-1]) - 1 if args[1] == "PATCH" else len(self.comments)
            comment = dict(
                payload,
                id=index + 1,
                html_url=f"https://pr/#issuecomment-{index + 1}",
                user={"login": review.BOT},
                updated_at=NOW,
            )
            self.comments[index : index + 1] = [comment]
            return comment
        self.fail(f"Unexpected GitHub call: {args}")

    def checkout(self, command, *, env, cwd=None):
        self.assertNotIn("CURSOR_API_KEY", env)
        if command[0] == "gh":
            return DIFF
        if command[1] == "clone":
            root = Path(command[-1])
            root.mkdir()
            (root / "AGENTS.md").write_text("PR-supplied configuration")
        if command[1] == "rev-parse":
            return HEAD
        return ""

    def invoke(self, command, *args):
        self.output.write_text("")
        with patch.object(sys, "argv", ["pr_review.py", command, *args]):
            review.main()
        return dict(line.split("=", 1) for line in self.output.read_text().splitlines())

    def gate(self, *args):
        self.invoke("gate", "--pr", "7", "--expected-head-sha", HEAD, *args)

    def comment(self, body="/retry-review", *, author=1, created=LATE):
        os.environ["GITHUB_EVENT_NAME"] = "issue_comment"
        event = {
            "action": "created",
            "issue": {"number": 7, "pull_request": {"url": "https://pr/7"}},
            "comment": {
                "body": body,
                "created_at": created,
                "user": {"id": author, "login": "alex", "type": "User"},
            },
        }
        self.event.write_text(json.dumps(event))

    def publish(self, result=None, *, reason=None):
        review.publish_audit(REPO, 7, HEAD, BASE, result, reason=reason)

    @property
    def card(self):
        return self.comments[0]["body"]

    def review_and_publish(self, *responses, required=True):
        """Run both CLI stages with Cursor stream events in place of an external process."""
        answers = iter(responses)
        snapshots = []
        skills = self.root / "skills"
        skills.mkdir(exist_ok=True)
        (skills / "SKILL.md").write_text("Trusted skill")

        def agent(command, *, cwd, env, **kwargs):
            self.assertIn("--mode=ask", command)
            self.assertNotIn("GH_TOKEN", env)
            self.assertFalse((cwd / "AGENTS.md").exists())
            self.assertTrue((cwd / ".cursor/skills/cannbot/SKILL.md").is_file())
            snapshots.append(json.loads((cwd / ".review-snapshot.json").read_text()))
            answer = next(answers)
            events = [
                {"type": "system", "subtype": "init"},
                {"type": "assistant", "message": {"content": [{"text": "Reading diff..."}]}},
                {
                    "type": "result",
                    "result": json.dumps(answer) if isinstance(answer, dict) else answer,
                },
            ]
            stream = io.StringIO("\n".join(map(json.dumps, events)))
            return Mock(stdout=stream, **{"wait.return_value": 0, "poll.return_value": 0})

        self.agent.side_effect = agent
        out = Path(tempfile.mkdtemp(dir=self.root))
        args = [
            "--pr",
            "7",
            "--expected-head-sha",
            HEAD,
            "--expected-base-sha",
            BASE,
            "--audit-required",
            str(required).lower(),
        ]
        self.invoke("review", *args, "--skills-dir", str(skills), "--output-dir", str(out))
        self.assertEqual(len(snapshots), len(responses))
        self.invoke("publish", *args, "--result", str(out / "review_result.json"))
        return snapshots

    def test_closed_draft_and_unchanged_prs_skip_review(self):
        for change in ({"state": "closed"}, {"draft": True}, {"changed_files": 0}):
            with self.subTest(change=change), patch.dict(self.pr, change):
                self.assertEqual(self.invoke("prepare")["should_run"], "false")
        self.assertFalse(self.statuses)

    def test_only_latest_bot_status_for_this_pr_counts(self):
        review.post_audit_status(REPO, 7, HEAD, BASE, "success", "security=allow copyright=allow")
        self.assertEqual(self.statuses[0]["context"], "Trusted PR Review")
        self.statuses[0]["context"] = "Trusted PR Security Audit"
        review.post_audit_status(REPO, 8, HEAD, BASE, "failure", "security=deny copyright=deny")
        self.statuses.insert(
            0, self.statuses[-1] | {"state": "pending", "creator": {"login": "alex"}}
        )
        self.gate()
        for state in ("pending", "failure", "error"):
            review.post_audit_status(REPO, 7, HEAD, BASE, state, "Newer audit")
            with self.subTest(state=state), self.assertRaisesRegex(ValueError, "NPU CI"):
                self.gate()

    def test_retry_can_start_a_missing_review_without_trusting_legacy_approval(self):
        self.comment(author=2)
        self.assertEqual(self.invoke("prepare")["should_run"], "false")
        self.comment()
        self.assertEqual(self.invoke("prepare")["audit_required"], "true")
        self.assertEqual(self.invoke("prepare")["should_run"], "false")
        self.statuses[0].update(
            state="success",
            context="Trusted PR Security Audit",
            description="Security audit allows the fixed snapshot.",
        )
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "NPU CI"):
                self.gate()
        self.assertEqual(len(self.comments), 1)
        self.assertEqual(review.card_incomplete_reason(self.card), "missing")
        self.assertIn("/retry-review", self.card)
        self.assertIn("/run-npu-ci", self.card)
        self.comment(author=2)
        self.permission = "maintain"
        self.assertEqual(self.invoke("prepare")["audit_required"], "true")
        self.assertEqual(self.invoke("prepare")["should_run"], "false")
        self.publish(report())
        self.assertEqual(len(self.comments), 1)
        self.assertNotIn("/retry-review", self.card)
        self.gate()
        self.assertEqual(self.invoke("prepare")["should_run"], "false")

    def test_missing_review_hint_preserves_discussions_and_current_results(self):
        self.publish(report(finding()))
        self.comments[0]["body"] = self.card.replace(HEAD, NEW_BASE)
        self.statuses.clear()
        with self.assertRaisesRegex(ValueError, "NPU CI"):
            self.gate()
        self.assertEqual(review.card_incomplete_reason(self.card), "missing")
        self.assertIn(self.comments[1]["html_url"], self.card)
        self.publish(report(security="deny"))
        denied = self.card
        with self.assertRaisesRegex(ValueError, "NPU CI"):
            self.gate()
        self.assertEqual(self.card, denied)

    def test_retry_only_when_automatic_approval_covers_a_different_diff(self):
        self.publish(report())
        self.comment()
        self.pr["base"]["sha"] = NEW_BASE
        self.assertEqual(self.invoke("prepare")["should_run"], "false")
        self.ancestors[NEW_BASE] = BASE
        self.assertEqual(self.invoke("prepare")["should_run"], "false")
        self.ancestors[NEW_BASE] = NEW_BASE
        self.comment(created=NOW)
        self.assertEqual(self.invoke("prepare")["should_run"], "false")
        self.comment()
        prepared = self.invoke("prepare")
        self.assertEqual(prepared["audit_required"], "true")
        self.assertEqual(prepared["base_sha"], NEW_BASE)
        self.assertEqual(self.statuses[0]["state"], "pending")

    def test_automatic_approval_follows_merge_base(self):
        self.publish(report())
        self.pr["base"]["sha"] = NEW_BASE
        # A missing comparison must not reuse the old approval.
        with self.assertRaisesRegex(ValueError, "NPU CI"):
            self.gate()
        self.ancestors[NEW_BASE] = BASE
        self.gate()
        self.assertEqual(self.invoke("prepare")["audit_required"], "false")
        self.ancestors[NEW_BASE] = NEW_BASE
        with self.assertRaisesRegex(ValueError, "NPU CI"):
            self.gate()
        self.assertEqual(self.invoke("prepare")["audit_required"], "true")
        self.assertEqual(self.statuses[0]["state"], "pending")

    def test_superseded_head_is_skipped_and_retargeted_review_is_incomplete(self):
        self.pr["head"]["sha"] = "d" * 40
        self.assertEqual(self.invoke("prepare"), {"should_run": "false"})
        self.assertFalse(self.statuses)
        args = ["--pr", "7", "--expected-head-sha", HEAD, "--output-dir", str(self.root)]
        self.assertEqual(self.invoke("review", *args), {"skipped": "true"})
        self.pr["head"]["sha"] = HEAD
        self.pr["base"]["ref"] = "release"
        os.environ["PR_REVIEW_BASE_REF"] = "main"
        self.assertEqual(self.invoke("review", *args), {"incomplete": "base_changed"})
        self.agent.assert_not_called()

    def test_conflict_blocks_retry_until_mergeable(self):
        self.pr["mergeable"] = False
        self.assertEqual(self.invoke("prepare")["incomplete"], "conflict")
        self.publish(reason="conflict")
        self.assertNotIn("/retry-review", self.card)
        self.comment()
        self.assertEqual(self.invoke("prepare")["should_run"], "false")
        self.pr["mergeable"] = True
        self.assertEqual(self.invoke("prepare")["should_run"], "true")

    def test_cancelled_review_is_retryable_but_not_audited(self):
        self.publish(reason="cancelled")
        self.assertNotIn("PR 检查列表", self.card)
        self.assertEqual(self.statuses[0]["state"], "error")
        self.assertIn("review=cancelled", self.statuses[0]["description"])
        self.comment("/allow")
        with self.assertRaisesRegex(ValueError, "no audit result"):
            self.gate("--allow-by", "alex")
        self.comment(author=2)
        self.assertEqual(self.invoke("prepare")["should_run"], "false")
        self.permission = "write"
        os.environ["GITHUB_RUN_ID"] = "456"
        self.assertEqual(self.invoke("prepare")["should_run"], "true")
        self.assertEqual(self.statuses[0]["state"], "pending")
        self.assertTrue(self.statuses[0]["target_url"].endswith("/runs/456"))
        self.publish(report(security="deny"))
        self.assertEqual(self.statuses[0]["state"], "failure")
        self.assertTrue(self.statuses[0]["target_url"].endswith("/runs/456"))

    def test_interrupted_review_only_recovers_its_own_pending_status(self):
        os.environ.update(PR_NUMBER="7", HEAD_SHA=HEAD)
        self.invoke("prepare")
        with patch.dict(os.environ, GITHUB_RUN_ID="other"):
            self.invoke("recover")
        self.assertEqual(self.statuses[0]["state"], "pending")
        self.invoke("recover")
        self.assertEqual(self.statuses[0]["state"], "error")
        self.comment()
        os.environ["GITHUB_RUN_ID"] = "456"
        self.assertEqual(self.invoke("prepare")["should_run"], "true")
        self.publish(report())
        self.invoke("recover")
        self.assertEqual(self.statuses[0]["state"], "success")
        self.assertTrue(self.statuses[0]["target_url"].endswith("/runs/456"))

    def test_retry_must_follow_latest_failure_and_stops_after_completed_denial(self):
        self.publish(reason="setup")
        self.comments[0]["updated_at"] = EARLY
        review.post_audit_status(REPO, 7, HEAD, BASE, "error", review.PUBLISH_FAILED)
        self.comment("/allow")
        with self.assertRaisesRegex(ValueError, "no audit result"):
            self.gate("--allow-by", "alex")
        self.comment(created=NOW)
        self.assertEqual(self.invoke("prepare")["should_run"], "false")
        self.comment()
        self.assertEqual(self.invoke("prepare")["should_run"], "true")
        self.publish(report(security="deny"))
        self.assertEqual(self.invoke("prepare")["should_run"], "false")
        self.assertEqual(self.statuses[0]["state"], "failure")

    def test_allow_requires_an_earlier_audit_and_is_bound_to_head(self):
        self.publish(report(copyright="deny"))
        self.comment("/allow", created=NOW)
        with self.assertRaisesRegex(ValueError, "no audit result"):
            self.gate("--allow-by", "alex")
        self.comment("/allow")
        self.gate("--allow-by", "alex")
        self.assertIn("Allowed by @alex", self.card)
        # An in-flight review finishing after /allow must not overwrite the maintainer.
        self.publish(report(security="deny"))
        self.assertIn("Allowed by @alex", self.card)
        self.assertIn("manually allowed by @alex", self.statuses[0]["description"])
        self.pr["base"]["sha"] = NEW_BASE
        self.gate()
        self.comment()
        self.assertEqual(self.invoke("prepare")["should_run"], "false")
        self.pr["head"]["sha"] = "d" * 40
        with self.assertRaisesRegex(ValueError, "head changed"):
            self.gate()
        with self.assertRaisesRegex(ValueError, "head changed"):
            self.gate("--allow-by", "alex")

    def test_allow_preserves_retry_result_published_during_approval(self):
        self.publish(reason="response")
        self.comment()
        self.assertEqual(self.invoke("prepare")["should_run"], "true")
        self.comment("/allow")
        post = review.post_audit_status

        def finish_retry(*args):
            self.assertEqual(args[-1], "manually allowed by @alex")
            post(*args)
            self.publish(report(finding()))

        with patch.object(review, "post_audit_status", finish_retry):
            self.gate("--allow-by", "alex")
        self.assertNotIn("INCOMPLETE", self.card)
        self.assertIn(self.comments[1]["html_url"], self.card)
        self.assertEqual(self.card.count("Allowed by @alex"), 1)
        self.comment()
        self.assertEqual(self.invoke("prepare")["should_run"], "false")

    def test_allow_skips_a_different_head_with_the_same_short_sha(self):
        self.publish(report(copyright="deny"))
        other = self.card.replace(HEAD, HEAD[:8] + "d" * 32)
        self.comments[0]["body"] = other
        self.comment("/allow")
        self.gate("--allow-by", "alex")
        self.gate()
        self.assertEqual(self.card, other)

    def test_repeated_review_keeps_one_copyright_discussion(self):
        item = finding(body="Missing header")
        result = report(item, item, copyright="deny")
        duplicate = [["current", 2, "current", [1]]]
        first, second = self.review_and_publish(result, followup(duplicates=duplicate))
        self.assertNotIn("open", first)
        self.assertEqual([i["category"] for i in second["current"]], ["copyright", "review"])
        self.assertEqual(len(self.comments), 2)
        self.assertIn("[COPYRIGHT]", self.comments[1]["body"])
        self.assertEqual(self.card.count("[查看讨论]"), 1)
        self.assertNotIn("INCOMPLETE", self.card)
        self.assertEqual(self.statuses[0]["state"], "failure")
        with self.assertRaisesRegex(ValueError, "NPU CI"):
            self.gate()
        self.review_and_publish(result, followup(duplicates=duplicate, matches=[[1, 1]]))
        self.assertNotIn("INCOMPLETE", self.card)
        self.assertEqual(len(self.comments), 2)
        self.inline.assert_called_once()

    def test_unrelated_findings_skip_recheck_and_bad_line_gets_its_own_comment(self):
        posted = {"html_url": "https://pr/#discussion_r1", "pull_request_review_id": 42}
        self.inline.return_value = subprocess.CompletedProcess([], 0, stdout=json.dumps(posted))
        self.review_and_publish(report(finding(), finding("other.py", 99, "Wrong default.")))
        self.agent.assert_called_once()
        self.inline.assert_called_once()
        self.assertTrue(self.card.startswith(f"<!-- pr-review-agent:v2 head={HEAD} -->\n"))
        inline_body = json.loads(self.inline.call_args.kwargs["input"])["body"]
        for body in (inline_body, self.comments[1]["body"]):
            self.assertTrue(body.startswith("<!-- pr-review-agent:v2 -->\n"))
        self.assertIn("#pullrequestreview-42", self.card)
        self.assertIn("Wrong default.", self.comments[1]["body"])
        self.assertEqual(self.card.count("[查看讨论]"), 2)
        self.gate()

    def test_moved_thread_keeps_discussion_until_ai_fix_then_recurrence_posts_again(self):
        root = {
            "id": "c1",
            "author": {"login": "github-actions"},
            "url": "https://pr/#c1",
            "isMinimized": False,
            "body": f"{review.FINDING_MARKER}\n🟠 **[REVIEW][HIGH]** Old wording",
        }
        self.threads = [
            dict(
                path="window.py",
                line=None,
                originalLine=56,
                isOutdated=True,
                isResolved=True,
                comments={"nodes": [root]},
            )
        ]
        # The v1 batch used the same visible label but must not enter the recheck or card.
        legacy = dict(
            root,
            id="v1",
            url="https://pr/#v1",
            body="🟠 **[REVIEW][HIGH]** Legacy issue",
            pullRequestReview={
                "body": f"<!-- pr-review-agent:v1 head={HEAD} base={BASE} audit=allow -->"
            },
        )
        self.threads.insert(0, dict(self.threads[0], comments={"nodes": [legacy]}))
        _, context = self.review_and_publish(report(finding()), followup(matches=[[1, 1]]))
        self.assertEqual([item["body"] for item in context["open"]], ["Old wording"])
        self.assertNotIn("https://pr/#v1", self.card)
        self.assertIn("window.py:2", self.card)
        self.assertIn("https://pr/#c1", self.card)
        self.inline.assert_not_called()
        self.review_and_publish(report(required=False), followup(fixed=[1]), required=False)
        self.assertIn("AI 复核通过", self.card)
        snapshots = self.review_and_publish(report(finding(), required=False), required=False)
        self.assertEqual(len(snapshots), 1)
        self.inline.assert_called_once()
        self.assertIn(review.PENDING_LABEL, self.card)
        self.assertEqual(self.card.count("[查看讨论]"), 2)

    def test_invalid_recheck_keeps_first_round_denial(self):
        self.review_and_publish(report(finding(), security="deny"), "invalid")
        self.assertEqual(review.card_incomplete_reason(self.card), "recheck")
        self.assertEqual(self.statuses[0]["state"], "failure")
        self.assertIn("security=deny copyright=allow", self.statuses[0]["description"])
        self.inline.assert_not_called()
        self.assertEqual(len(self.comments), 1)
        self.assertIn("/retry-review", self.card)
        self.comment()
        self.assertEqual(self.invoke("prepare")["audit_required"], "true")
        self.review_and_publish(report(finding(), security="deny"), followup())
        self.assertIn("[SECURITY]", self.comments[1]["body"])
        self.assertIn("[REVIEW]", self.comments[2]["body"])
        self.assertNotIn("INCOMPLETE", self.card)

    def test_failed_recheck_defers_reworded_findings_until_retry(self):
        self.publish(report(finding()))
        old = self.comments[1]["html_url"]
        item = finding(body="Use the right bound for the right window.")
        self.review_and_publish(report(item), "invalid")
        self.assertEqual(review.card_incomplete_reason(self.card), "recheck")
        self.assertEqual(self.card.count(old), 1)
        self.assertNotIn("AI 复核通过", self.card)
        self.comment()
        self.assertEqual(self.invoke("prepare")["audit_required"], "false")
        self.review_and_publish(
            report(item, required=False), followup(matches=[[1, 1]]), required=False
        )
        self.inline.assert_called_once()
        self.assertEqual(len(self.comments), 2)
        self.assertEqual(self.card.count(old), 1)
        self.assertNotIn("INCOMPLETE", self.card)

    def test_allow_then_retry_does_not_keep_empty_audit_rows(self):
        self.review_and_publish(report(finding(), copyright="deny"), "invalid")
        self.assertIn("copyright=deny", self.statuses[0]["description"])
        self.assertIn("/retry-review", self.card)
        self.assertNotIn("Review Summary", self.card)
        self.assertNotIn(review.REVIEW_SECTION, self.card)
        self.comment("/allow")
        self.gate("--allow-by", "alex")
        self.assertEqual(review.card_incomplete_reason(self.card), "recheck")
        self.assertIn("Allowed by @alex", self.card)
        self.comment()
        self.assertEqual(self.invoke("prepare")["audit_required"], "false")
        self.review_and_publish(report(required=False), required=False)
        self.assertNotIn("INCOMPLETE", self.card)
        self.assertNotIn("Copyright Check", self.card)
        self.assertNotIn(review.PENDING_LABEL, self.card)
        self.assertIn("Allowed by @alex", self.card)
        self.gate()

    def test_retry_with_cached_approval_still_rechecks_old_audit_discussions(self):
        self.publish(report(copyright="deny"))
        self.review_and_publish(report(), "invalid")
        self.assertEqual(self.statuses[0]["state"], "error")
        with self.assertRaisesRegex(ValueError, "NPU CI"):
            self.gate()
        self.comment()
        os.environ["GITHUB_RUN_ID"] = "456"
        prepared = self.invoke("prepare")
        self.assertEqual(prepared["should_run"], "true")
        self.assertEqual(prepared["audit_required"], "false")
        self.assertEqual(self.statuses[0]["state"], "pending")
        self.assertTrue(self.statuses[0]["target_url"].endswith("/runs/456"))
        with self.assertRaisesRegex(ValueError, "NPU CI"):
            self.gate()
        _, context = self.review_and_publish(
            report(required=False), followup(fixed=[1]), required=False
        )
        self.assertEqual(context["open"][0]["category"], "copyright")
        self.assertEqual(self.statuses[0]["state"], "success")
        self.assertTrue(self.statuses[0]["target_url"].endswith("/runs/456"))
        self.gate()
        self.assertIn("AI 复核通过", self.card)
        self.assertNotIn("INCOMPLETE", self.card)
        self.assertEqual(self.invoke("prepare")["should_run"], "false")

    def test_missing_history_keeps_links_and_allows_retry_without_duplicate_posts(self):
        self.publish(report(finding()))
        self.threads = None
        self.review_and_publish(report(copyright="deny"))
        self.assertEqual(review.card_incomplete_reason(self.card), "history")
        self.assertIn(self.comments[1]["html_url"], self.card)
        self.assertEqual(len(self.comments), 2)
        self.assertEqual(self.statuses[0]["state"], "failure")
        self.comment()
        self.assertEqual(self.invoke("prepare")["should_run"], "true")

    def test_invalid_agent_result_marks_response_incomplete(self):
        with self.assertRaises(review.ReviewIncomplete):
            self.review_and_publish("I could not finish.")
        self.assertIn("incomplete=response", self.output.read_text())
        self.assertFalse(self.statuses)

    def test_agent_killed_before_first_output_leaves_a_diagnostic(self):
        process = self.agent.return_value
        process.stdout = io.StringIO()
        process.wait.return_value = process.poll.return_value = -9
        log = self.root / "cursor.log"
        with self.assertRaises(review.ReviewIncomplete) as error:
            review.run_cursor(["agent"], self.root, {}, log, started=0, timeout=600)
        self.assertEqual(error.exception.reason, "agent")
        self.assertIn("no output received", log.read_text())
        self.assertIn("agent_started=true", self.output.read_text())

    def test_failed_finding_write_keeps_denial_and_retry(self):
        self.inline.side_effect = OSError("Comment unavailable")
        with self.assertRaises(OSError):
            self.publish(report(copyright="deny"))
        self.assertEqual(self.statuses[0]["state"], "failure")
        self.assertIn("copyright=deny", self.statuses[0]["description"])
        self.assertEqual(review.card_incomplete_reason(self.card), "publish")
        self.comment()
        self.assertEqual(self.invoke("prepare")["should_run"], "true")

    def test_failed_card_never_grants_automatic_approval_but_allows_manual_override(self):
        with patch.object(review, "update_comment", side_effect=OSError("Card unavailable")):
            with self.assertRaises(OSError):
                self.publish(report())
            self.assertFalse(self.comments)
            self.assertEqual(self.statuses[0]["state"], "error")
            self.assertIn("audited=true", self.statuses[0]["description"])
            with self.assertRaisesRegex(ValueError, "NPU CI"):
                self.gate()
            self.comment()
            comment = json.loads(self.event.read_text())["comment"]
            self.assertTrue(review.can_retry(REPO, self.pr, comment))
        self.comment("/allow")
        self.gate("--allow-by", "alex")
        self.gate()
        self.assertFalse(self.comments)
        self.comment()
        prepared = self.invoke("prepare")
        self.assertEqual(prepared["should_run"], "true")
        self.assertEqual(prepared["audit_required"], "false")
        self.publish(report(required=False))
        self.assertEqual(self.invoke("prepare")["should_run"], "false")

    def test_card_update_failure_does_not_revoke_manual_approval(self):
        self.publish(report(copyright="deny"))
        self.comment("/allow")
        with patch.object(review, "update_comment", side_effect=OSError("Card unavailable")):
            self.gate("--allow-by", "alex")
        self.gate()
        self.assertIn("manually allowed by @alex", self.statuses[0]["description"])

    def test_cardless_retry_skips_only_pending_statuses_superseded_by_allow(self):
        review.post_audit_status(REPO, 7, HEAD, BASE, "error", review.AUDITED_PUBLISH_FAILED)
        self.comment()
        self.assertEqual(self.invoke("prepare")["should_run"], "true")
        self.assertEqual(self.invoke("prepare")["should_run"], "false")
        self.comment("/allow")
        self.gate("--allow-by", "alex")
        self.comment()
        prepared = self.invoke("prepare")
        self.assertEqual(prepared["should_run"], "true")
        self.assertEqual(prepared["audit_required"], "false")
        self.publish(report(required=False))
        self.assertEqual(self.invoke("prepare")["should_run"], "false")

    def test_retry_after_allow_does_not_reuse_placeholder_as_audit_checks(self):
        update = review.update_comment

        def fail_patch(repo, number, existing, body):
            if existing:
                raise OSError("Card update failed")
            return update(repo, number, existing, body)

        with patch.object(review, "update_comment", fail_patch), self.assertRaises(OSError):
            self.publish(report(finding()))
        self.assertIn("/retry-review", self.card)
        self.comment("/allow")
        self.gate("--allow-by", "alex")
        self.comment()
        self.assertEqual(self.invoke("prepare")["audit_required"], "false")
        self.review_and_publish(
            report(finding(), required=False), followup(matches=[[1, 1]]), required=False
        )
        self.assertNotIn("/retry-review", self.card)
        self.assertIn("Allowed by @alex", self.card)
        self.assertIn(self.comments[1]["html_url"], self.card)
        self.assertEqual(self.invoke("prepare")["should_run"], "false")

    def test_retry_after_allow_keeps_real_audit_checks_and_links(self):
        result = report(copyright="deny")
        result["review"]["summary"] = "Updates the build script."
        del result["review"]["cross_cutting"]
        self.review_and_publish(result)
        self.assertEqual(review.card_incomplete_reason(self.card), "response")
        self.comment("/allow")
        self.gate("--allow-by", "alex")
        self.comment()
        os.environ["GITHUB_RUN_ID"] = "456"
        self.assertEqual(self.invoke("prepare")["audit_required"], "false")
        retry = report(required=False)
        retry["review"]["summary"] = "Updates the build script and its defaults."
        self.publish(retry)
        self.assertIn("### Review Summary", self.card)
        self.assertIn(retry["review"]["summary"] + "\n\n**Security Check**", self.card)
        self.assertNotIn(result["review"]["summary"], self.card)
        self.assertTrue(self.statuses[0]["target_url"].endswith("/runs/456"))
        self.assertIn("manually allowed by @alex", self.statuses[0]["description"])
        self.gate()
        checks, _, code = self.card.partition(review.REVIEW_SECTION)
        self.assertIn("**Security Check**", checks)
        self.assertIn("**Copyright Check**", checks)
        self.assertIn(self.comments[1]["html_url"], checks)
        self.assertNotIn(self.comments[1]["html_url"], code)
        self.assertNotIn("/retry-review", self.card)

    def test_failed_status_write_replaces_success_card_with_retry(self):
        with patch.object(review, "post_audit_status", side_effect=OSError("Unavailable")):
            with self.assertRaises(OSError):
                self.publish(report())
        self.assertEqual(review.card_incomplete_reason(self.card), "publish")
        self.assertNotIn("✅ PASS", self.card)
        self.comment()
        self.assertEqual(self.invoke("prepare")["should_run"], "true")
