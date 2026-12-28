#!/usr/bin/env python3
# Copyright (c) 2026, Minghua Shen.

"""Trusted PR review entrypoint: snapshot preparation, Cursor review, and publication."""

import argparse
import codecs
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path


AUDIT_CONTEXT = "Trusted PR Security Audit"
AUDIT_MARKER = "<!-- pr-review-agent:audit:v2 head="
FINDING_MARKER = "<!-- pr-review-agent:finding:v1 -->"
REVIEW_SECTION = "### Code Review"
INLINE_LABEL = re.compile(
    r"^(?:🟠|🔴) \*\*\[(REVIEW|SECURITY|COPYRIGHT)\](?:\[(HIGH|MEDIUM|LOW)\])?\*\* "
)
AUDIT_APPROVAL = re.compile(
    r"PR #(\d+) base=([0-9a-f]{40}) (?:security=allow copyright=allow|manually allowed by @(\S+))"
)
BOT = "github-actions[bot]"
SHA = re.compile(r"^[0-9a-f]{40}$")
PROMPT = Path(__file__).resolve().parent.parent / ".github" / "prompts" / "pr-review.prompt.md"


def gh_json(*args, env=None):
    return json.loads(subprocess.check_output(["gh", "api", *args], text=True, env=env))


def audit_state(security, copyright):
    if "deny" in (security, copyright):
        return "failure"
    if "manual" in (security, copyright):
        return "error"
    if security == copyright == "allow":
        return "success"
    raise ValueError("both audit recommendations are required")


def recorded_approval(repo, number, head, base=None):
    """Use the latest trusted status. A maintainer's /allow applies to this PR head."""
    pages = gh_json("--paginate", "--slurp", f"repos/{repo}/commits/{head}/statuses?per_page=100")
    for page in pages:
        for status in page:
            if status["context"] != AUDIT_CONTEXT:
                continue
            if status["state"] != "success" or (status.get("creator") or {}).get("login") != BOT:
                return None
            match = AUDIT_APPROVAL.fullmatch(status.get("description") or "")
            if not match or int(match[1]) != number:
                return None
            if not match[3] and base is not None and match[2] != base:
                return None
            return {"approved_by": match[3]}
    return None


def post_audit_status(repo, number, head, base, state, summary):
    description = f"PR #{number} base={base} {summary}"
    gh_json(
        "--method",
        "POST",
        f"repos/{repo}/statuses/{head}",
        "-f",
        f"state={state}",
        "-f",
        f"context={AUDIT_CONTEXT}",
        "-f",
        f"description={description}",
        "-f",
        f"target_url={workflow_url(repo)}",
    )


def workflow_url(repo):
    return f"{os.environ['GITHUB_SERVER_URL']}/{repo}/actions/runs/{os.environ['GITHUB_RUN_ID']}"


def prepare_main():
    repo = os.environ["GITHUB_REPOSITORY"]
    event_name = os.environ["GITHUB_EVENT_NAME"]
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    output = Path(os.environ["GITHUB_OUTPUT"])
    if event_name != "pull_request_target":
        raise ValueError(f"unsupported event: {event_name}")

    pr_event = event.get("pull_request", {})
    number = pr_event.get("number")
    values = {"should_run": "false"}
    if number is not None and not pr_event.get("draft", False):
        pr = gh_json(f"repos/{repo}/pulls/{number}")
        head, base = pr["head"]["sha"], pr["base"]["sha"]
        validate_snapshot({"head_sha": head, "base_sha": base})
        required = recorded_approval(repo, number, head, base) is None
        if required:
            post_audit_status(
                repo, number, head, base, "pending", "Checking security and copyright"
            )
        values = {
            "should_run": "true",
            "pr_number": str(number),
            "head_sha": head,
            "base_sha": base,
            "audit_required": "true" if required else "false",
        }

    with output.open("a") as stream:
        for key, value in values.items():
            stream.write(f"{key}={value}\n")
    print("Review event prepared: " + json.dumps(values, ensure_ascii=False))


def progress(message, started):
    elapsed = time.monotonic() - started
    print(f"{elapsed:6.1f}s  {message}", file=sys.stderr, flush=True)


def clean_terminal_text(value):
    value = codecs.decode(value, "unicode_escape") if "\\x1b" in value else value
    return "".join(
        char for char in value if char in "\n\r\t" or ord(char) >= 32 and ord(char) != 127
    )


def shell_command_summary(command, checkout):
    if not isinstance(command, str):
        return "shell inspection"
    command = command.replace(str(checkout), ".")
    command = re.sub(
        r"(?i)(CURSOR_API_KEY|GITHUB_TOKEN|GH_TOKEN|API_KEY|PASSWORD)(\s*=\s*)\S+",
        r"\1\2[redacted]",
        command,
    )
    command = re.sub(r"^\s*cd\s+(?:'[^']*'|\"[^\"]*\"|\S+)\s*&&\s*", "", command)
    command = " ".join(clean_terminal_text(command).split())
    return command[:180] + ("…" if len(command) > 180 else "")


def run(command, *, cwd=None, env=None, text=True):
    return subprocess.run(
        command, cwd=cwd, env=env, text=text, check=True, capture_output=True
    ).stdout


def snapshot_from_github(number, env):
    repository = os.environ.get("GITHUB_REPOSITORY", "")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError("GITHUB_REPOSITORY must be OWNER/REPO")
    data = json.loads(run(["gh", "api", f"repos/{repository}/pulls/{number}"], env=env))
    if data.get("state") != "open":
        raise ValueError("PR must be open")
    snapshot = {
        "repository": repository,
        "number": number,
        "head_sha": data["head"]["sha"],
        "base_sha": data["base"]["sha"],
        "base_ref": data["base"]["ref"],
    }
    diff = run(
        [
            "gh",
            "api",
            "-H",
            "Accept: application/vnd.github.v3.diff",
            f"repos/{repository}/pulls/{number}",
        ],
        env=env,
    )
    return snapshot, diff


def validate_snapshot(snapshot):
    for key in ("head_sha", "base_sha"):
        if not isinstance(snapshot.get(key), str) or not SHA.fullmatch(snapshot[key]):
            raise ValueError(f"invalid {key}")
    if snapshot["head_sha"] == snapshot["base_sha"]:
        raise ValueError("head and base SHAs must differ")


def added_lines(diff):
    lines = set()
    path = None
    new_line = None
    for row in diff.split("\n"):
        if row.startswith("diff --git "):
            path = new_line = None
        elif new_line is None and row.startswith("+++ b/"):
            path = row[6:].rstrip("\t")
        elif row.startswith("@@ "):
            match = re.search(r"\+(\d+)(?:,\d+)? @@", row)
            new_line = int(match.group(1)) if match else None
        elif new_line is not None and row.startswith("+"):
            if path is not None:
                lines.add((path, new_line))
            new_line += 1
        elif new_line is not None and row.startswith(" "):
            new_line += 1
    return lines


def bot_comments(repo, number, env=None):
    pages = gh_json(
        "--paginate", "--slurp", f"repos/{repo}/issues/{number}/comments?per_page=100", env=env
    )
    return [c for page in pages for c in page if (c.get("user") or {}).get("login") == BOT]


def review_card(comments):
    return next((c for c in comments if c["body"].startswith(AUDIT_MARKER)), None)


def discussion_history(comments, threads):
    card = (review_card(comments) or {}).get("body", "")
    markers = re.findall(r"^<!-- pr-review-agent:fixed (.+) -->$", card, re.MULTILINE)
    fixed = {number for marker in markers for number in marker.split()}
    history = list(threads)
    for comment in comments:
        if not comment["body"].startswith(FINDING_MARKER):
            continue
        body = comment["body"][len(FINDING_MARKER) :].strip()
        label = INLINE_LABEL.match(body)
        if not label:
            continue
        body = body[label.end() :]
        location = re.match(r"`([^`]+)` ", body)
        history.append(
            {
                "id": str(comment["id"]),
                "category": label[1].lower(),
                "body": body[location.end() :] if location else body,
                "url": comment["html_url"],
                "path": location[1] if location else None,
            }
        )
    for item in history:
        if not markers and any(
            line.startswith("- AI 复核通过 · ") and line.endswith(f"]({item['url']})")
            for line in card.splitlines()
        ):
            fixed.add(item["id"])
        item["ai_resolved"] = item["id"] in fixed and not item.get("resolved")
    return history


def previous_inline_comments(snapshot, env=None, *, include_resolved=False):
    query = """
    query($owner: String!, $name: String!, $number: Int!, $endCursor: String) {
      repository(owner: $owner, name: $name) {
        pullRequest(number: $number) {
          reviewThreads(first: 100, after: $endCursor) {
            pageInfo { hasNextPage endCursor }
            nodes {
              isResolved isOutdated path line originalLine
              comments(first: 1) { nodes { id url author { ... on Bot { login } } isMinimized body } }
            }
          }
        }
      }
    }
    """
    owner, name = snapshot["repository"].split("/")
    previous = []
    try:
        pages = gh_json(
            "graphql",
            "--paginate",
            "--slurp",
            "-f",
            f"query={query}",
            "-f",
            f"owner={owner}",
            "-f",
            f"name={name}",
            "-F",
            f"number={snapshot['number']}",
            env=env,
        )
        if not pages or any(page.get("errors") for page in pages):
            raise ValueError("incomplete review threads")
        for page in pages:
            threads = page["data"]["repository"]["pullRequest"]["reviewThreads"]
            for thread in threads["nodes"]:
                if thread["isResolved"] and not include_resolved:
                    continue
                for comment in thread["comments"]["nodes"]:
                    author = comment["author"] or {}
                    label = INLINE_LABEL.match(comment["body"])
                    if (
                        author.get("login") in {"github-actions", "github-actions[bot]"}
                        and not comment["isMinimized"]
                        and label
                    ):
                        previous.append(
                            {
                                "id": comment["id"],
                                "url": comment["url"],
                                "path": thread["path"],
                                "line": thread["line"] or thread["originalLine"],
                                "resolved": thread["isResolved"],
                                "outdated": thread["isOutdated"] or not thread["line"],
                                "category": label[1].lower(),
                                "severity": label[2],
                                "body": comment["body"][label.end() :],
                            }
                        )
    except (subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError):
        # History is optional. Its absence must never suppress the current review.
        print("[pr-review] prior threads unavailable; reviewing without history", file=sys.stderr)
        return None
    return previous


def parse_answer(text):
    def invalid_constant(value):
        raise ValueError(f"invalid JSON constant: {value}")

    def unique_fields(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON field")
        return obj

    text = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    answer = json.loads(
        fenced[1] if fenced else text,
        object_pairs_hook=unique_fields,
        parse_constant=invalid_constant,
    )
    if not isinstance(answer, dict):
        raise ValueError("expected one JSON object")
    return answer


def validate_result(result, snapshot, audit_required, diff):
    if (
        type(result.get("schema_version")) is not int
        or result["schema_version"] != 2
        or result.get("audit_required") is not audit_required
    ):
        raise ValueError("schema_version or audit_required mismatch")
    pr = result.get("pr")
    if not isinstance(pr, dict) or pr.get("repository", snapshot.get("repository")) != snapshot.get(
        "repository"
    ):
        raise ValueError("PR repository mismatch")
    for key in ("number", "head_sha", "base_sha", "base_ref"):
        if pr.get(key) != snapshot.get(key) or type(pr.get(key)) is not type(snapshot.get(key)):
            raise ValueError(f"PR snapshot mismatch: {key}")
    validate_audits(result, audit_required)
    result.pop("followup", None)
    skills = result.get("skills_used")
    result["skills_used"] = [
        skill
        for skill in (skills if isinstance(skills, list) else [])
        if isinstance(skill, dict)
        and isinstance(skill.get("path"), str)
        and not skill["path"].startswith("/")
        and ".." not in skill["path"].split("/")
        and skill["path"].endswith("SKILL.md")
        and isinstance(skill.get("reason"), str)
    ]
    if skills != result["skills_used"]:
        print("[pr-review] ignored invalid skills diagnostics", file=sys.stderr)

    review = result.get("review")
    if not isinstance(review, dict):
        review = result["review"] = {}
    review.pop("possibly_fixed", None)
    if not isinstance(review.get("summary"), str):
        review["summary"] = ""
    valid_lines = added_lines(diff)
    for name in ("security_audit", "copyright_audit"):
        for item in result[name]["evidence"]:
            if (item.get("path"), item.get("line")) not in valid_lines:
                item["line"] = None

    review["incomplete"] = False
    for name in ("inline_comments", "cross_cutting"):
        entries = review.get(name)
        review[name] = []
        if not isinstance(entries, list):
            review["incomplete"] = True
            continue
        for item in entries:
            if not isinstance(item, dict) or item.get("severity") not in ("high", "medium", "low"):
                review["incomplete"] = True
                continue
            if name == "inline_comments":
                if (
                    item.get("category") != "review"
                    or not isinstance(item.get("body"), str)
                    or not item["body"].strip()
                ):
                    review["incomplete"] = True
                    continue
                path, line = item.get("path"), item.get("line")
                if not isinstance(path, str):
                    item["path"] = path = None
                if (
                    type(line) is not int
                    or item.get("side") != "RIGHT"
                    or (path, line) not in valid_lines
                ):
                    item["line"] = None
            elif (
                not isinstance(item.get("title"), str)
                or not isinstance(item.get("detail"), str)
                or not item["detail"].strip()
                or not isinstance(item.get("related_paths"), list)
            ):
                review["incomplete"] = True
                continue
            review[name].append(item)


def validate_audits(result, required):
    """Check both recommendations before the trusted publisher computes the status."""
    for name in ("security_audit", "copyright_audit"):
        audit = result.get(name)
        if not isinstance(audit, dict):
            raise ValueError(f"missing {name}")
        if not required:
            if (
                audit.get("status") != "skipped"
                or audit.get("recommendation") is not None
                or audit.get("rationale") is not None
                or audit.get("evidence") != []
            ):
                raise ValueError(f"{name} should have been skipped")
            continue
        decision = audit.get("recommendation")
        evidence = audit.get("evidence")
        if (
            audit.get("status") != "completed"
            or decision not in ("allow", "deny", "manual")
            or not isinstance(audit.get("rationale"), str)
            or not audit["rationale"].strip()
            or not isinstance(evidence, list)
            or (decision == "deny" and not evidence)
        ):
            raise ValueError(f"invalid required {name}")
        for item in evidence:
            if (
                not isinstance(item, dict)
                or (item.get("path") is not None and not isinstance(item["path"], str))
                or (decision == "deny" and not (item.get("path") or "").strip())
                or not isinstance(item.get("note"), str)
                or not item["note"].strip()
            ):
                raise ValueError(f"invalid {name} evidence")
            if type(item.get("line")) is not int or item["line"] < 1:
                item["line"] = None
        if name == "security_audit":
            if not isinstance(audit.get("entry_bypass_found"), bool) or not isinstance(
                audit.get("residual_risks"), list
            ):
                raise ValueError("invalid security audit bypass flag or residual risks")
            if decision == "allow" and audit["entry_bypass_found"]:
                raise ValueError("security check cannot allow a confirmed bypass")
        elif decision == "allow" and evidence:
            raise ValueError("copyright check cannot allow reported violations")


def run_cursor(command, checkout, cursor_env, cursor_log_path, started, timeout):
    with cursor_log_path.open("w") as log_file:
        process = subprocess.Popen(
            command,
            cwd=checkout,
            env=cursor_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )

        def kill_agent():
            # A child can keep the stream open after the CLI exits.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        timer = threading.Timer(timeout, kill_agent)
        timer.start()
        try:
            output_parts = []
            final_result = None
            final_assistant = None
            active_tools = {}
            next_progress_chars = 4000
            assert process.stdout is not None
            for line in process.stdout:
                log_file.write(line)
                log_file.flush()
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    cleaned = clean_terminal_text(line).strip()
                    if cleaned:
                        progress(f"Agent           {cleaned[:120]}", started)
                    continue
                if not isinstance(event, dict):
                    cleaned = clean_terminal_text(line).strip()
                    if cleaned:
                        progress(f"Agent           {cleaned[:120]}", started)
                    continue
                event_type = event.get("type")
                subtype = event.get("subtype", "")
                if event_type == "system" and subtype == "init":
                    progress(
                        f"Agent           initialized · model {event.get('model', 'unknown')}",
                        started,
                    )
                elif event_type == "tool_call":
                    tool_call = event.get("tool_call", {})
                    call_type = next((key for key in tool_call if key.endswith("ToolCall")), None)
                    details = tool_call.get(call_type, {}) if call_type else {}
                    args_info = details.get("args", {})
                    tool_id = event.get("toolCallId") or event.get("call_id")
                    if subtype == "completed":
                        started_tool = active_tools.pop(tool_id, None)
                        if started_tool and call_type == "shellToolCall":
                            summary, tool_started = started_tool
                            elapsed = time.monotonic() - tool_started
                            progress(
                                f"Agent shell     finished · {elapsed:.1f}s · {summary}", started
                            )
                        continue
                    if subtype != "started":
                        continue
                    target = args_info.get("path") or ""
                    if target.startswith(str(checkout)):
                        target = "." + target[len(str(checkout)) :]
                    if call_type == "readToolCall":
                        progress(f"Agent           reading {target or 'file'}", started)
                    elif call_type in {"globToolCall", "grepToolCall"}:
                        progress("Agent           searching relevant files", started)
                    elif call_type == "shellToolCall":
                        summary = shell_command_summary(args_info.get("command"), checkout)
                        active_tools[tool_id] = (summary, time.monotonic())
                        progress(f"Agent shell     {summary}", started)
                    else:
                        progress("Agent           inspecting relevant context", started)
                elif event_type == "assistant":
                    message = event.get("message", {})
                    if not isinstance(message, dict) or not isinstance(
                        message.get("content"), list
                    ):
                        continue
                    message_text = "".join(
                        block.get("text", "")
                        for block in message["content"]
                        if isinstance(block, dict) and isinstance(block.get("text"), str)
                    )
                    output_parts.append(message_text)
                    if "timestamp_ms" not in event and message_text:
                        final_assistant = message_text
                    total_chars = sum(map(len, output_parts))
                    if total_chars >= next_progress_chars:
                        progress("Agent           still analyzing the snapshot", started)
                        next_progress_chars += 4000
                elif event_type == "result":
                    if event.get("is_error") or event.get("subtype", "success") != "success":
                        raise RuntimeError("Agent returned an error")
                    final_result = event.get("result")
                    progress(
                        f"Agent           response ready · {event.get('duration_ms', 'unknown')} ms",
                        started,
                    )
            return_code = process.wait()
        finally:
            timer.cancel()
            if process.poll() is None:
                kill_agent()
                process.wait()
            process.stdout.close()
    if return_code != 0:
        raise RuntimeError(f"Cursor exited {return_code}; see {cursor_log_path}")
    if isinstance(final_result, str) and final_result.strip():
        return final_result
    return final_assistant or "".join(output_parts)


def check_followup(answer, current, opened):
    if set(answer) != {"matches", "fixed"} or not all(isinstance(v, list) for v in answer.values()):
        raise ValueError("expected matches and fixed arrays")

    def entry(items, number):
        if type(number) is not int or not 1 <= number <= len(items):
            raise ValueError("unknown finding number")
        return items[number - 1]

    matches = {}
    for pair in answer["matches"]:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("invalid discussion match")
        new, old = pair
        item = entry(current, new)
        prior = entry(opened, old)
        if (
            str(new) in matches
            or prior["id"] in matches.values()
            or item["category"] != prior["category"]
            or item.get("path") != prior.get("path")
        ):
            raise ValueError("conflicting discussion match")
        matches[str(new)] = prior["id"]
    fixed = {entry(opened, number)["id"] for number in answer["fixed"]}
    if len(fixed) != len(answer["fixed"]) or fixed.intersection(matches.values()):
        raise ValueError("conflicting discussion resolutions")
    return {"matches": matches, "fixed": sorted(fixed)}


def recheck_discussions(snapshot, result, checkout, env, ask):
    comments = bot_comments(snapshot["repository"], snapshot["number"], env)
    threads = previous_inline_comments(snapshot, env)
    if threads is None:
        raise ValueError("could not load discussion history")
    opened = [
        item
        for item in discussion_history(comments, threads)
        if not item["ai_resolved"] and (result["audit_required"] or item["category"] == "review")
    ]
    if not opened:
        return {}

    def numbered(items):
        fields = ("category", "path", "line", "outdated", "body")
        return [
            {"number": i, **{k: item[k] for k in fields if k in item}}
            for i, item in enumerate(items, 1)
        ]

    current = list(findings(result))
    print(
        f"[pr-review] rechecking {len(opened)} open discussions against {len(current)} findings",
        file=sys.stderr,
    )
    context = {"pr": snapshot, "current": numbered(current), "open": numbered(opened)}
    (checkout / ".review-snapshot.json").write_text(json.dumps(context, ensure_ascii=False))
    answer = parse_answer(ask())
    return check_followup(answer, current, opened)


def review_main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pr", type=int)
    source.add_argument("--snapshot", type=Path)
    parser.add_argument("--source-repo", help="Local Git repository for a snapshot fixture")
    parser.add_argument("--audit-required", choices=("true", "false"), default="true")
    parser.add_argument("--model", help="Cursor model name; omit to use Cursor's default")
    parser.add_argument("--expected-head-sha")
    parser.add_argument("--expected-base-sha")
    parser.add_argument("--skills-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.pr is not None and args.pr < 1:
        parser.error("--pr must be positive")
    if args.snapshot and not args.source_repo:
        parser.error("--source-repo is required with --snapshot")
    if (args.output_dir / "review_result.json").exists():
        parser.error(
            "output directory already contains review_result.json; use a fresh run directory"
        )

    cursor_key = os.environ.get("CURSOR_API_KEY")
    if not cursor_key:
        parser.error("CURSOR_API_KEY is required")
    safe_env = os.environ.copy()
    safe_env.pop("CURSOR_API_KEY", None)
    audit_required = args.audit_required == "true"
    if args.pr is not None:
        progress(f"Fetching PR #{args.pr} metadata and diff from GitHub API", started)
        snapshot, diff = snapshot_from_github(args.pr, safe_env)
        source_repo = f"https://github.com/{snapshot['repository']}.git"
    else:
        snapshot = json.loads(args.snapshot.read_text())
        source_repo = args.source_repo
        diff = None
    validate_snapshot(snapshot)
    for name, expected in (
        ("head_sha", args.expected_head_sha),
        ("base_sha", args.expected_base_sha),
    ):
        if expected is not None and (not SHA.fullmatch(expected) or snapshot[name] != expected):
            raise ValueError(f"PR {name} changed after the workflow snapshot was fixed")
    progress(
        f"Snapshot fixed   head {snapshot['head_sha'][:12]} · base {snapshot['base_sha'][:12]} · audit {audit_required}",
        started,
    )

    with tempfile.TemporaryDirectory(prefix="pr-review-") as temporary:
        checkout = Path(temporary) / "source"
        progress("Git             preparing temporary checkout", started)
        run(
            ["git", "clone", "--no-checkout", "--filter=blob:none", source_repo, str(checkout)],
            env=safe_env,
        )
        if args.pr is not None:
            progress("Git             fetching PR head and verifying SHA", started)
            run(["git", "fetch", "origin", f"refs/pull/{args.pr}/head"], cwd=checkout, env=safe_env)
            if (
                run(["git", "rev-parse", "FETCH_HEAD"], cwd=checkout, env=safe_env).strip()
                != snapshot["head_sha"]
            ):
                raise ValueError("PR head changed during fetch")
        for sha in (snapshot["base_sha"], snapshot["head_sha"]):
            progress(f"Git             checking commit {sha[:12]}", started)
            run(["git", "cat-file", "-e", f"{sha}^{{commit}}"], cwd=checkout, env=safe_env)
        progress("Git             checking out fixed head and preparing diff", started)
        run(
            ["git", "-c", "core.hooksPath=/dev/null", "checkout", "--detach", snapshot["head_sha"]],
            cwd=checkout,
            env=safe_env,
        )
        if diff is None:
            merge_base = run(
                ["git", "merge-base", snapshot["base_sha"], snapshot["head_sha"]],
                cwd=checkout,
                env=safe_env,
            ).strip()
            if not SHA.fullmatch(merge_base):
                raise ValueError(f"invalid merge-base: {merge_base!r}")
            diff = run(
                ["git", "diff", "--no-ext-diff", merge_base, snapshot["head_sha"]],
                cwd=checkout,
                env=safe_env,
            )
        if not diff.strip() or not diff.startswith("diff --git "):
            raise ValueError("empty or invalid diff")
        context = {"pr": snapshot, "audit_required": audit_required}
        (checkout / ".review-snapshot.json").write_text(json.dumps(context, indent=2))
        (checkout / ".review.diff").write_text(diff)
        # PR-controlled Cursor config must not relax the trusted review tool policy.
        project_cursor_config = checkout / ".cursor"
        if project_cursor_config.is_symlink() or project_cursor_config.is_file():
            project_cursor_config.unlink()
        elif project_cursor_config.exists():
            shutil.rmtree(project_cursor_config)
        project_cursor_config.mkdir()
        installed_skills = []
        if args.skills_dir:
            if not args.skills_dir.is_dir():
                raise ValueError(f"skills directory does not exist: {args.skills_dir}")
            skills_source = args.skills_dir.resolve(strict=True)
            for root, directories, files in os.walk(skills_source, followlinks=False):
                for name in (*directories, *files):
                    candidate = Path(root) / name
                    if not candidate.is_symlink():
                        continue
                    target = candidate.resolve(strict=True)
                    if not target.is_relative_to(skills_source) or target in candidate.parents:
                        raise ValueError(f"invalid skill symlink: {candidate} -> {target}")
            skills_root = project_cursor_config / "skills" / "cannbot"
            for skill_file in sorted(skills_source.rglob("SKILL.md")):
                skill_parent = skill_file.parent
                relative_parent = skill_parent.relative_to(skills_source)
                destination = skills_root / relative_parent
                shutil.copytree(skill_parent, destination, dirs_exist_ok=True)
                installed_skills.append(skill_file.relative_to(skills_source).as_posix())
            if not installed_skills:
                raise ValueError(f"no SKILL.md files found in {args.skills_dir}")
            progress(
                f"Skills          installed CANNBot commit from {args.skills_dir} · {len(installed_skills)} skills",
                started,
            )
        cursor_permissions = {
            "permissions": {
                "allow": ["Read(**)"],
                "deny": ["Write(**)", "Shell(*)", "WebFetch(*)", "Mcp(*:*)"],
            }
        }
        (project_cursor_config / "cli.json").write_text(json.dumps(cursor_permissions, indent=2))
        primary, recheck_prompt = PROMPT.read_text().split("\n---\n", 1)
        instruction = (
            primary
            + "\n\nReview this fixed snapshot. Read .review-snapshot.json and .review.diff first. "
            "Use this checkout only for necessary read-only context. Do not use shell, web, or MCP tools. "
            "Return the JSON to stdout.\n"
        )
        cursor_env = safe_env.copy()
        cursor_env.pop("GH_TOKEN", None)
        cursor_env.pop("GITHUB_TOKEN", None)
        cursor_env["CURSOR_API_KEY"] = cursor_key
        cursor_home = Path(temporary) / "cursor-home"
        (cursor_home / ".cursor").mkdir(parents=True)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if installed_skills:
            (args.output_dir / "skills-installed.txt").write_text(
                "\n".join(installed_skills) + "\n"
            )
        cursor_cli_config = {
            "version": 1,
            "editor": {"vimMode": False},
            **cursor_permissions,
            "sandbox": {
                "readBoundary": "workspace",
            },
        }
        (cursor_home / ".cursor" / "cli-config.json").write_text(
            json.dumps(cursor_cli_config, indent=2)
        )
        cursor_env["HOME"] = str(cursor_home)
        model_label = args.model or "default"
        progress(
            f"Agent           starting read-only review · shell/web/MCP/write denied · model {model_label}",
            started,
        )
        command = [
            "agent",
            "-p",
            "--trust",
            "--mode=ask",
            "--output-format",
            "stream-json",
            "--stream-partial-output",
        ]
        if args.model:
            command.extend(["--model", args.model])

        def ask(prompt, name, timeout):
            progress(f"Agent           {name} · model {model_label}", started)
            return run_cursor(
                [*command, prompt],
                checkout,
                cursor_env,
                args.output_dir / f"{name}.log.txt",
                started,
                timeout,
            )

        cursor_output = ask(instruction, "cursor", 600)
        (args.output_dir / "review_result.raw.txt").write_text(cursor_output)
        progress("Validator       parsing and checking response", started)
        result = parse_answer(cursor_output)
        validate_result(result, snapshot, audit_required, diff)
        if args.pr is not None:
            try:
                result["followup"] = recheck_discussions(
                    snapshot,
                    result,
                    checkout,
                    safe_env,
                    lambda: ask(recheck_prompt, "recheck", 120),
                )
            except Exception as exc:
                # A failed optional recheck must never discard the validated audits or findings.
                progress(f"Recheck         incomplete ({type(exc).__name__}: {exc})", started)
                result["followup"] = {"incomplete": True}
        skills_used = result.get("skills_used", [])
        used_text = ", ".join(f"{skill['path']} ({skill['reason']})" for skill in skills_used)
        progress("Skills          used: " + (used_text if used_text else "none reported"), started)
        if args.pr is not None:
            progress("GitHub          rechecking PR snapshot for updates", started)
            current, _ = snapshot_from_github(args.pr, safe_env)
            if current != snapshot:
                raise ValueError("PR snapshot changed during review; result is stale")
        (args.output_dir / "review_result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        )
        (args.output_dir / "snapshot.json").write_text(
            json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n"
        )
        progress(
            f"Complete        validated result saved · {args.output_dir / 'review_result.json'}",
            started,
        )


def check_current_pr(repo, number, head, base):
    current = gh_json(f"repos/{repo}/pulls/{number}")
    if current["head"]["sha"] != head or current["base"]["sha"] != base:
        raise ValueError("PR changed before review publication")


def update_comment(repo, number, existing, body):
    if existing and existing["body"] == body:
        return existing["html_url"]
    if existing:
        method, path = "PATCH", f"issues/comments/{existing['id']}"
    else:
        method, path = "POST", f"issues/{number}/comments"
    comment = gh_json("--method", method, f"repos/{repo}/{path}", "-f", f"body={body}")
    return comment["html_url"]


def post_inline(repo, number, head, item, body):
    """Publish one discussion so a rejected location cannot discard other findings."""
    payload = {
        "commit_id": head,
        "path": item["path"],
        "line": item["line"],
        "side": "RIGHT",
        "body": body,
    }
    response = subprocess.run(
        ["gh", "api", "--method", "POST", "--input", "-", f"repos/{repo}/pulls/{number}/comments"],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
    )
    if response.returncode and "HTTP 422" in response.stderr:
        print("[pr-review] inline comment rejected, using the PR discussion", file=sys.stderr)
        return None
    response.check_returncode()
    return json.loads(response.stdout)["html_url"]


def findings(result):
    for category in ("security", "copyright"):
        check = result[f"{category}_audit"]
        if check.get("recommendation") in ("deny", "manual"):
            for item in check["evidence"] or [{"note": check["rationale"]}]:
                yield {**item, "category": category, "body": item["note"]}
    yield from result["review"]["inline_comments"]
    for item in result["review"]["cross_cutting"]:
        title = f"**{item['title']}** — " if item["title"] else ""
        paths = item["related_paths"]
        yield {
            "category": "review",
            "severity": item["severity"],
            "path": paths[0] if len(paths) == 1 and isinstance(paths[0], str) else None,
            "body": title + item["detail"],
        }


def discussion_link(item, url, *, inline=True):
    path = " ".join((item.get("path") or "").split()).replace("`", "")
    line = f":{item['line']}" if inline and item.get("line") and not item.get("outdated") else ""
    location = f"`{path}{line}` " if path else ""
    return f"{location}[查看讨论]({url})"


def matching_discussion(previous, item, match_id):
    for old in previous:
        if (
            old.get("resolved")
            or old["ai_resolved"]
            or old["category"] != item["category"]
            or old.get("path") != item.get("path")
        ):
            continue
        if match_id:
            if old["id"] == match_id:
                return old
        elif old["body"].strip() == item["body"].strip() and (
            "line" not in old or old["line"] == item.get("line") or old["outdated"]
        ):
            return old
    return None


def publish_findings(repo, number, head, result, comments, cached_checks):
    # Re-read GitHub after the model run. Only GitHub supplies discussion URLs.
    threads = previous_inline_comments(
        {"repository": repo, "number": number}, include_resolved=True
    )
    followup = result.get("followup", {})
    incomplete = (
        threads is None or result["review"].get("incomplete") or followup.get("incomplete", False)
    )
    links = {
        "security": [],
        "copyright": [],
        "review": [],
        "resolved": [],
        "fixed_ids": [],
        "incomplete": incomplete,
    }
    if threads is None:
        card = review_card(comments)
        if card and "[查看讨论](" in card["body"]:
            # Without thread state a retry could duplicate every open discussion.
            links["retained"] = retained_discussions(card, cached_checks)
            return links
    previous = discussion_history(comments, threads or [])
    active_urls = set()
    seen = set()
    for index, item in enumerate(findings(result), 1):
        category, path, line = item["category"], item.get("path"), item.get("line")
        label = (
            "🟠 **[REVIEW][{}]**".format(item["severity"].upper())
            if category == "review"
            else f"🔴 **[{category.upper()}]**"
        )
        body = f"{label} {item['body'].strip()}"
        key = (category, path, line, item["body"].strip())
        if key in seen:
            continue
        seen.add(key)
        match_id = followup.get("matches", {}).get(str(index))
        match = matching_discussion(previous, item, match_id)
        if match:
            url, inline = match["url"], "line" in match
        else:
            url = post_inline(repo, number, head, item, body) if path and line else None
            inline = bool(url)
            if not url:
                location = f"`{path}` " if path else ""
                fallback = f"{FINDING_MARKER}\n{label} {location}{item['body'].strip()}"
                url = update_comment(repo, number, None, fallback)
        if url not in active_urls:
            links[category].append(discussion_link(item, url, inline=inline))
            active_urls.add(url)

    fixed = set() if incomplete else set(followup.get("fixed", []))
    for old in previous:
        if old["url"] in active_urls or f"]({old['url']})" in cached_checks:
            continue
        link = discussion_link(old, old["url"])
        if old.get("resolved"):
            links["resolved"].append(f"人工确认解决 · {link}")
        elif old["ai_resolved"] or old["id"] in fixed:
            links["resolved"].append(f"AI 复核通过 · {link}")
            links["fixed_ids"].append(old["id"])
        else:
            links["review"].append(link)
    return links


def render_checks(result, links):
    labels = {"allow": "✅ PASS", "deny": "❌ FAILED", "manual": "⚠️ MANUAL"}
    lines = []
    for name in ("security", "copyright"):
        decision = result[f"{name}_audit"]["recommendation"]
        lines.append(f"- {name.title()} Check {labels[decision]}")
        lines.extend(f"  - {link}" for link in links[name])
    return "\n".join(lines)


def retained_discussions(card, cached_checks=""):
    if not card:
        return ""
    displayed = set()
    lines = []
    for line in card["body"].splitlines():
        link = re.search(r"\[查看讨论\]\(([^)]+)\)$", line)
        if link and link[1] not in displayed and link[0] not in cached_checks:
            lines.append(line.strip())
            displayed.add(link[1])
        elif line.startswith("<!-- pr-review-agent:fixed "):
            lines.append(line)
    if not lines:
        return ""
    return (
        "\n\n<details>\n<summary>上次审查的讨论</summary>\n\n" + "\n".join(lines) + "\n\n</details>"
    )


def incomplete_review(repo):
    return f"{REVIEW_SECTION} · ⚠️ INCOMPLETE · [Review run]({workflow_url(repo)})"


def render_review(links, repo):
    title = REVIEW_SECTION
    if links["incomplete"]:
        title = incomplete_review(repo)
    elif not links["review"]:
        title += " · ✅ PASS"
    lines = [title]
    lines.extend(f"- 🟠 待处理 · {link}" for link in links["review"])
    if links["resolved"]:
        lines.extend(
            ["", "<details>", f"<summary>✅ Resolved（{len(links['resolved'])}）</summary>", ""]
        )
        lines.extend(f"- {link}" for link in links["resolved"])
        lines.extend(["", "</details>"])
    if links["fixed_ids"]:
        lines.append(f"<!-- pr-review-agent:fixed {' '.join(sorted(links['fixed_ids']))} -->")
    return "\n".join(lines) + links.get("retained", "")


def publish_audit(repo, number, head, base, result=None, *, allowed_by=None, audit_required=True):
    if result is not None:
        audit_required = result["audit_required"]
    comments = bot_comments(repo, number)
    card = review_card(comments)
    marker = f"{AUDIT_MARKER}{head} -->"
    old = card["body"] if card and card["body"].startswith(marker) else ""
    details = old.partition("\n\n")[2]
    check_current_pr(repo, number, head, base)
    status = None
    approver = allowed_by
    checks = ""
    if not allowed_by and not audit_required:
        approval = recorded_approval(repo, number, head, base)
        if not approval:
            raise ValueError("missing prior audit approval for this snapshot")
        approver = approval["approved_by"]
        checks = details.partition(REVIEW_SECTION)[0].rstrip()
        if not checks and not approver:
            checks = "- Security Check ✅ PASS\n- Copyright Check ✅ PASS"
    if allowed_by:
        status = "success", f"manually allowed by @{allowed_by}"
        if not details and card:
            details = retained_discussions(card).lstrip()
            if details:
                details = f"{REVIEW_SECTION}\n\n{details}"
    elif result is None:
        if audit_required:
            status = "error", "security=manual copyright=manual"
            checks = "- Security Check ⚠️ INCOMPLETE\n- Copyright Check ⚠️ INCOMPLETE"
        details = f"{checks}\n\n{incomplete_review(repo)}".lstrip()
        details += retained_discussions(card, checks)
    else:
        links = publish_findings(repo, number, head, result, comments, checks)
        if audit_required:
            sec = result["security_audit"]["recommendation"]
            copy = result["copyright_audit"]["recommendation"]
            status = audit_state(sec, copy), f"security={sec} copyright={copy}"
            checks = render_checks(result, links)
        details = f"{checks}\n\n{render_review(links, repo)}".lstrip()

    if status and not allowed_by:
        # An automated run may have started before a maintainer issued /allow.
        approval = recorded_approval(repo, number, head, base)
        if approval and approval["approved_by"]:
            approver, status = approval["approved_by"], None
            if not card:
                card = review_card(bot_comments(repo, number))

    title = f"### Security Audit · `{head[:8]}`"
    if approver:
        title += f" · ✅ Allowed by @{approver}"
    body = f"{marker}\n{title}\n\n{details}".rstrip()
    check_current_pr(repo, number, head, base)
    url = update_comment(repo, number, card, body)
    if status:
        post_audit_status(repo, number, head, base, *status)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as stream:
            stream.write(f"[PR Review]({url})\n")


def gate_main():
    """Check NPU CI admission or record a permission-checked /allow for the current head."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pr", type=int, required=True)
    parser.add_argument("--expected-head-sha", required=True)
    parser.add_argument("--allow-by")
    args = parser.parse_args()
    repo = os.environ["GITHUB_REPOSITORY"]
    pr = gh_json(f"repos/{repo}/pulls/{args.pr}")
    head, base = pr["head"]["sha"], pr["base"]["sha"]
    if head != args.expected_head_sha:
        raise ValueError("PR head changed before NPU CI admission")
    if args.allow_by:
        publish_audit(repo, args.pr, head, base, allowed_by=args.allow_by)
        return
    if not recorded_approval(repo, args.pr, head):
        raise ValueError(
            "NPU CI requires both checks to pass or a maintainer's /allow for this PR head"
        )
    print(f"Trusted PR Security Audit passed for PR #{args.pr} at {head}")


def publish_main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--result", type=Path)
    source.add_argument("--incomplete", action="store_true")
    parser.add_argument("--pr", required=True, type=int)
    parser.add_argument("--expected-head-sha", required=True)
    parser.add_argument("--expected-base-sha", required=True)
    parser.add_argument("--audit-required", choices=("true", "false"), required=True)
    args = parser.parse_args()

    repo = os.environ["GITHUB_REPOSITORY"]
    head, base = args.expected_head_sha, args.expected_base_sha
    required = args.audit_required == "true"
    if args.incomplete:
        publish_audit(repo, args.pr, head, base, audit_required=required)
        return

    result = json.loads(args.result.read_text(encoding="utf-8"))
    snapshot = result["pr"]
    if snapshot["number"] != args.pr:
        raise ValueError("review result PR number does not match the requested PR")
    if snapshot["head_sha"] != head or snapshot["base_sha"] != base:
        raise ValueError("review result SHA does not match the workflow snapshot")

    if result.get("schema_version") != 2 or result.get("audit_required") is not required:
        raise ValueError("unexpected audit schema or mode")
    validate_audits(result, required)
    publish_audit(repo, args.pr, head, base, result)


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: pr_review.py {prepare|review|publish|gate} [args...]")
    command = sys.argv[1]
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    if command == "prepare":
        prepare_main()
    elif command == "review":
        review_main()
    elif command == "publish":
        publish_main()
    elif command == "gate":
        gate_main()
    else:
        raise SystemExit(f"unknown command: {command}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"pr_review failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
