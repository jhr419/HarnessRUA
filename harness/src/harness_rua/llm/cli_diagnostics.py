"""Keep public CLI failure signals separate from model-generated content."""

import json
import re

from harness_rua.llm.redaction import redact


def clean(text):
    return redact(re.sub(r"data:image/[^;,]+;base64,[A-Za-z0-9+/=]+", "[image]", text))


def classify(text):
    for code, pattern in (
        (
            "policy_rejection",
            r"invalid prompt.{0,150}(?:flagged|usage policy)|content_policy_violation|policy_violation",
        ),
        ("rate_limit", r"\b429\b|rate[ _-]?limit|too many requests"),
        ("timeout", r"timed? ?out|deadline exceeded|timeout"),
        ("authentication", r"unauthorized|not logged in|login required|authentication|\b401\b"),
        ("network", r"connection|network|stream disconnected|\b50[234]\b|dns error"),
        ("request_blocked", r"request blocked"),
    ):
        if re.search(pattern, text, re.I | re.S):
            return code
    return None


def diagnostics(stdout, stderr, codex):
    # Never store raw provider events or interpret action text as transport errors.
    events = []
    if codex:
        for line in stdout.splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                if line.strip():
                    events.append({"type": "plain_error", "message": clean(line)[:1500]})
                continue
            if not isinstance(row, dict):
                events.append({"type": "invalid_event", "message": "Expected an event object"})
                continue
            if row.get("type") not in (
                "turn.failed",
                "error",
                "turn.cancelled",
                "turn.aborted",
            ) and not row.get("error"):
                continue
            error = row.get("error")
            detail = error if isinstance(error, dict) else {}
            message = (
                detail.get("message")
                or row.get("message")
                or (error if isinstance(error, str) else "")
            )
            events.append(
                {
                    "type": row["type"],
                    "message": clean(str(message))[:1500],
                    "code": clean(str(detail.get("code", row.get("code", ""))))[:120],
                }
            )
    err = clean(stderr)
    return {
        "stdout": events if codex else clean(stdout)[-8192:],
        "stderr": err[-8192:],
        "stderr_error": any(
            re.search(r"\b(?:ERROR|FATAL|PANIC)\b|^error:", line) or classify(line)
            for line in err.splitlines()
            if not line.lstrip().startswith("WARNING:")
        ),
        "stderr_truncated": len(err) > 8192,
    }


def failure_kind(data):
    out = data["stdout"]
    if isinstance(out, list):
        for event in reversed(out):
            code = classify(event.get("code", "") + " " + event["message"])
            if code:
                return code
    else:
        code = classify(out)
        if code:
            return code
    return classify(data["stderr"]) or "cli_exit"
