"""Keep transport signals separate from model text in LLMCallEvent."""

import json
import re

from harness_rua.llm.redaction import redact

HTTP = r'\b(?:HTTP(?:/\d+(?:\.\d+)?)?|(?:response[ _-]?)?status(?:[ _-]?code)?)["\s:=]+'
ERROR = re.compile(r"\b(?:ERROR|FATAL|PANIC)\b", re.I)


def clean(text):
    return redact(re.sub(r"data:image/[^;,]+;base64,[A-Za-z0-9+/=]+", "[image]", text))


def classify(text):
    for code, pattern in (
        (
            "policy_rejection",
            r"invalid prompt|usage policy|(?:content_)?policy_violation|request blocked",
        ),
        (
            "model_list_refresh_timeout",
            r"(?:model[s _-]*(?:list|cache)|refresh.{0,40}models?).{0,120}(?:timeout|timed out|deadline)|(?:timeout|timed out).{0,80}model list",
        ),
        ("rate_limit", HTTP + r"429\b|rate[ _-]?limit|too many requests"),
        (
            "authentication",
            HTTP + r"(?:401|403)\b|unauthorized|not logged in|login required|authentication failed",
        ),
        ("websocket_error", r"web[ _-]?socket|\bwss?://"),
        ("timeout", r"timed? ?out|deadline exceeded|timeout"),
        (
            "network",
            HTTP
            + r"50[0-4]\b|connection (?:reset|refused|closed)|network error|stream disconnected|dns error|TLS handshake",
        ),
    ):
        if re.search(pattern, text, re.I):
            return code
    return None


def diagnostics(stdout, stderr, codex):
    events = []
    failed = False
    for line in stdout.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            if codex or ERROR.match(line) or classify(line):
                failed = True
                events.append(dict(type="plain_error", message=clean(line)[:1500]))
            continue
        if not isinstance(row, dict):
            failed |= codex
            continue
        tag = str(row.get("type", ""))
        err = row.get("error")
        item = row.get("item") or {}
        if isinstance(item, dict) and (
            item.get("type") == "error" or item.get("status") == "failed"
        ):
            err = item
        bad = bool(
            err
            or row.get("is_error")
            or tag.split(".")[-1] in ("error", "failed", "cancelled", "aborted", "failure")
        )
        if codex or bad:
            event = dict(type=clean(tag)[:100])
            if bad:
                detail = err if isinstance(err, dict) else {}
                event.update(
                    message=clean(
                        str(
                            detail.get("message")
                            or row.get("message")
                            or err
                            or row.get("result", "")
                        )
                    )[:1500],
                    code=clean(str(detail.get("code", row.get("code", ""))))[:120],
                )
            events.append(event)
        failed |= bad
    err = clean(stderr)
    return dict(
        stdout=events if codex or failed else clean(stdout)[-8192:],
        stdout_error=failed,
        stderr=err[-8192:],
        stderr_truncated=len(err) > 8192,
        stderr_error=any(
            ERROR.search(line) or (not re.search(r"\bWARN(?:ING)?\b", line) and classify(line))
            for line in err.splitlines()
        ),
    )


def failure_kind(data):
    if isinstance(data["stdout"], list):
        for event in reversed(data["stdout"]):
            code = classify(event.get("code", "") + " " + event.get("message", ""))
            if code:
                return code
    return classify(data["stderr"]) or "cli_exit"
