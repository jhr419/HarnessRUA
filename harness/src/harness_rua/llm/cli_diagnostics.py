"""Classify public CLI failure signals without scanning generated action content."""

import json
import re

from harness_rua.llm.redaction import redact

_HTTP = r"\b(?:http(?:/[\d.]+)?\s+|status(?:_code)?[:=\s]+)"
_RULES = {
    "policy_rejection": r"invalid prompt.{0,150}(?:flagged|usage policy)|content_policy_violation|policy_violation",
    "websocket_error": r"responses_websocket|failed to connect to.{0,80}websocket|websocket.{0,80}(?:error|failed|closed|disconnect)",
    "model_list_refresh_timeout": r"(?:refresh|fetch|list).{0,60}models?.{0,80}(?:timed? ?out|timeout)|models?.{0,40}refresh.{0,80}(?:timed? ?out|timeout)",
    "rate_limit": _HTTP + r"429\b|rate[ _-]?limit|too many requests",
    "timeout": r"timed? ?out|deadline exceeded|timeout",
    "authentication": _HTTP + r"401\b|unauthorized|not logged in|login required|authentication",
    "network": _HTTP
    + r"50[234]\b|connection|network|stream disconnected|dns error|bad gateway|service unavailable|gateway timeout",
    "request_blocked": r"request blocked",
}
_PATTERNS = {name: re.compile(pattern, re.I) for name, pattern in _RULES.items()}


def clean(text):
    return redact(re.sub(r"data:image/[^;,]+;base64,[A-Za-z0-9+/=]+", "[image]", text))


def classify(text):
    if re.search(r"CLI (?:deadline exceeded|subprocess timed out|request timed out)", text, re.I):
        return "timeout"
    return next((k for k, pattern in _PATTERNS.items() if pattern.search(text)), None)


def diagnostics(stdout, stderr, codex):
    # Keep only transport errors from JSONL. Public decision text is logged separately.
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
                "response.failed",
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
                    "type": row.get("type", "error"),
                    "message": clean(str(message))[:1500],
                    "code": clean(str(detail.get("code", row.get("code", ""))))[:120],
                }
            )
    err = clean(stderr)
    signals = set()
    has_error = False
    for line in err.splitlines():
        if re.search(r"\b(?:ERROR|FATAL|PANIC)\b|^error:", line):
            has_error = True
        if line.lstrip().startswith("WARNING:"):
            continue
        signal = classify(line)
        if signal:
            signals.add(signal)
            has_error = True
    return {
        "stdout": events if codex else clean(stdout)[-8192:],
        "stderr": err[-8192:],
        "stderr_signals": [k for k in _RULES if k in signals],
        "stderr_error": has_error,
        "stderr_truncated": len(err) > 8192,
    }


def failure_kind(data):
    if data.get("timed_out"):
        return "timeout"
    out = data["stdout"]
    if isinstance(out, list):
        for event in reversed(out):
            kind = classify(f"{event.get('code', '')} {event.get('message', '')}")
            if kind:
                return kind
    signals = data.get("stderr_signals") or []
    if signals:
        return signals[0]
    return classify(data["stderr"]) or (
        "cli_abnormal_output" if data.get("exit_code") == 0 else "cli_exit"
    )
