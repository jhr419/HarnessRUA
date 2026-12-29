"""Keep transport signals separate from model text in LLMCallEvent."""

import json
import re

from harness_rua.llm.redaction import redact

HTTP = r'\b(?:HTTP(?:/\d+(?:\.\d+)?)?|(?:response[ _-]?)?status(?:[ _-]?code)?)["\s:=]+'
ERROR = re.compile(r"\b(?:ERROR|FATAL|PANIC)\b", re.I)
RECONNECTING = re.compile(r"^Reconnecting\.\.\.\s+\d+/\d+", re.I)
WS_FALLBACK_OUT = re.compile(r"^Falling back from WebSockets to HTTPS transport\.", re.I)
WS_FALLBACK_ERR = re.compile(
    r"codex_api::endpoint::responses_websocket:.*failed to connect to Responses WebSocket", re.I
)
BG_MODEL_REFRESH = re.compile(
    r"codex_models_manager::manager:.*failed to refresh available models", re.I
)


BG_MODEL_CACHE_EOF = re.compile(
    r"(?:\d{4}-\d\d-\d\dT[\d:.]+Z\s+)?ERROR\s+codex_models_manager::manager:\s+"
    r"failed to load models cache: EOF while parsing a (?:value|string) at line \d+ column \d+"
)


def _valid_decision(text):
    # Check the DECIDE envelope only. Tool availability and argument semantics
    # are always enforced again by the engine before dispatch.
    def invalid_number(value):
        raise ValueError(value)

    try:
        value = json.loads(text, parse_constant=invalid_number)
    except (ValueError, TypeError, RecursionError):
        return False
    return (
        isinstance(value, dict)
        and {"action", "args"} <= set(value) <= {"action", "args", "thought"}
        and isinstance(value["action"], str)
        and bool(value["action"].strip())
        and isinstance(value["args"], list)
        and isinstance(value.get("thought", ""), str)
    )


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


def diagnostics(stdout, stderr, codex, *, exit_code=None, decision_text=None):
    final_message = None
    tag = ""
    events = []
    warnings = []
    failed = False
    completed = False
    reconnecting = False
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
        if tag == "turn.started":
            completed, final_message = False, None
        if tag == "turn.completed":
            completed = row.get("status", "completed") == "completed"
        err = row.get("error")
        item = row.get("item") or {}
        if (
            tag == "item.completed"
            and isinstance(item, dict)
            and item.get("type") in {"agent_message", "assistant_message"}
        ):
            final_message = item.get("text")
        if isinstance(item, dict) and (
            item.get("type") == "error" or item.get("status") == "failed"
        ):
            err = item
        bad = bool(
            err
            or row.get("is_error")
            or tag.split(".")[-1] in ("error", "failed", "cancelled", "aborted", "failure")
        )
        msg = ""
        if bad:
            detail = err if isinstance(err, dict) else {}
            msg = clean(
                str(
                    detail.get("message")
                    or row.get("message")
                    or err
                    or row.get("result", "")
                )
            )[:1500]
        transient_reconnect = codex and tag == "error" and bool(RECONNECTING.match(msg))
        ws_fallback = (
            codex and tag == "item.completed" and bad and bool(WS_FALLBACK_OUT.match(msg))
        )
        if codex or bad:
            event = dict(type=clean(tag)[:100])
            if bad:
                detail = err if isinstance(err, dict) else {}
                event.update(
                    message=msg,
                    code=clean(str(detail.get("code", row.get("code", ""))))[:120],
                )
            events.append(event)
        if transient_reconnect:
            reconnecting = True
            warnings.append(dict(source="stdout", kind="reconnecting", message=msg))
        elif ws_fallback:
            reconnecting = True
            warnings.append(dict(source="stdout", kind="websocket_fallback", message=msg))
        else:
            failed |= bad
    if reconnecting and not completed:
        failed = True
    err = clean(stderr)
    stderr_bad = False
    for line in err.splitlines():
        if (
            codex
            and BG_MODEL_CACHE_EOF.fullmatch(line.strip())
            and exit_code == 0
            and tag == "turn.completed"
            and completed
            and not failed
            and isinstance(final_message, str)
            and isinstance(decision_text, str)
            and final_message.strip() == decision_text.strip()
            and _valid_decision(decision_text)
        ):
            warnings.append(dict(source="stderr", kind="model_cache_eof", message=line[:500]))
            continue
        if codex and completed and BG_MODEL_REFRESH.search(line):
            warnings.append(
                dict(source="stderr", kind="model_list_refresh_timeout", message=line[:500])
            )
            continue
        if codex and completed and WS_FALLBACK_ERR.search(line):
            warnings.append(dict(source="stderr", kind="websocket_fallback", message=line[:500]))
            continue
        if ERROR.search(line) or (not re.search(r"\bWARN(?:ING)?\b", line) and classify(line)):
            stderr_bad = True
    return dict(
        stdout=events if codex or failed else clean(stdout)[-8192:],
        stdout_error=failed,
        stderr=err[-8192:],
        stderr_truncated=len(err) > 8192,
        stderr_error=stderr_bad,
        transport_warnings=warnings,
    )


def failure_kind(data):
    if isinstance(data["stdout"], list):
        for event in reversed(data["stdout"]):
            code = classify(event.get("code", "") + " " + event.get("message", ""))
            if code:
                return code
    return classify(data["stderr"]) or "cli_exit"
