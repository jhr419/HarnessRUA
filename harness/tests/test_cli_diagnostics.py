import json
import sys

import pytest

from harness_rua.core.event_log import EventLogger
from harness_rua.llm import cli_backends
from harness_rua.llm.cli_backends import CLIInfrastructureError, CodexCLIClient


@pytest.mark.parametrize(
    "kind,detail,status",
    [
        (
            "policy_rejection",
            "partialInvalid prompt: your prompt was flagged as potentially violating our usage policy.",
            1,
        ),
        (
            "policy_rejection",
            "Invalid prompt: your prompt was flagged as potentially violating our usage policy.",
            0,
        ),
        ("rate_limit", "429 Too Many Requests", 1),
        ("network", "connection reset", 1),
        ("timeout", "request timed out", 1),
        ("timeout", "hang", 1),
        ("model_json", "bad json", 0),
        ("ok", "warning", 0),
        ("rate_limit", "429 Too Many Requests", 0),
        ("timeout", "stderr timeout", 0),
    ],
)
def test_transport_events(tmp_path, monkeypatch, kind, detail, status):
    monkeypatch.setattr(cli_backends, "_sandbox", lambda command, scratch: command)
    binary = tmp_path / "stub"
    binary.write_text(
        "#!"
        + sys.executable
        + "\n"
        + f"kind={kind!r}\ndetail={detail!r}\nstatus={status}\n"
        + r"""
import json,sys,time
sys.stdin.read()
print("WARNING: PATH aliases token=not-for-logs",file=sys.stderr,flush=True)
if detail=="stderr timeout":
    print("ERROR request timed out", file=sys.stderr)
elif kind not in ("ok","model_json"):
    print(json.dumps({"type":"error","message":detail}),flush=True)
if detail=="hang":time.sleep(5)
if kind in ("ok","model_json") or (status==0 and kind!="policy_rejection"):
    print(json.dumps({"type":"item.completed","item":{"type":"agent_message","text":'{"ok":true}' if kind!="model_json" else "not json"}}))
else:
    print(json.dumps({"type":"turn.failed","error":{"message":detail}}))
sys.exit(status)
"""
    )
    binary.chmod(0o700)
    logger = EventLogger(tmp_path / "trajectories" / "trace.jsonl")
    client = CodexCLIClient(
        binary=str(binary), logger=logger, timeout=0.8 if detail == "hang" else 4
    )

    def call():
        return client.complete([{"role": "user", "content": "Test"}], purpose="agent_decision")

    try:
        if kind == "ok":
            assert call() == {"ok": True}
        else:
            with pytest.raises(ValueError if kind == "model_json" else CLIInfrastructureError):
                call()
        raw = logger.events[-1]["raw_response"]
        assert len(logger.events) == 1
        if raw["stdout"]:
            assert raw["stdout"][0]["message"] == detail
        if kind not in ("model_json", "ok"):
            assert raw["response_discarded"] and "parsed" not in raw
        assert "PATH aliases" in raw["stderr"] and "not-for-logs" not in json.dumps(raw)
        assert raw.get("failure_kind", "ok") == kind
        assert raw.get("infra_crash", False) == (kind not in ("model_json", "ok"))
    finally:
        logger.close()


def test_libero_scope():
    from harness_rua.adapters.libero_adapter import LiberoEnvAdapter
    from harness_rua.llm.prompt_loader import render

    guide = render(LiberoEnvAdapter.agent_guide)
    assert "LIBERO robot simulation" in guide and "Harness validates" in guide
    assert all("LIBERO robot simulation" not in render(k) for k in ("agent", "execution"))


def test_recovered_action_never_dispatched(tmp_path, monkeypatch):
    from harness_rua.adapters.agent import ScriptedAdapter
    from harness_rua.core.engine import HarnessEngine
    from harness_rua.core.world_state import WorldState

    monkeypatch.setattr(cli_backends, "_sandbox", lambda command, scratch: command)
    binary = tmp_path / "stub"
    binary.write_text(
        "#!"
        + sys.executable
        + "\n"
        + r"""
import sys,json
from pathlib import Path
sys.stdin.read()
print(json.dumps({"type":"error","message":"429 Too Many Requests"}))
action={"thought":"Transfer.","action":{"kind":"call_tools","calls":[{"name":"pick_place","arguments":{"target":"item","destination":"counter"}}]}}
Path("output.txt").write_text(json.dumps(action))
print(json.dumps({"type":"turn.completed"}))
"""
    )
    binary.chmod(0o700)
    logger = EventLogger(tmp_path / "test.jsonl", bundle_root=tmp_path)
    client = CodexCLIClient(binary=str(binary), logger=logger, timeout=5)
    engine = HarnessEngine(
        ScriptedAdapter(),
        None,
        WorldState(instruction="transfer"),
        logger,
        client,
        experiment="M11",
    )
    try:
        with pytest.raises(CLIInfrastructureError):
            engine.run()
        assert client.calls == 1 and engine.errors == 0
        assert not engine.adapter.calls
        assert not any(
            e["type"] == "ToolCallEvent" or e.get("action") in ("accepted", "decision", "invalid")
            for e in logger.events
        )
    finally:
        logger.close()


@pytest.mark.parametrize(
    "text,kind",
    [
        ("2026-12-23T12:41:49.404502Z", None),
        ("2026-12-23T12:59:51.205024Z", None),
        ("pid 502", None),
        ("502 ms", None),
        ("429", None),
        ("pid 401", None),
        ("HTTP/1.1 503", "network"),
        ("status_code=401", "authentication"),
        ("http 429", "rate_limit"),
        (
            "ERROR codex_api::endpoint::responses_websocket: failed to connect to Responses WebSocket stage=Unknown",
            "websocket_error",
        ),
        (
            "ERROR failed to refresh available models: request timed out",
            "model_list_refresh_timeout",
        ),
        ("failed to refresh models: timeout\nCLI deadline exceeded", "timeout"),
    ],
)
def test_classify(text, kind):
    from harness_rua.llm.cli_diagnostics import classify

    assert classify(text) == kind


@pytest.mark.parametrize(
    "detail,code,expected",
    [
        (
            "ERROR failed to refresh available models: request timed out",
            0,
            "model_list_refresh_timeout",
        ),
        ("ERROR failed to connect to Responses WebSocket", 0, "websocket_error"),
        ("ERROR unexplained", 0, "cli_abnormal_output"),
        ("/tmp/rua-cli-exit pid 502", 1, "cli_exit"),
        ("hang", 0, "timeout"),
        ("malformed", 0, "model_json"),
    ],
)
def test_engine_transport_boundary(tmp_path, monkeypatch, detail, code, expected):
    from harness_rua.adapters.agent import ScriptedAdapter
    from harness_rua.core.engine import HarnessEngine
    from harness_rua.core.world_state import WorldState

    monkeypatch.setattr(cli_backends, "_sandbox", lambda command, scratch: command)
    binary = tmp_path / "codex-fixture"
    binary.write_text(
        "#!"
        + sys.executable
        + "\n"
        + f"detail={detail!r}\n"
        + r"""
import sys,json,time
from pathlib import Path
sys.stdin.read()
if detail=="hang":
    print('ERROR failed to refresh available models: request timed out',file=sys.stderr,flush=True)
    print('ERROR responses_websocket: connection failed',file=sys.stderr,flush=True)
    print(json.dumps(dict(type='error',message='partial stream')),flush=True)
    time.sleep(4)
elif detail=='malformed':
    print(json.dumps(dict(type='assistant',text='not JSON')))
else:
    print(detail,file=sys.stderr)
    Path('output.txt').write_text(json.dumps(dict(thought="Move.",action=dict(kind="call_tools",calls=[dict(name="pick_place",arguments=dict(target='item',destination='counter'))]))))
    print(json.dumps(dict(type='turn.completed')))
"""
        + f"\nsys.exit({code})\n"
    )
    binary.chmod(0o700)
    log = EventLogger(tmp_path / "trace.jsonl", bundle_root=tmp_path)
    client = CodexCLIClient(binary=str(binary), logger=log, timeout=0.8 if detail == "hang" else 5)
    engine = HarnessEngine(
        ScriptedAdapter(), None, WorldState(instruction="transfer"), log, client, experiment="M11"
    )
    try:
        if detail == "malformed":
            assert engine.run()["reason"] == "protocol_error"
            assert engine.errors == client.calls == 2
        else:
            with pytest.raises(CLIInfrastructureError):
                engine.run()
            assert client.calls == 1 and engine.errors == 0 and not engine.adapter.calls
            assert "protocol_error" not in (engine.feedback or {})
        raw = next(
            x["raw_response"]
            for x in map(json.loads, (tmp_path / "events.jsonl").read_text().splitlines())
            if x["type"] == "LLMCallEvent"
        )
        assert raw["failure_kind"] == expected and "parsed" not in raw
        assert raw["response_discarded"]
        if detail == "hang":
            assert raw["stdout"][0]["message"] == "partial stream"
            assert "refresh available" in raw["stderr"]
            assert set(raw["stderr_signals"]) == {"websocket_error", "model_list_refresh_timeout"}
    finally:
        log.close()


def test_terminal_error_precedes_stderr():
    from harness_rua.llm.cli_diagnostics import diagnostics, failure_kind

    error = "ERROR failed to refresh available models: request timed out\nERROR responses_websocket"
    assert failure_kind(diagnostics("", error, True)) == "websocket_error"
    trace = diagnostics('{"type":"turn.failed","error":{"message":"status: 429"}}', error, True)
    assert failure_kind(trace) == "rate_limit"


@pytest.mark.parametrize("with_image", [False, True])
def test_claude_nonzero_never_escapes_as_value_error(tmp_path, monkeypatch, with_image):
    import numpy as np

    from harness_rua.llm.client import image_part

    monkeypatch.setattr(cli_backends, "_sandbox", lambda command, scratch: command)
    binary = tmp_path / "claude-fixture"
    binary.write_text(
        "#!"
        + sys.executable
        + "\nimport sys\nsys.stdin.read()\nprint('stream-json image unsupported',file=sys.stderr)\nsys.exit(2)\n"
    )
    binary.chmod(0o700)
    log = EventLogger(tmp_path / "trace.jsonl")
    client = cli_backends.ClaudeCLIClient(binary=str(binary), logger=log, timeout=5)
    content = [{"type": "text", "text": "Inspect"}]
    if with_image:
        content.append(image_part(np.zeros((3, 3, 3), dtype=np.uint8)))
    try:
        with pytest.raises(CLIInfrastructureError):
            client.complete([dict(role="user", content=content)], purpose="agent_decision")
        raw = log.events[-1]["raw_response"]
        assert raw["failure_kind"] == "cli_exit" and raw["response_discarded"]
        assert ("compatibility_fallback" in raw) == with_image
    finally:
        log.close()


def test_cli_subreaper_is_scoped():
    if not sys.platform.startswith("linux"):
        with cli_backends._cli_subreaper():
            assert cli_backends._reaper_users == 0
        return
    import ctypes

    def state():
        active = ctypes.c_int()
        assert ctypes.CDLL(None).prctl(37, ctypes.byref(active), 0, 0, 0) == 0
        return active.value

    before = state()
    with pytest.raises(CLIInfrastructureError):
        with cli_backends._cli_subreaper():
            with cli_backends._cli_subreaper():
                assert state() == 1
            assert state() == 1
            raise CLIInfrastructureError("timeout")
    assert state() == before
