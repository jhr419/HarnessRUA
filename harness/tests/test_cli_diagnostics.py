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
