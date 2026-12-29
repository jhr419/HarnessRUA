import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from harness_rua import cli
from harness_rua.core.event_log import EventLogger
from harness_rua.llm.cli_backends import CLIInfrastructureError, CodexCLIClient
from harness_rua.llm.cli_diagnostics import classify
from harness_rua.runner.parallel_runner import ParallelRolloutRunner


def pid_job(job):
    return dict(job_id=job["job_id"], pid=os.getpid())


def test_recycle(tmp_path, monkeypatch):
    from harness_rua.runner import parallel_runner

    monkeypatch.setattr(parallel_runner, "run_single_episode", pid_job)
    jobs = [dict(job_id=str(i), env="libero") for i in range(5)]
    with pytest.raises(ValueError):
        ParallelRolloutRunner(tmp_path, max_episodes_per_worker=-1)
    for limit in (2, 0):
        runner = ParallelRolloutRunner(tmp_path, episode_fn=pid_job, max_episodes_per_worker=limit)
        report = runner.run(jobs)
        pids = [row["pid"] for row in report["results"]]
        assert pids[0] == pids[1] and pids[2] == pids[3]
        assert len(set(pids)) == (3 if limit else 1)
        assert report["worker_recycles"] == (2 if limit else 0)


@pytest.mark.parametrize(
    "message,expected",
    [
        ("2026-12-23T12:41:49.404502Z", None),
        ("partialInvalid prompt", "policy_rejection"),
        ("WebSocket connection closed", "websocket_error"),
        ("model list refresh timed out", "model_list_refresh_timeout"),
        ("HTTP/1.1 502", "network"),
        ("status: 429", "rate_limit"),
        ("HTTP 401", "authentication"),
        ("deadline exceeded", "timeout"),
    ],
)
def test_classification(message, expected):
    assert classify(message) == expected


@pytest.mark.parametrize(
    "out,err,exit_code,kind",
    [
        ('{"type":"turn.completed"}', "ERROR 2026-12-23T12:41:49.404502Z", 0, "cli_exit"),
        ('{"type":"turn.failed","error":{"message":"Invalid prompt"}}', "", 0, "policy_rejection"),
        ('{"type":"error","message":"WebSocket disconnected"}', "", 0, "websocket_error"),
        ("", "", 1, "cli_exit"),
        ("", "", 0, "model_json"),
        ("", "FATAL token=must_be_hidden", 0, "cli_exit"),
    ],
)
def test_discard(tmp_path, monkeypatch, out, err, exit_code, kind):
    from harness_rua.llm import cli_backends

    monkeypatch.setattr(cli_backends, "_sandbox", lambda command, scratch: command)
    log = EventLogger(tmp_path / "logs" / "case.jsonl")
    client = CodexCLIClient(binary=sys.executable, logger=log)
    answer = "broken" if kind == "model_json" else '{"action":"open","args":[]}'
    code = f"""import sys,pathlib
pathlib.Path('output.txt').write_text({answer!r})
print({out!r})
print({err!r},file=sys.stderr)
sys.exit({exit_code})"""
    client._command = Mock(return_value=([sys.executable, "-c", code], "input"))
    try:
        with pytest.raises(ValueError if kind == "model_json" else CLIInfrastructureError):
            client.complete([], purpose="decide_s0_t1")
        raw = log.events[-1]["raw_response"]
        assert raw["failure_kind"] == kind and client.calls == 1
        assert "parsed" not in raw and "must_be_hidden" not in str(raw)
        assert isinstance(raw["stdout"], list) and "stderr" in raw
        assert kind == "model_json" or raw["response_discarded"]
    finally:
        log.close()


def test_partial_timeout(tmp_path, monkeypatch):
    from harness_rua.llm import cli_backends

    monkeypatch.setattr(cli_backends, "_sandbox", lambda command, scratch: command)
    client = CodexCLIClient(binary=sys.executable, timeout=1)
    code = """import sys,time
print('{"type":"turn.started"}',flush=True)
print('partial log',file=sys.stderr,flush=True)
time.sleep(10)"""
    client._command = Mock(return_value=([sys.executable, "-c", code], "input"))
    with pytest.raises(CLIInfrastructureError) as err:
        client.complete([], purpose="decide_s0_t0")
    assert err.value.failure_kind == "timeout"
    assert err.value.diagnostics["stdout"] == [dict(type="turn.started")]
    assert "partial log" in err.value.diagnostics["stderr"]


def test_turn_defaults(monkeypatch):
    runner = Mock()
    runner.return_value.run.return_value = {}
    monkeypatch.setattr(cli, "ParallelRolloutRunner", runner)
    for options, turns in [
        ([], 80),
        (["--tool-level", "0"], 150),
        (["--scaffolding-level", "0"], 10),
        (["--tool-level", "1", "--max-turns", "22"], 22),
    ]:
        cli.main(["--llm-backend", "scripted", *options])
        assert runner.return_value.run.call_args.args[0][0]["max_turns"] == turns


def test_robodojo_budgets(tmp_path, monkeypatch):
    import runpy

    runner = Mock()
    runner.return_value.run.return_value = {}
    monkeypatch.setattr(cli, "ParallelRolloutRunner", runner)
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    monkeypatch.setenv("ROBODOJO_ROOT", str(tmp_path))
    options = ["--env", "robodojo", "--llm-backend", "scripted"]
    expected = [(150, 2400), (60, 1500), (30, 1200), (20, 1200)]
    for level, budget in enumerate(expected):
        cli.main([*options, "--tool-level", str(level)])
        job = runner.return_value.run.call_args.args[0][0]
        assert (job["max_turns"], job["timeout_s"]) == budget

    # Exercise the matrix's actual CLI arguments without starting a worker.
    def capture(args):
        rollout(args)
        root = Path(args[args.index("--output-dir") + 1])
        (root / "summary.json").write_text('{"results":[]}')
        return 0

    rollout = cli.main
    monkeypatch.setattr(cli, "main", capture)
    script = Path(__file__).parents[1] / "scripts/run_st_matrix.py"
    matrix = runpy.run_path(str(script))["main"]
    for extra, budgets in [
        ([], expected),
        (["--max-turns", "7", "--timeout-s", "123"], [(7, 123)] * 4),
    ]:
        runner.reset_mock()
        matrix(["--output-dir", str(tmp_path), "--s-levels", "0", *options, *extra])
        jobs = [call.args[0][0] for call in runner.return_value.run.call_args_list]
        assert [(job["max_turns"], job["timeout_s"]) for job in jobs] == budgets

    matrix(
        [
            "--output-dir",
            str(tmp_path / "libero"),
            "--env",
            "libero",
            "--dry-run",
            "--s-levels",
            "0",
        ]
    )
    rows = csv.DictReader((tmp_path / "libero/matrix_summary.csv").read_text().splitlines())
    assert [(int(r["max_turns"]), int(r["timeout_s"])) for r in rows] == [
        (150, 600),
        (60, 600),
        (20, 600),
        (10, 600),
    ]


def test_matrix(tmp_path):
    script = Path(__file__).parents[1] / "scripts/run_st_matrix.py"
    for extra, count in [(["--dry-run", "--include-legacy-fsm"], 17), (["--s-levels", "0"], 4)]:
        root = tmp_path / str(count)
        subprocess.run(
            [
                sys.executable,
                str(script),
                "--output-dir",
                str(root),
                "--llm-backend",
                "scripted",
                *extra,
            ],
            check=True,
        )
        rows = list(csv.DictReader((root / "matrix_summary.csv").read_text().splitlines()))
        assert len(rows) == count and (root / "matrix_summary.md").exists()
        if count == 4:
            for r in rows:
                summary = json.loads((root / r["cell"] / "summary.json").read_text())["results"][0]
                assert (
                    not summary["infra_crash"]
                    and not summary.get("error")
                    and summary["reason"] == "stop"
                )
                assert summary["engine_mode"] == "decide" and summary["scaffolding_level"] == 0
                assert float(r["mean_control_steps"]) > 0


def test_original_error_survives_cleanup(tmp_path, monkeypatch):
    from harness_rua.runner import decision_audit, episode_runner

    closed = []
    close = EventLogger.close

    def monitor(logger):
        close(logger)
        closed.append(logger.path)

    monkeypatch.setattr(EventLogger, "close", monitor)
    monkeypatch.setattr(decision_audit, "write_audit", Mock(side_effect=OSError("audit failure")))
    result = episode_runner.run_single_episode(
        dict(job_id="badenv", env="invalid", output_dir=str(tmp_path), llm_backend="scripted")
    )
    assert "Unknown environment" in result["error"]
    assert result["cleanup_error"] == "audit failure" and len(closed) == 1


def test_reject_partial_action():
    from harness_rua.llm.client import parse_json_response

    with pytest.raises(ValueError):
        parse_json_response('partial {"action":"open","args":[]} trailing', strict=True)


def test_codex_self_healed_warnings_vs_unrecovered(tmp_path, monkeypatch):
    from harness_rua.llm import cli_backends

    monkeypatch.setattr(cli_backends, "_sandbox", lambda command, scratch: command)
    # 1) Recovered reconnect + background model refresh with turn.completed -> accepted with warnings.
    log = EventLogger(tmp_path / "logs" / "ok.jsonl")
    client = CodexCLIClient(binary=sys.executable, logger=log)
    ok_out = "\n".join(
        [
            '{"type":"turn.started"}',
            '{"type":"error","message":"Reconnecting... 2/5 (workspace routing discovery failed)"}',
            '{"type":"item.completed","item":{"type":"error","message":"Falling back from WebSockets to HTTPS transport. tls handshake eof"}}',
            '{"type":"turn.completed"}',
        ]
    )
    ok_err = "\n".join(
        [
            "2026-12-26T13:03:21Z ERROR codex_models_manager::manager: failed to refresh available models: request timed out",
            "2026-12-26T13:03:25Z ERROR codex_api::endpoint::responses_websocket: failed to connect to Responses WebSocket stage=Unknown",
        ]
    )
    code = f"""import sys,pathlib
pathlib.Path('output.txt').write_text('{{"action":"open","args":[]}}')
print({ok_out!r})
print({ok_err!r},file=sys.stderr)"""
    client._command = Mock(return_value=([sys.executable, "-c", code], "input"))
    try:
        assert client.complete([], purpose="decide_s0_t1") == {"action": "open", "args": []}
        raw = log.events[-1]["raw_response"]
        assert not raw["stdout_error"] and not raw["stderr_error"]
        assert {w["kind"] for w in raw["transport_warnings"]} == {
            "reconnecting",
            "websocket_fallback",
            "model_list_refresh_timeout",
        }
    finally:
        log.close()

    # 2) Unrecovered reconnect (no turn.completed) -> MUST still be rejected!
    log2 = EventLogger(tmp_path / "logs" / "bad.jsonl")
    client2 = CodexCLIClient(binary=sys.executable, logger=log2)
    bad_out = '{"type":"turn.started"}\n{"type":"error","message":"Reconnecting... 5/5 (failed)"}'
    code2 = f"""import sys,pathlib
pathlib.Path('output.txt').write_text('{{"action":"open","args":[]}}')
print({bad_out!r})"""
    client2._command = Mock(return_value=([sys.executable, "-c", code2], "input"))
    try:
        with pytest.raises(CLIInfrastructureError):
            client2.complete([], purpose="decide_s0_t1")
        assert log2.events[-1]["raw_response"]["response_discarded"]
    finally:
        log2.close()
