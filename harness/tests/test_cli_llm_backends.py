import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from harness_rua.core.event_log import EventLogger
from harness_rua.llm.cli_backends import (
    ClaudeCLIClient,
    CLIInfrastructureError,
    CodexCLIClient,
    CustomCLIClient,
    GeminiCLIClient,
)
from harness_rua.llm.client import create_llm_client, image_part
from harness_rua.llm.spec import resolve_llm_spec


@pytest.fixture
def cli_stub(tmp_path, monkeypatch):
    # Protocol/process tests run without an OS-specific sandbox. Real sandbox is tested separately.
    from harness_rua.llm import cli_backends

    monkeypatch.setattr(cli_backends, "_sandbox", lambda command, scratch: command)
    path = tmp_path / "fake cli"
    path.write_text(
        "#!"
        + sys.executable
        + "\n"
        + r"""
import json,os,sys
from pathlib import Path
args=sys.argv[1:]
payload=sys.stdin.read()
assert Path.cwd()!=Path(os.environ.get('ORIGINAL_PROJECT','/nonexistent'))
backend=os.environ.get('FAKE_BACKEND','codex')
if os.environ.get('FAKE_SLEEP'):
    import subprocess,time
    child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])
    Path(os.environ['PID_FILE']).write_text(str(child.pid))
    time.sleep(60)
if os.environ.get('FAKE_FAIL'):
    print('not logged in token='+os.environ.get('UNIT_AUTH_TOKEN',''),file=sys.stderr);sys.exit(1)
if backend=='codex':
    for x in ['exec','--skip-git-repo-check','--ephemeral','--ignore-rules','--ignore-user-config','--json','-C','-o']:assert x in args,x
    assert Path(args[args.index('-C')+1]).resolve()==Path.cwd().resolve()
    assert args[-1]=='-'
    assert args[1].startswith('--')
    assert 'project_doc_max_bytes=0' in args
    images=[Path(args[i+1]) for i,x in enumerate(args) if x=='-i']
    assert all(p.exists() for p in images)
elif backend=='claude':
    assert '--bare' not in args and '--safe-mode' in args and '--no-session-persistence' in args
    if '--input-format' in args:
        obj=json.loads(payload)
        assert obj['type']=='user' and obj['message']['content'][1]['source']['media_type']=='image/png'
        if os.environ.get('FAKE_REJECT_IMAGE'):
            print('stream-json image content blocks unsupported',file=sys.stderr);sys.exit(2)
    else:assert args[args.index('--tools')+1]=='Read'
elif backend=='gemini':
    assert '@img_0.png' in args[args.index('-p')+1]
    assert Path('img_0.png').exists()
elif backend=='custom':
    assert '-f' in args
    assert Path(args[args.index('-f')+1]).exists()
    assert Path(os.environ['HARNESS_RUA_PROMPT_FILE']).read_text()==payload
    assert json.loads(os.environ['HARNESS_RUA_IMAGE_PATHS_JSON'])
    assert Path(args[0]).read_text()==payload
result={'ok':True,'bbox_1000':[250,250,750,750]}
if os.environ.get('EPISODE_FAKE'):
    if os.environ['HARNESS_RUA_PURPOSE']=='init_plan':result={'task_plan':[{'step_id':'0','target_name':'red cube','dest_name':'green zone'}]}
    elif os.environ['HARNESS_RUA_PURPOSE']=='verify_task':
        result={'verdict':'satisfied','evidence':'The red cube rests in the green zone.'}
    else:
        from PIL import Image
        import numpy as np
        rgb=np.array(Image.open(images[-1]));r,g,b=rgb.astype(float).transpose(2,0,1)
        mask=(r>g*1.8)&(r>b*1.8)&(r>60) if 'red cube' in payload else (g>r*1.8)&(g>b*1.8)&(g>60)
        y,x=np.nonzero(mask);h,w=mask.shape
        result={'found':True,'bbox_1000':[x.min()/w*1000,y.min()/h*1000,(x.max()+1)/w*1000,(y.max()+1)/h*1000],'confidence':1.,'note':'offline synthetic fixture'}
if os.environ.get('FAKE_FORMAT_RETRY'):
    result_text=json.dumps(result) if 'previous output was not' in payload else 'not JSON'
else:result_text=json.dumps(result)
if backend=='codex':
    Path(args[args.index('-o')+1]).write_text(result_text)
    print(json.dumps({'type':'turn.completed','usage':{'input_tokens':13,'output_tokens':7}}))
elif backend=='claude':print(json.dumps({'type':'result','is_error':False,'result':result_text,'usage':{'input_tokens':13,'output_tokens':7}}))
elif backend=='gemini':print(json.dumps({'response':result_text,'stats':{'models':{'unit':{'tokens':{'input':13,'candidates':7}}}}}))
else:
    Path(os.environ['HARNESS_RUA_OUTPUT_FILE']).write_text(result_text)
    print('ignore stdout')
"""
    )
    path.chmod(0o700)
    return path


def messages():
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Locate red square."},
                image_part(np.zeros((64, 64, 3), np.uint8)),
            ],
        }
    ]


@pytest.mark.parametrize(
    "backend", ["codex-cli", "claude-cli", "gemini-cli", "custom-cli", "scripted"]
)
def test_resolve_prefixes_and_defaults(backend):
    assert resolve_llm_spec("auto", backend).backend == backend
    assert resolve_llm_spec("auto", backend + ":unit").model == (
        "scripted" if backend == "scripted" else "unit"
    )
    assert resolve_llm_spec(backend, None).backend == backend
    with pytest.raises(ValueError):
        resolve_llm_spec("api", backend + ":unit")
    assert resolve_llm_spec("auto", "gpt-unit").backend == "api"


@pytest.mark.parametrize(
    "cls,name",
    [
        (CodexCLIClient, "codex"),
        (ClaudeCLIClient, "claude"),
        (GeminiCLIClient, "gemini"),
        (CustomCLIClient, "custom"),
    ],
)
def test_cli_multimodal_protocol_and_logs(tmp_path, monkeypatch, cli_stub, cls, name):
    monkeypatch.setenv("FAKE_BACKEND", name)
    bundle = tmp_path / "bundle"
    (bundle / "llm_frames").mkdir(parents=True)
    logger = EventLogger(tmp_path / "trajectories/unit.jsonl", bundle_root=bundle)
    template = f'"{cli_stub}" {{prompt_file}} {{image_flags_f}}' if name == "custom" else None
    client = cls(
        model="unit", binary=str(cli_stub), cmd_template=template, logger=logger, timeout=5
    )
    try:
        assert client.complete(messages(), purpose="detect_target")["ok"]
        event = logger.events[-1]
        assert event["raw_response"]["backend"] == client.backend
        assert event["raw_response"]["exit_code"] == 0
        if name != "custom":
            assert (event["prompt_tokens"], event["completion_tokens"]) == (13, 7)
        assert "data:image/png;base64" not in json.dumps(event)
        assert (tmp_path / event["image_refs"][0]).exists()
        assert (bundle / "llm_frames/call_001_img_0.png").exists()
    finally:
        logger.close()


def test_claude_fallback_cached(monkeypatch, cli_stub):
    monkeypatch.setenv("FAKE_BACKEND", "claude")
    monkeypatch.setenv("FAKE_REJECT_IMAGE", "1")
    client = ClaudeCLIClient(binary=str(cli_stub), timeout=5)
    assert client.complete(messages())["ok"] and client._read_fallback
    assert client.complete(messages())["ok"]


def test_format_retry_and_secret_redaction(tmp_path, monkeypatch, cli_stub):
    monkeypatch.setenv("FAKE_FORMAT_RETRY", "1")
    monkeypatch.setenv("UNIT_AUTH_TOKEN", "super-secret-unit-token")
    logger = EventLogger(tmp_path / "trajectories/unit.jsonl")
    client = CodexCLIClient(binary=str(cli_stub), logger=logger, timeout=5)
    try:
        assert client.complete(messages())["ok"] and client.calls == 2
        monkeypatch.setenv("FAKE_FAIL", "1")
        with pytest.raises(CLIInfrastructureError):
            client.complete(messages())
        assert "super-secret-unit-token" not in logger.path.read_text()
        assert logger.events[-1]["raw_response"]["infra_crash"] is True
    finally:
        logger.close()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux process adoption")
def test_cli_subreaper_restores_process_flag(cli_stub):
    import ctypes

    from harness_rua.llm.cli_backends import _cli_subreaper

    prctl = ctypes.CDLL(None).prctl

    def enabled():
        flag = ctypes.c_int()
        assert prctl(37, ctypes.byref(flag), 0, 0, 0) == 0
        return flag.value

    original = enabled()
    try:
        for initial in (0, 1):
            assert prctl(36, initial, 0, 0, 0) == 0
            client = CodexCLIClient(binary=str(cli_stub), timeout=5)
            assert client.complete(messages())["ok"]
            assert enabled() == initial
            with pytest.raises(RuntimeError, match="test failure"):
                with _cli_subreaper():
                    with _cli_subreaper():
                        assert enabled() == 1
                    assert enabled() == 1
                    raise RuntimeError("test failure")
            assert enabled() == initial
    finally:
        assert prctl(36, original, 0, 0, 0) == 0


def test_process_group_timeout_and_cancel(monkeypatch, cli_stub, tmp_path):
    monkeypatch.setenv("FAKE_SLEEP", "1")
    monkeypatch.setenv("PID_FILE", str(tmp_path / "child.pid"))
    client = CodexCLIClient(binary=str(cli_stub), timeout=0.5)
    with pytest.raises(CLIInfrastructureError):
        client.complete(messages())
    pid = int((tmp_path / "child.pid").read_text())
    # Linux subreaper / macOS launchd must finish reaping, not leave a persistent zombie.
    import subprocess

    status = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
    ).stdout.strip()
    until = time.monotonic() + 1
    while status and time.monotonic() < until:
        time.sleep(0.01)
        status = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
        ).stdout.strip()
    assert not status
    client.cancel_token = type("Cancel", (), {"is_cancelled": True})()
    with pytest.raises(CLIInfrastructureError, match="cancelled"):
        client.complete(messages())


def test_missing_binary_and_guarded_extra_args():
    client = CodexCLIClient(binary="/no/such/codex")
    with pytest.raises(CLIInfrastructureError, match="binary not found"):
        client.complete(messages())
    for args in [
        "--sandbox danger-full-access",
        "resume --last",
        "--enable shell_tool",
        "--tools Bash",
    ]:
        with pytest.raises(ValueError, match="isolation"):
            CodexCLIClient(extra_args=args)


def test_stub_episode_with_fake_codex(tmp_path, monkeypatch, cli_stub):
    from harness_rua.runner.episode_runner import run_single_episode

    monkeypatch.setenv("EPISODE_FAKE", "1")
    result = run_single_episode(
        {
            "job_id": "cli_stub",
            "perception_mode": "obs",
            "save_video": True,
            "env": "mujoco_stub",
            "model": "codex-cli:unit",
            "llm_cli_bin": str(cli_stub),
            "output_dir": str(tmp_path),
            "timeout_s": 30,
            "llm_timeout_s": 5,
        }
    )
    assert result["harness_done"] and result["objective_success"], result
    manifest = json.loads((Path(result["bundle_path"]) / "manifest.json").read_text())
    assert manifest["llm_backend"] == "codex-cli" and manifest["model"] == "unit"
    assert manifest["perception_mode"] == "obs"
    assert (
        json.loads((Path(result["bundle_path"]) / "summary.json").read_text())["perception_mode"]
        == "obs"
    )
    root = Path(result["bundle_path"])
    assert (root / "video.mp4").is_file() and (root / "frames.jsonl").is_file()
    events = [json.loads(x) for x in (root / "events.jsonl").read_text().splitlines()]
    frames = (root / "frames.jsonl").read_text().splitlines()
    assert all(0 <= e["video_frame_idx"] < len(frames) for e in events)


def test_check_llm_does_not_construct_simulator(monkeypatch, cli_stub, capsys):
    from harness_rua.cli import main

    assert main(["--llm-backend", "codex-cli", "--llm-cli-bin", str(cli_stub), "--check-llm"]) == 0
    assert json.loads(capsys.readouterr().out)["parsed"]["ok"]


@pytest.mark.parametrize(
    "backend,model,expected_timeout,expected_request",
    [
        ("codex-cli", None, 240, 120),
        ("claude-cli", None, 240, 120),
        ("gemini-cli", None, 240, 120),
        ("api", "unit", 60, 75),
        ("scripted", None, 60, 75),
    ],
)
def test_cli_resolution_and_adaptive_defaults(
    monkeypatch, backend, model, expected_timeout, expected_request
):
    import harness_rua.cli as cli

    jobs = []

    class Runner:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, rows):
            jobs.extend(rows)
            return {"results": []}

    monkeypatch.setattr(cli, "ParallelRolloutRunner", Runner)
    monkeypatch.delenv("HARNESS_RUA_LAUNCHER_API_TIMEOUT", raising=False)
    args = ["--llm-backend", backend]
    if model:
        args += ["--model", model]
    assert cli.main(args) == 0
    assert jobs[0]["llm_backend"] == backend
    assert jobs[0]["timeout_s"] == expected_timeout
    assert jobs[0]["llm_timeout_s"] == expected_request


def test_factory_explicit_cli_default_model(cli_stub):
    client = create_llm_client(
        {"llm_backend": "codex-cli", "llm_cli_bin": str(cli_stub), "llm_timeout_s": 2}
    )
    assert client.model is None and client.backend == "codex-cli"


def test_os_sandbox_denies_repository_reads_and_outside_writes(tmp_path):
    import shutil
    import subprocess

    from harness_rua.llm.cli_backends import _sandbox

    if not (
        (sys.platform == "darwin" and shutil.which("sandbox-exec"))
        or (sys.platform.startswith("linux") and shutil.which("bwrap"))
    ):
        pytest.skip("No supported OS sandbox")
    project = Path(__file__).resolve().parents[1]
    scratch = tmp_path.resolve()
    command = [
        "/bin/sh",
        "-c",
        'cat "$1" >/dev/null 2>&1 && exit 9; printf yes > "$2"',
        "unit",
        str(project / "pyproject.toml"),
        str(scratch / "ok"),
    ]
    result = subprocess.run(_sandbox(command, scratch), cwd=scratch, capture_output=True)
    assert result.returncode == 0 and (scratch / "ok").read_text() == "yes", result.stderr


def test_linux_cli_mounts_nested_runtime_before_sealing_home(tmp_path, monkeypatch):
    from harness_rua.llm import cli_backends

    home = tmp_path.resolve() / "home"
    project = home / "HarnessRUA-v05/harness"
    node = home / ".nvm/versions/node/v24"
    cli = node / "lib/node_modules/@openai/codex/bin/codex.js"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(cli_backends, "__file__", str(project / "src/harness_rua/llm/cli_backends.py"))
    monkeypatch.setattr(cli_backends.shutil, "which", lambda name: str(node / "bin" / name))
    argv = cli_backends._sandbox([str(cli), "--version"], tmp_path.resolve())
    start, seal = argv.index("--tmpfs"), argv.index("--remount-ro")
    assert argv[start + 1] == argv[seal + 1] == str(home)
    assert start < argv.index(str(node)) < argv.index(str(project)) < seal < argv.index("--dev")
    assert argv[argv.index(str(node)) - 1] == "--ro-bind"
    assert argv[argv.index(str(project)) - 2] == "--ro-bind"


def test_gemini_usage_sums_models_and_thoughts():
    from harness_rua.llm.cli_backends import _usage

    assert _usage(
        {
            "stats": {
                "models": {
                    "a": {"tokens": {"input": 10, "candidates": 3, "thoughts": 4}},
                    "b": {"tokens": {"input": 20, "candidates": 5}},
                }
            }
        }
    ) == (30, 12)


def test_backend_env_applies_to_factory(monkeypatch, cli_stub):
    monkeypatch.setenv("HARNESS_RUA_LLM_BACKEND", "codex-cli")
    monkeypatch.setenv("HARNESS_RUA_LLM_CLI_BIN", str(cli_stub))
    client = create_llm_client({"env": "mujoco_stub"})
    assert client.backend == "codex-cli" and client.model is None


def test_programmatic_episode_has_cli_budget(tmp_path, monkeypatch):
    import harness_rua.runner.episode_runner as runner

    monkeypatch.setattr(runner, "_run_single_episode", lambda cfg: cfg)
    result = runner.run_single_episode(
        {"job_id": "budget", "model": "codex-cli", "output_dir": str(tmp_path)}
    )
    assert result["timeout_s"] == 240
