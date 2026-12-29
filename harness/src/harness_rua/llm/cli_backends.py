"""Stateless multimodal CLI clients with bounded process groups and OS isolation."""

import json
import os
import re
import selectors
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from harness_rua.core.event_log import LLMCallEvent
from harness_rua.llm.cli_diagnostics import classify, diagnostics, failure_kind
from harness_rua.llm.client import (
    SYSTEM_PROMPT,
    messages_for_log,
    parse_json_response,
    request_messages,
)
from harness_rua.llm.prompt_loader import prompt_record, render, system_for
from harness_rua.llm.redaction import redact
from harness_rua.runner.budget import EpisodeBudgetExceeded
from harness_rua.settings import setting

EXECUTION_MODE = render("execution")


class CLIInfrastructureError(RuntimeError):
    infra_crash = True


_reaper_lock = threading.Lock()
_reaper_users = 0
_reaper_was_enabled = False


@contextmanager
def _cli_subreaper():
    """Keep adoption active through CLI group cleanup, not later unrelated jobs."""
    if not sys.platform.startswith("linux"):
        yield
        return
    import ctypes

    global _reaper_users, _reaper_was_enabled
    # Linux applies this flag to the whole process. Overlapping calls share it.
    prctl = ctypes.CDLL(None, use_errno=True).prctl
    set_reaper, get_reaper = 36, 37
    with _reaper_lock:
        if not _reaper_users:
            previous = ctypes.c_int()
            if prctl(get_reaper, ctypes.byref(previous), 0, 0, 0):
                raise CLIInfrastructureError("Cannot query child subreaper")
            _reaper_was_enabled = bool(previous.value)
            if not _reaper_was_enabled and prctl(set_reaper, 1, 0, 0, 0):
                raise CLIInfrastructureError("Cannot enable child subreaper for CLI process cleanup")
        _reaper_users += 1
    try:
        yield
    finally:
        with _reaper_lock:
            _reaper_users -= 1
            if not _reaper_users and not _reaper_was_enabled and prctl(set_reaper, 0, 0, 0, 0):
                raise CLIInfrastructureError("Cannot restore child subreaper after CLI cleanup")


def find_binary(backend, override=None):
    name = override or backend.removesuffix("-cli")
    path = shutil.which(name)
    if not path:
        for folder in (
            Path.home() / ".local/bin",
            Path("/opt/homebrew/bin"),
            Path("/usr/local/bin"),
        ):
            candidate = folder / name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                path = str(candidate)
                break
    if not path:
        raise CLIInfrastructureError(
            f"{name} binary not found in PATH or ~/.local/bin; install CLI or use --llm-cli-bin"
        )
    return str(Path(path).absolute())


def build_cli_prompt(messages, image_paths, include_tool_schemas=True):
    from harness_rua.tools.registry import tool_schemas

    parts = [
        next((m["content"] for m in messages if m["role"] == "system"), SYSTEM_PROMPT),
        EXECUTION_MODE,
    ]
    if include_tool_schemas:
        parts.append(render("tools") + json.dumps(tool_schemas()))
    index = 0
    for message in messages:
        if message["role"] == "system":
            continue
        content = message.get("content", "")
        if isinstance(content, str):
            parts.append(content)
        else:
            for block in content:
                if block.get("type") == "text":
                    parts.append(block["text"])
                elif block.get("type") == "image_url":
                    parts.append(render("attachment", index=index))
                    index += 1
    if index != len(image_paths):
        raise ValueError("Image attachment count mismatch")
    return "\n\n".join(parts)


def _sandbox(command, scratch):
    """Fail closed. No writes outside scratch, and no access to project/user instructions."""
    project = Path(__file__).resolve().parents[3]
    home = Path.home()
    exe = Path(command[0]).resolve()
    command = [str(exe), *command[1:]]
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        # CLI runtime files may be in ~/.local, but user instructions/configs stay inaccessible.
        profile = (
            "(version 1)(allow default)(deny file-write*)(allow file-write* (subpath "
            + json.dumps(str(scratch), ensure_ascii=False)
            + ') (literal "/dev/null"))'
        )
        profile += "(deny file-read* (subpath " + json.dumps(str(home), ensure_ascii=False) + "))"
        profile += "(allow file-read-metadata)"
        runtime = next((p for p in exe.parents if p.name == "node_modules"), exe.parent.parent)
        if runtime == home:
            runtime = exe.parent
        if runtime == home:
            profile += (
                "(allow file-read* (literal " + json.dumps(str(exe), ensure_ascii=False) + "))"
            )
        elif runtime.is_relative_to(home):
            profile += (
                "(allow file-read* (subpath " + json.dumps(str(runtime), ensure_ascii=False) + "))"
            )
        profile += (
            "(deny file-read* (subpath " + json.dumps(str(project), ensure_ascii=False) + "))"
        )
        path = scratch / "sandbox.sb"
        path.write_text(profile)
        return ["sandbox-exec", "-f", str(path), *command]
    if sys.platform.startswith("linux") and shutil.which("bwrap"):
        empty = scratch / "empty"
        empty.mkdir(exist_ok=True)
        command_prefix = [
            "bwrap",
            "--die-with-parent",
            "--ro-bind",
            "/",
            "/",
            "--bind",
            str(scratch),
            str(scratch),
            # bwrap must create the nested NVM and project mountpoints before
            # sealing the private, empty home. The host home stays hidden.
            "--tmpfs",
            str(home),
        ]
        runtime = next((p for p in exe.parents if p.name == "node_modules"), exe.parent.parent)
        if runtime == home:
            runtime = exe.parent if exe.parent != home else exe
        runtimes = [runtime]
        node = shutil.which("node")
        if node:
            node_runtime = Path(node).resolve().parent.parent
            if node_runtime != home:
                runtimes.append(node_runtime)
        for runtime in dict.fromkeys(runtimes):
            if runtime.is_relative_to(home):
                command_prefix += ["--ro-bind", str(runtime), str(runtime)]
        return command_prefix + [
            "--ro-bind",
            str(empty),
            str(project),
            "--remount-ro",
            str(home),
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--chdir",
            str(scratch),
            *command,
        ]

    raise CLIInfrastructureError(
        "CLI isolation unavailable: need macOS sandbox-exec or Linux bwrap; refusing unsandboxed execution"
    )


def _usage(value):
    inputs = outputs = 0

    def numeric(v, key):
        value = v.get(key, 0)
        return value if isinstance(value, (int, float)) else 0

    if isinstance(value, dict) and isinstance(value.get("stats", {}).get("models"), dict):
        counters = [v.get("tokens", {}) for v in value["stats"]["models"].values()]
        return (
            sum(numeric(v, "input") for v in counters),
            sum(numeric(v, "candidates") + numeric(v, "thoughts") for v in counters),
        )

    def walk(v):
        nonlocal inputs, outputs
        if isinstance(v, dict):
            inputs = max(
                inputs,
                v.get("input_tokens", 0) or v.get("prompt_tokens", 0) or v.get("input", 0) or 0,
            )
            outputs = max(
                outputs,
                v.get("output_tokens", 0)
                or v.get("completion_tokens", 0)
                or v.get("candidates", 0)
                or 0,
            )
            cached = sum(
                v.get(k, 0) or 0 for k in ("cache_read_input_tokens", "cache_creation_input_tokens")
            )
            if cached:
                inputs = max(inputs, (v.get("input_tokens", 0) or 0) + cached)
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    walk(value)
    return inputs, outputs


def public_metadata(stdout):
    """Only collect public summary events and numeric usage, never raw provider payloads."""
    summaries = []
    usage = {}
    for line in stdout.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        if isinstance(row.get("usage"), dict):
            usage.update({k: v for k, v in row["usage"].items() if isinstance(v, int)})
        item = row.get("item")
        if not isinstance(item, dict):
            continue
        if item.get("type") == "reasoning":
            # Only public summary text, including in-progress updates.
            if isinstance(item.get("text"), str) and item["text"]:
                summaries.append(item["text"])
            if isinstance(item.get("summary_text"), str):
                summaries.append(item["summary_text"])
            for part in item["summary"] if isinstance(item.get("summary"), list) else []:
                if (
                    isinstance(part, dict)
                    and part.get("type") == "summary_text"
                    and isinstance(part.get("text"), str)
                ):
                    summaries.append(part["text"])
    return dict(reasoning_summary=summaries, usage=usage)


class CLIClient:
    backend = "custom-cli"

    def __init__(
        self,
        model=None,
        binary=None,
        extra_args="",
        cmd_template=None,
        logger=None,
        timeout=120.0,
        deadline_monotonic=None,
        cancel_token=None,
        reasoning_effort=None,
    ):
        from harness_rua.llm.spec import resolve_llm_spec

        spec = resolve_llm_spec(self.backend, model, reasoning_effort)
        self.reasoning_effort = spec.reasoning_effort
        self.summary_mode = setting("REASONING_SUMMARY", "auto")
        if self.summary_mode not in {"auto", "concise", "detailed", "none"}:
            raise ValueError("Invalid HARNESS_RUA_REASONING_SUMMARY")
        self.model = spec.model
        self.binary = binary
        self.extra_args = (
            list(extra_args) if isinstance(extra_args, list) else shlex.split(extra_args or "")
        )
        # Extra flags must not undo session/tool/file isolation or replace the command.
        forbidden = (
            "effort",
            "sandbox",
            "permission",
            "tools",
            "mcp",
            "settings",
            "config",
            "profile",
            "resume",
            "continue",
            "add-dir",
            "plugin",
            "agent",
            "system",
            "remote",
            "cloud",
            "trust",
            "worktree",
            "exec",
            "enable",
            "disable",
            "model",
            "output",
            "input",
            "image",
            "prompt",
            "cwd",
            "-o",
            "-i",
            "-p",
            "-s",
            "-C",
            "-c",
        )
        for arg in self.extra_args:
            if arg in {"resume", "fork", "review", "--last", "--all", "--", "-"}:
                raise ValueError(f"CLI extra argument changes isolation: {arg}")
            flag = arg.split("=")[0]
            if flag.startswith("-") and flag not in {
                "--effort",
                "--reasoning-effort",
                "--max-turns",
                "--max-budget-usd",
                "--verbose",
                "-v",
            }:
                raise ValueError(f"CLI extra argument changes isolation or protocol: {flag}")
            if flag.startswith("-") and any(flag == x or x in flag.lstrip("-") for x in forbidden):
                raise ValueError(f"CLI extra argument changes isolation: {flag}")
        self.cmd_template = cmd_template
        self.logger = logger
        self.timeout = timeout
        self.deadline_monotonic = deadline_monotonic
        self._request_deadline = None
        self.cancel_token = cancel_token
        self.calls = 0
        self._read_fallback = False

    def _budget(self):
        now = time.monotonic()
        if self.deadline_monotonic is not None and now >= self.deadline_monotonic:
            raise EpisodeBudgetExceeded()
        if self.cancel_token and self.cancel_token.is_cancelled:
            raise CLIInfrastructureError("CLI request cancelled")
        remaining = self.timeout
        if self.deadline_monotonic is not None:
            remaining = min(remaining, self.deadline_monotonic - now)
        if self._request_deadline is not None:
            remaining = min(remaining, self._request_deadline - now)
        if remaining <= 0:
            raise CLIInfrastructureError("CLI deadline exceeded")
        return remaining

    def _environment(self, scratch):
        env = os.environ.copy()
        # An empty config home prevents auto-loading instructions, plugins and project configuration.
        fake_home = scratch / "home"
        fake_home.mkdir(exist_ok=True)
        env.update(
            HOME=str(fake_home),
            PWD=str(scratch),
            TMPDIR=str(scratch),
            XDG_CONFIG_HOME=str(fake_home / ".config"),
        )
        codex_home = fake_home / ".codex"
        codex_home.mkdir(exist_ok=True)
        original = Path(os.getenv("CODEX_HOME", str(Path.home() / ".codex")))
        if (original / "auth.json").is_file():
            shutil.copy2(original / "auth.json", codex_home / "auth.json")
        if (original / "config.toml").is_file():
            config_text = (original / "config.toml").read_text()
            match = re.search(r'^model\s*=\s*("[^"\n]+")\s*$', config_text, re.M)
            if match:
                (codex_home / "config.toml").write_text("model = " + match.group(1) + "\n")
        env["CODEX_HOME"] = str(codex_home)
        # Copy authentication files only. Do not stage user settings or any instruction files.
        for dirname, names in [
            (".claude", [".credentials.json"]),
            (".gemini", ["oauth_creds.json", "google_accounts.json"]),
        ]:
            dest = fake_home / dirname
            dest.mkdir(exist_ok=True)
            for name in names:
                source = Path.home() / dirname / name
                if source.is_file():
                    shutil.copy2(source, dest / name)
        env.update(
            CLAUDE_CONFIG_DIR=str(fake_home / ".claude"),
            CLAUDE_CODE_SAFE_MODE="1",
            CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
        )
        env.pop("CLAUDECODE", None)
        return env

    def _stream(self, proc, payload, deadline):
        # Multiplex all pipes on the caller thread so cancellation, timeouts and
        # event writes remain serialized even if the child fills its stderr pipe.
        outgoing = memoryview(payload.encode())
        out, err = bytearray(), bytearray()
        self._pending_stream = (out, err)
        stderr_cursor = 0
        cursor = 0
        seen = {}

        def consume(line):
            if self.backend != "codex-cli" or not self.logger or self.summary_mode == "none":
                return
            line = line.decode("utf8", "replace")
            texts = public_metadata(line)["reasoning_summary"]
            if not texts:
                return
            item = json.loads(line)["item"]
            key = str(item.get("id", ""))
            text = "\n".join(dict.fromkeys(texts))
            previous = seen.get(key, "")
            delta = text.removeprefix(previous)
            if delta:
                self.logger.thought("reasoning_delta", delta)
            seen[key] = text

        with selectors.DefaultSelector() as poller:
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                os.set_blocking(pipe.fileno(), False)
                poller.register(
                    pipe, selectors.EVENT_WRITE if pipe is proc.stdin else selectors.EVENT_READ
                )
            while poller.get_map() or proc.poll() is None:
                remaining = min(deadline - time.monotonic(), self._budget())
                if remaining <= 0:
                    raise CLIInfrastructureError("CLI subprocess timed out")
                for key, _ in poller.select(min(0.05, remaining)):
                    pipe = key.fileobj
                    if pipe is proc.stdin:
                        try:
                            outgoing = outgoing[os.write(key.fd, outgoing[:4096]) :]
                        except BrokenPipeError:
                            outgoing = b""
                        if not outgoing:
                            poller.unregister(pipe)
                            pipe.close()
                        continue
                    chunk = os.read(key.fd, 65536)
                    if not chunk:
                        poller.unregister(pipe)
                        continue
                    if pipe is proc.stderr:
                        err.extend(chunk)
                        if self.logger and self.logger.bundle_root:
                            end = err.rfind(b"\n", stderr_cursor)
                            if end >= 0:
                                print(
                                    redact(err[stderr_cursor:end].decode("utf8", "replace")),
                                    file=sys.stderr,
                                    flush=True,
                                )
                                stderr_cursor = end + 1
                        continue
                    out.extend(chunk)
                    while (end := out.find(b"\n", cursor)) >= 0:
                        consume(out[cursor:end])
                        cursor = end + 1
            consume(out[cursor:])
        if len(err) > stderr_cursor and self.logger and self.logger.bundle_root:
            print(redact(err[stderr_cursor:].decode("utf8", "replace")), file=sys.stderr)
        return out.decode("utf8", "replace"), err.decode("utf8", "replace")

    def _trace(self, stdout, stderr, code, scratch, purpose):
        codex = self.backend == "codex-cli"
        decision = None
        if codex and code == 0 and purpose.startswith("decide_") and "models cache: EOF" in stderr:
            # Check the actual reply selected by this backend (including -o).
            decision, _ = self._parse_output(stdout, scratch)
        return diagnostics(stdout, stderr, codex, exit_code=code, decision_text=decision)

    @_cli_subreaper()
    def _run(self, command, payload, scratch, env):
        deadline = time.monotonic() + self._budget()
        proc = subprocess.Popen(
            _sandbox(command, scratch),
            cwd=scratch,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            self._pending_stream = None
            try:
                stdout, stderr = self._stream(proc, payload, deadline)
            except Exception as exc:
                if self._pending_stream:
                    out, err = self._pending_stream
                    exc.diagnostics = diagnostics(
                        out.decode("utf8", "replace"),
                        err.decode("utf8", "replace"),
                        self.backend == "codex-cli",
                    )
                if not isinstance(exc, (CLIInfrastructureError, EpisodeBudgetExceeded)):
                    error = CLIInfrastructureError(str(exc))
                    error.diagnostics = getattr(exc, "diagnostics", {})
                    raise error from exc
                raise
            finally:
                self._pending_stream = None
            trace = self._trace(
                stdout, stderr, proc.returncode, scratch, env["HARNESS_RUA_PURPOSE"]
            )
            # A later action or output file cannot clear a transport failure.
            if proc.returncode or trace["stdout_error"] or trace["stderr_error"]:
                kind = failure_kind(trace)
                error = CLIInfrastructureError(f"{self.backend} {kind} (exit {proc.returncode})")
                error.diagnostics = dict(trace, response_discarded=True)
                error.failure_kind = kind
                error.exit_code = proc.returncode
                raise error
            return stdout, stderr, proc.returncode
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                stream.close()
            proc.wait(timeout=1)
            if sys.platform.startswith("linux"):
                # Reap only this invocation's adopted descendants, never other job children.
                until = time.monotonic() + 0.5
                while time.monotonic() < until:
                    try:
                        child, _ = os.waitpid(-proc.pid, os.WNOHANG)
                    except ChildProcessError:
                        break
                    if child == 0:
                        time.sleep(0.005)

    def _command(self, scratch, images, prompt, env):
        model = ["--model", self.model] if self.model and self.model != "default" else []
        binary = find_binary(self.backend, self.binary)
        if self.backend == "codex-cli":
            cmd = [
                binary,
                "exec",
                "--skip-git-repo-check",
                "--ephemeral",
                "--ignore-rules",
                "--ignore-user-config",
                "-s",
                "read-only",
                "-c",
                "mcp_servers={}",
                "-c",
                "project_doc_max_bytes=0",
                "-c",
                "suppress_unstable_features_warning=true",
                "--enable",
                "skip_host_skill_discovery",
                "--disable",
                "shell_tool",
                "--disable",
                "unified_exec",
                "--disable",
                "apps",
                "--disable",
                "plugins",
                "--color",
                "never",
                "--json",
                "-C",
                str(scratch),
                "-o",
                str(scratch / "output.txt"),
            ]
            if model:
                cmd += ["-m", self.model]
            else:
                config = Path(env["CODEX_HOME"]) / "config.toml"
                if config.exists():
                    cmd += ["-m", json.loads(config.read_text().split("=", 1)[1].strip())]
            if self.reasoning_effort:
                cmd += ["-c", f'model_reasoning_effort="{self.reasoning_effort}"']
            cmd += ["-c", f'model_reasoning_summary="{self.summary_mode}"']
            for image in images:
                cmd += ["-i", str(image)]
            return cmd + self.extra_args + ["-"], prompt
        if self.backend == "claude-cli":
            cmd = [
                binary,
                "-p",
                "--safe-mode",
                "--no-session-persistence",
                "--strict-mcp-config",
                "--mcp-config",
                '{"mcpServers":{}}',
                "--setting-sources",
                "",
                "--output-format",
                "json",
                "--system-prompt",
                EXECUTION_MODE,
                *model,
                *(["--effort", self.reasoning_effort] if self.reasoning_effort else []),
                *self.extra_args,
            ]
            if self._read_fallback:
                return cmd + [
                    "--restricted",
                    "--tools",
                    "Read",
                    "--add-dir",
                    str(scratch),
                    "--permission-prompts",
                    "none",
                ], prompt + render("cli_read", paths=",".join(str(p) for p in images))
            content = [{"type": "text", "text": prompt}]
            import base64

            content += [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": base64.b64encode(p.read_bytes()).decode(),
                    },
                }
                for p in images
            ]
            return cmd + ["--input-format", "stream-json", "--tools", ""], json.dumps(
                {"type": "user", "message": {"role": "user", "content": content}}
            ) + "\n"
        if self.backend == "gemini-cli":
            # Local auth is preserved separately; no external MCP/settings are carried into this home.
            config = scratch / "home/.gemini/settings.json"
            config.write_text(
                json.dumps(
                    {
                        "tools": {"core": []},
                        "mcpServers": {},
                        "security": {"auth": {"selectedType": "oauth-personal"}},
                    }
                )
            )
            return [
                binary,
                "-p",
                render("cli_images", paths=" ".join("@" + p.name for p in images)),
                "--output-format",
                "json",
                *model,
                *self.extra_args,
            ], prompt
        raise ValueError("Unknown CLI backend")

    def _custom(self, scratch, images, prompt, env):
        if not self.cmd_template:
            raise ValueError("custom-cli requires --llm-cli-cmd")
        values = {
            "prompt_file": str(scratch / "prompt.txt"),
            "system_file": str(scratch / "system.txt"),
            "user_file": str(scratch / "user.txt"),
            "output_file": str(scratch / "output.txt"),
            "model": self.model or "default",
        }
        for key, text in [
            ("prompt_file", prompt),
            ("system_file", system_for(env["HARNESS_RUA_PURPOSE"]) + "\n" + EXECUTION_MODE),
            ("user_file", prompt),
            ("output_file", ""),
        ]:
            Path(values[key]).write_text(text)
        expanded = {
            "{images_space}": [str(p) for p in images],
            "{image_flags_i}": [v for p in images for v in ("-i", str(p))],
            "{image_flags_f}": [v for p in images for v in ("-f", str(p))],
        }
        command = []
        for token in shlex.split(self.cmd_template):
            if token in expanded:
                command += expanded[token]
            else:
                command.append(token.format_map(values))
        command[0] = find_binary("custom-cli", command[0])
        env.update(
            HARNESS_RUA_PROMPT_FILE=values["prompt_file"],
            HARNESS_RUA_SYSTEM_FILE=values["system_file"],
            HARNESS_RUA_OUTPUT_FILE=values["output_file"],
            HARNESS_RUA_IMAGE_PATHS_JSON=json.dumps([str(p) for p in images]),
            HARNESS_RUA_MODEL=self.model or "default",
        )
        return command + self.extra_args, prompt

    def _parse_output(self, stdout, scratch):
        envelope = {}
        text = stdout
        if self.backend == "codex-cli":
            rows = []
            for line in stdout.splitlines():
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
            envelope = rows
            text = ""
            path = scratch / "output.txt"
            if path.exists() and path.read_text().strip():
                text = path.read_text()
            else:
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    item = row.get("item", {})
                    if item.get("type") in {"agent_message", "assistant_message"}:
                        text = item.get("text", text)
                    if row.get("type") == "assistant":
                        text = row.get("text", text)
        else:
            path = scratch / "output.txt"
            if self.backend == "custom-cli" and path.exists() and path.read_text().strip():
                text = path.read_text()
            try:
                obj = parse_json_response(text)
                envelope = obj
                text = obj.get("result", obj.get("response", text))
                if obj.get("is_error"):
                    raise CLIInfrastructureError("CLI reported error: " + redact(str(text)))
            except ValueError:
                pass
        return text, _usage(envelope)

    def complete(self, messages, purpose="general"):
        messages = request_messages(messages, purpose)
        request_deadline = time.monotonic() + self._budget()
        with tempfile.TemporaryDirectory(prefix="rua-cli-") as directory:
            scratch = Path(directory).resolve()
            env = self._environment(scratch)
            env["HARNESS_RUA_PURPOSE"] = purpose
            if self.reasoning_effort:
                env["HARNESS_RUA_REASONING_EFFORT"] = self.reasoning_effort
            for attempt in range(2):
                self._budget()
                if time.monotonic() >= request_deadline:
                    raise CLIInfrastructureError("CLI request timed out")
                self.calls += 1
                if self.logger:
                    self.logger.begin_request(self, purpose)
                started = time.monotonic()
                sink = self.logger or SimpleNamespace(
                    path=scratch / "trajectories/request.jsonl", bundle_root=None
                )
                logged, refs, paths = messages_for_log(
                    messages, sink, self.calls, return_paths=True
                )
                images = []
                for i, path in enumerate(paths):
                    dest = scratch / f"img_{i}.png"
                    shutil.copy2(path, dest)
                    images.append(dest)
                (scratch / "output.txt").write_text("")
                prompt = build_cli_prompt(
                    messages, images, include_tool_schemas=not purpose.startswith("decide_")
                )
                if attempt:
                    prompt += render("retry")
                raw = {
                    "reasoning_effort": self.reasoning_effort,
                    "backend": self.backend,
                    "model": self.model or "default",
                    "exit_code": None,
                    **prompt_record(prompt),
                    "prompt_format": "stateless-robot-cli-v1",
                }
                tokens = (0, 0)
                try:
                    command, payload = (
                        self._custom(scratch, images, prompt, env)
                        if self.backend == "custom-cli"
                        else self._command(scratch, images, prompt, env)
                    )
                    # Bound fallback/retry to the original request's budget, not another full timeout.
                    self._request_deadline = request_deadline
                    try:
                        stdout, stderr, code = self._run(command, payload, scratch, env)
                    except CLIInfrastructureError as exc:
                        # Only negotiate an unsupported legacy input format, never reuse its output.
                        if (
                            not purpose.startswith("decide_")
                            and self.backend == "claude-cli"
                            and images
                            and not self._read_fallback
                            and getattr(exc, "failure_kind", None) == "cli_exit"
                            and re.search(
                                r"stream-json image content blocks unsupported",
                                exc.diagnostics["stderr"],
                                re.I,
                            )
                        ):
                            raw["compatibility_fallback"] = exc.diagnostics
                            self._read_fallback = True
                            command, payload = self._command(scratch, images, prompt, env)
                            stdout, stderr, code = self._run(command, payload, scratch, env)
                        else:
                            raise
                    finally:
                        self._request_deadline = None
                    raw.update(
                        exit_code=code, **self._trace(stdout, stderr, code, scratch, purpose)
                    )
                    if self.backend == "codex-cli":
                        raw.update(summary_mode=self.summary_mode, **public_metadata(stdout))
                        if self.summary_mode == "none":
                            raw["reasoning_summary"] = []
                    else:
                        raw["raw_text"] = redact(stdout)
                    text, tokens = self._parse_output(stdout, scratch)
                    raw.update(raw_text=redact(text))
                    parsed = parse_json_response(text, strict=purpose.startswith("decide_"))
                    raw.update(parsed=parsed)
                except Exception as exc:
                    if not isinstance(exc, EpisodeBudgetExceeded) and (
                        isinstance(exc, OSError)
                        or (isinstance(exc, ValueError) and raw.get("exit_code") != 0)
                    ):
                        exc = CLIInfrastructureError(redact(str(exc)))
                    raw.update(getattr(exc, "diagnostics", {}))
                    if isinstance(exc, (CLIInfrastructureError, EpisodeBudgetExceeded)):
                        raw["response_discarded"] = True
                    if isinstance(exc, EpisodeBudgetExceeded):
                        kind = "episode_budget"
                    elif isinstance(exc, ValueError) and raw.get("exit_code") == 0:
                        kind = "model_json"
                    else:
                        kind = (
                            getattr(exc, "failure_kind", None) or classify(str(exc)) or "cli_exit"
                        )
                    exc.failure_kind = kind
                    raw.update(
                        failure_kind=kind,
                        exit_code=getattr(exc, "exit_code", raw.get("exit_code")),
                        error_type=type(exc).__name__,
                        message=redact(str(exc)),
                        infra_crash=getattr(exc, "infra_crash", False),
                    )
                    if self.logger:
                        self.logger.append(
                            LLMCallEvent(
                                purpose=purpose,
                                messages=logged,
                                image_refs=refs,
                                latency_ms=(time.monotonic() - started) * 1000,
                                raw_response=redact(raw),
                                prompt_tokens=tokens[0],
                                completion_tokens=tokens[1],
                            )
                        )
                    if (
                        not purpose.startswith("decide_")
                        and isinstance(exc, ValueError)
                        and raw.get("exit_code") == 0
                        and attempt == 0
                    ):
                        continue
                    raise exc
                if self.logger:
                    self.logger.append(
                        LLMCallEvent(
                            purpose=purpose,
                            messages=logged,
                            image_refs=refs,
                            latency_ms=(time.monotonic() - started) * 1000,
                            raw_response=redact(raw),
                            prompt_tokens=tokens[0],
                            completion_tokens=tokens[1],
                        )
                    )
                return parsed
        raise ValueError("CLI did not return a JSON object")


class CodexCLIClient(CLIClient):
    backend = "codex-cli"


class ClaudeCLIClient(CLIClient):
    backend = "claude-cli"


class GeminiCLIClient(CLIClient):
    backend = "gemini-cli"


class CustomCLIClient(CLIClient):
    backend = "custom-cli"
