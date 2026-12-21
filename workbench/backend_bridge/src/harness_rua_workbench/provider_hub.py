"""Private profiles, public projections and subprocess-only credentials."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from threading import RLock
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from harness_rua_workbench.settings import setting

Backend = Literal[
    "api", "codex-cli", "claude-cli", "gemini-cli", "custom-cli", "scripted"
]
Effort = Literal["low", "medium", "high", "xhigh"]


class ModelProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    profile_id: str = Field(
        default_factory=lambda: uuid4().hex, pattern=r"^[a-zA-Z0-9_-]{1,80}$"
    )
    name: str = Field(min_length=1, max_length=120)
    llm_backend: Backend
    base_url: str = ""
    api_key: str = Field(default="", repr=False)
    model: str = ""
    llm_cli_bin: str = ""
    llm_cli_cmd: str = ""
    llm_cli_extra_args: str = ""
    reasoning_effort: Effort | None = None
    llm_timeout_s: float = Field(default=120, gt=0, le=86400)
    timeout_s: float = Field(default=420, gt=0, le=86400)
    max_completion_tokens: int = Field(default=2048, gt=0)

    def public(self):
        mask = (
            "••••" + self.api_key[-4:]
            if len(self.api_key) > 8
            else "••••"
            if self.api_key
            else ""
        )
        return dict(
            self.model_dump(exclude={"api_key"}),
            has_api_key=bool(self.api_key),
            api_key_masked=mask,
        )

    def environment(self):
        if self.llm_backend == "api":
            return {
                k: v
                for k, v in (
                    ("OPENAI_API_KEY", self.api_key),
                    ("OPENAI_BASE_URL", self.base_url),
                )
                if v
            }
        if self.llm_backend.endswith("-cli"):
            return {
                k: v
                for k, v in (
                    ("HARNESS_RUA_LLM_CLI_BIN", self.llm_cli_bin),
                    ("HARNESS_RUA_LLM_CLI_CMD", self.llm_cli_cmd),
                    ("HARNESS_RUA_LLM_CLI_EXTRA_ARGS", self.llm_cli_extra_args),
                )
                if v
            }
        return {}

    def options(self):
        return self.model_dump(
            include={
                "llm_backend",
                "model",
                "reasoning_effort",
                "llm_timeout_s",
                "timeout_s",
                "max_completion_tokens",
            },
            exclude_none=True,
        )

    def flags(self):
        return [
            s
            for k, v in self.options().items()
            if v != ""
            for s in ("--" + k.replace("_", "-"), str(v))
        ]


def defaults():
    return [
        ModelProfile(
            profile_id=i, name=n, llm_backend=b, model=m, base_url=u, reasoning_effort=e
        )
        for i, n, b, m, u, e in [
            ("codex", "Codex CLI", "codex-cli", "gpt-6.3-astra", "", "high"),
            ("claude", "Claude CLI", "claude-cli", "sonnet", "", None),
            ("gemini", "Gemini CLI", "gemini-cli", "auto", "", None),
            (
                "openai",
                "OpenAI / Compatible API",
                "api",
                "gpt-5.4",
                "https://api.openai.com/v1",
                None,
            ),
            (
                "local",
                "Local vLLM / Qwen SFT",
                "api",
                "Qwen3.5-4B",
                "http://127.0.0.1:8000/v1",
                None,
            ),
            ("stub", "MuJoCo · 离线脚本", "scripted", "scripted", "", None),
        ]
    ]


def clean(value, key=""):
    if isinstance(value, str):
        if key:
            value = value.replace(key, "[REDACTED]")
        return re.sub(
            r"(?i)(bearer\s+|\bsk-|(?:api_key|token)=)[^\s,\"']+", "[REDACTED]", value
        )
    if isinstance(value, dict):
        return {
            k: clean(v, key)
            for k, v in value.items()
            if k.lower()
            not in {
                "api_key",
                "authorization",
                "access_token",
                "token",
                "openai_api_key",
            }
        }
    if isinstance(value, list):
        return [clean(x, key) for x in value]
    return value


class ProviderHub:
    def __init__(self, harness):
        self.harness = harness
        self.path = (
            Path(
                setting("WORKBENCH_CONFIG_DIR", "~/.config/harness-rua-workbench")
            ).expanduser()
            / "providers.json"
        )
        self.lock = RLock()
        self.profiles = {}
        self.active = None
        self.probes = []
        self.expires = 0

    def load(self):
        if self.profiles:
            return
        if self.path.is_symlink():
            raise HTTPException(403, "配置文件不能为符号链接")
        if self.path.exists():
            self.path.chmod(0o600)
            try:
                raw = json.loads(self.path.read_text())
                profiles = [ModelProfile.model_validate(p) for p in raw["profiles"]]
                self.active = raw["active_profile_id"]
                if self.active not in [p.profile_id for p in profiles]:
                    raise ValueError()
            except (ValueError, TypeError, KeyError):
                raise HTTPException(500, "配置文件无效，原文件已保留") from None
            self.profiles = {p.profile_id: p for p in profiles}
        else:
            self.profiles = {p.profile_id: p for p in defaults()}
            self.active = "codex"
            self.save()

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent)
        try:
            with os.fdopen(fd, "w") as f:
                os.fchmod(f.fileno(), 0o600)
                json.dump(
                    {
                        "active_profile_id": self.active,
                        "profiles": [p.model_dump() for p in self.profiles.values()],
                    },
                    f,
                )
            os.replace(tmp, self.path)
        finally:
            Path(tmp).unlink(missing_ok=True)

    def get(self, pid=None):
        with self.lock:
            self.load()
            if pid is not None and not isinstance(pid, str):
                raise HTTPException(422, "无效的配置编号")
            if (pid or self.active) not in self.profiles:
                raise HTTPException(404, "配置不存在")
            return self.profiles[pid or self.active]

    def resolve(self, data, base=None):
        raw = base.model_dump() if base else {}
        if not isinstance(data, dict):
            raise HTTPException(422, "配置必须是 JSON 对象")
        patch = dict(data)
        for k in ("has_api_key", "api_key_masked", "profile_id", "clone_from"):
            patch.pop(k, None)
        if patch.pop("clear_api_key", False):
            patch["api_key"] = ""
        elif base and not patch.get("api_key"):
            patch.pop("api_key", None)
        if (
            base
            and base.api_key
            and "api_key" not in patch
            and patch.get("base_url", base.base_url) != base.base_url
        ):
            raise HTTPException(422, "更改 API 地址时请重新输入或清除密钥")
        raw.update(patch)
        if raw.get("llm_backend") != "api":
            raw.update(api_key="", base_url="")
        try:
            p = ModelProfile.model_validate(raw)
            if p.base_url:
                u = urlsplit(p.base_url)
                if (
                    u.scheme not in ("http", "https")
                    or not u.hostname
                    or u.username is not None
                    or u.query
                    or u.fragment
                ):
                    raise ValueError()
            for v in p.model_dump(exclude={"api_key"}).values():
                if isinstance(v, str) and (
                    "\x00" in v
                    or clean(v, p.api_key) != v
                    or re.search(r"(?i)--(?:api-key|token|password)\b", v)
                ):
                    raise ValueError()
            if "\x00" in p.api_key:
                raise ValueError()
            return p
        except (ValidationError, ValueError):
            raise HTTPException(
                422, "请检查模型配置。地址、参数和模型名中不得包含凭据"
            ) from None

    def change(self, op, pid=None, data=None):
        with self.lock:
            self.load()
            if op == "create":
                source = (
                    self.get(data["clone_from"]) if data.get("clone_from") else None
                )
                p = self.resolve(data, source).model_copy(
                    update={"profile_id": uuid4().hex}
                )
                self.profiles[p.profile_id] = p
            else:
                if not pid:
                    raise HTTPException(422, "缺少 profile_id")
                p = self.get(pid)
                if op == "delete":
                    if len(self.profiles) == 1:
                        raise HTTPException(409, "至少保留一个配置")
                    del self.profiles[pid]
                    if self.active == pid:
                        self.active = next(iter(self.profiles))
                elif op == "activate":
                    self.active = pid
                else:
                    p = self.resolve(data, p)
                    self.profiles[pid] = p
            self.save()
            self.expires = 0
            return dict(**p.public(), active_profile_id=self.active)

    def status(self, refresh=False):
        with self.lock:
            self.load()
            if self.harness and (refresh or self.expires < time.monotonic()):
                custom = next(
                    (
                        p.llm_cli_cmd
                        for p in self.profiles.values()
                        if p.llm_backend == "custom-cli" and p.llm_cli_cmd
                    ),
                    "",
                )
                env = {"HARNESS_RUA_LLM_CLI_CMD": custom} if custom else {}
                self.probes = clean(
                    self.harness.query(["--probe-backends-json"], env, timeout=7)[
                        "backends"
                    ]
                )
                self.expires = time.monotonic() + 15
            return {
                "profiles": [p.public() for p in self.profiles.values()],
                "active_profile_id": self.active,
                "backends": self.probes,
            }

    def test(self, data):
        if not self.harness:
            raise HTTPException(503, "未连接 Harness")
        patch = data.get("overrides", data)
        p = self.resolve(patch, self.get(data.get("profile_id")))
        result = self.harness.query(
            ["--check-llm", *p.flags()], p.environment(), p.llm_timeout_s + 8
        )
        return clean(
            {
                "ok": bool(result.get("ok")),
                "elapsed_s": result.get("elapsed_s"),
                "bbox_1000": (result.get("parsed") or {}).get("bbox_1000"),
                "advice": result.get("advice"),
                "error": result.get("error"),
            },
            p.api_key,
        )

    def login(self, data, local):
        backend = data.get("llm_backend", data.get("backend"))
        args = {
            "codex-cli": ["login"],
            "claude-cli": ["auth", "login"],
            "gemini-cli": [],
        }
        binary = next(
            (b["binary"] for b in self.status()["backends"] if b["backend"] == backend),
            None,
        )
        if backend not in args or not binary:
            raise HTTPException(409, "请先在运行工作台的主机安装 CLI")
        cmd = shlex.join([binary, *args[backend]])
        launch = data.get("launch_terminal") is True
        if launch:
            if not local or sys.platform != "darwin":
                raise HTTPException(403, "仅限本机 macOS 终端")
            proc = subprocess.run(
                [
                    "osascript",
                    "-e",
                    'on run argv\ntell application "Terminal" to do script (item 1 of argv)\nend run',
                    cmd,
                ],
                capture_output=True,
                timeout=10,
                check=False,
            )
            if proc.returncode:
                raise HTTPException(409, "终端启动失败，请复制命令手动登录")
        return {"command": cmd, "launched": launch}
