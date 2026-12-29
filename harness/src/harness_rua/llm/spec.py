"""Backend routing independent of simulator imports."""

import os
from dataclasses import dataclass

from harness_rua.settings import setting


@dataclass(frozen=True)
class LLMSpec:
    backend: str
    model: str | None
    reasoning_effort: str | None = None


EFFORTS = ("off", "low", "medium", "high", "xhigh")


def resolve_llm_spec(llm_backend=None, model=None, reasoning_effort=None):
    backend = llm_backend or setting("LLM_BACKEND", "auto")
    allowed = {"auto", "api", "scripted", "codex-cli", "claude-cli", "gemini-cli", "custom-cli"}
    if backend not in allowed:
        raise ValueError(f"Unknown LLM backend: {backend}")
    prefix, sep, suffix = (model or "").partition(":")
    if prefix in allowed - {"auto", "api"}:
        if backend not in {"auto", prefix}:
            raise ValueError("Conflicting backend and model prefix")
        backend, model = prefix, suffix if sep and suffix else None
    if model and "@" in model and model.rsplit("@", 1)[1] in EFFORTS:
        model, level = model.rsplit("@", 1)
        if reasoning_effort and reasoning_effort != level:
            raise ValueError("Conflicting reasoning efforts")
        reasoning_effort = level
    reasoning_effort = reasoning_effort or setting("REASONING_EFFORT") or None
    if reasoning_effort is not None and reasoning_effort not in EFFORTS:
        raise ValueError("Invalid reasoning effort")
    if backend == "auto" and model in ("gpt-6.3", "gpt-6.3-astra"):
        backend = "codex-cli"
    if backend == "codex-cli" and model == "gpt-6.3":
        model = "gpt-6.3-astra"
    if backend == "auto":
        backend = "scripted" if model == "scripted" else "api"
    if backend == "scripted":
        model = "scripted"
    if backend == "codex-cli" and not reasoning_effort:
        reasoning_effort = "high"
    return LLMSpec(backend, model, reasoning_effort)


def resolve_job_spec(job_cfg):
    backend = job_cfg.get("llm_backend") or setting("LLM_BACKEND", "auto")
    model = job_cfg.get("model")
    if job_cfg.get("env") == "libero" and backend == "auto" and not model:
        return resolve_llm_spec(
            "codex-cli",
            "gpt-6.3-astra",
            job_cfg.get("reasoning_effort") or setting("REASONING_EFFORT", "high"),
        )
    if (
        model is None
        and backend == "auto"
        and "model" not in job_cfg
        and job_cfg.get("env", "mujoco_stub") == "mujoco_stub"
    ):
        model = "scripted"
    elif model is None and backend in {"auto", "api"}:
        model = os.getenv("MODEL_NAME")
    return resolve_llm_spec(backend, model, job_cfg.get("reasoning_effort"))
