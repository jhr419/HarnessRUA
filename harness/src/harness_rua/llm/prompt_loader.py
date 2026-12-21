"""Single-pass interpolation of trusted, versioned package resources."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from string import Template

ROOT = Path(__file__).parents[1] / "prompts"
VERSION = "0.1.0"


@lru_cache
def template(name):
    if not name.isidentifier():
        raise ValueError(name)
    return Template((ROOT / (name + ".md")).read_text(encoding="utf8").rstrip("\n"))


def render(name, **variables):
    return template(name).substitute(variables)


def system_for(purpose):
    parts = [render("system")]
    if purpose in {"init_plan", "recovery", "scene_review"}:
        parts.append(render(purpose))
    return " ".join(parts)


def prompt_record(text):
    if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False, sort_keys=True)
    return dict(
        prompt_version=VERSION,
        prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
        rendered_prompt=text,
    )
