"""Single-pass interpolation of trusted, versioned package resources."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from string import Template

ROOT = Path(__file__).parents[1] / "prompts"
VERSION = "0.4.0"


@lru_cache
def template(name):
    if not name.isidentifier():
        raise ValueError(name)
    return Template((ROOT / (name + ".md")).read_text(encoding="utf8").rstrip("\n"))


def render(name, *, task_skills=False, **variables):
    if name not in {"scene_review", "foresight"}:
        return template(name).substitute(variables)
    base, _, skills = template(name).template.partition("<!-- task-family -->")
    return base.rstrip() + ("\n\n" + skills.strip() if task_skills and skills else "")


def task_guidance(name):
    return template(name).template.partition("<!-- task-family -->")[2].strip()


def system_for(purpose):
    if purpose in ("decide_t0", "decide_t1", "decide_t2"):
        common, *actions = render("decide_s3").split("<!-- level -->")
        return common + actions[int(purpose[-1])].strip()
    parts = [render("system")]
    if purpose in {"init_plan", "recovery", "scene_review", "candidate_selection"}:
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
