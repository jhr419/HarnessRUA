"""Single-pass interpolation of trusted, versioned package resources."""

import hashlib
import json
import re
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
    match = re.fullmatch(r"decide_(?:s([0-3])_)?t([0-3])", purpose)
    if match:
        s, t = map(int, match.groups("3"))
        base, *actions = render("decide_matrix").split("<!-- actions -->")
        guidance = base.split("<!-- guidance -->")[: s + 1]
        return "\n".join(part.strip() for part in guidance) + "\nActions: " + actions[t].strip()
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
