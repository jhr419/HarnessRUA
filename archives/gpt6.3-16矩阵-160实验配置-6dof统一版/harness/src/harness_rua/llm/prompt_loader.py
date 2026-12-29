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


def system_for(purpose, *, geometry_tool="off", macro_dof=4):
    # Keep prompt routing explicit and per request, including CLI system files.
    if purpose.endswith("_triangulate"):
        purpose = purpose.removesuffix("_triangulate")
        geometry_tool = "triangulate"
    if purpose.endswith("_macro6"):
        purpose = purpose.removesuffix("_macro6")
        macro_dof = 6
    robo = purpose.startswith("decide_robodojo_")
    match = re.fullmatch(r"decide_(?:robodojo_)?(?:s([0-3])_)?t([0-3])", purpose)
    if match:
        s, t = map(int, match.groups("3"))
        matrix = render("decide_matrix_robodojo" if robo else "decide_matrix")
        baseline, _, geometry = matrix.partition("<!-- geometry -->")
        base, *actions = baseline.split("<!-- actions -->")
        if robo and t in (2, 3) and macro_dof == 6:
            actions[2:] = render("decide_robodojo_macro6").split("<!-- actions -->")
        guidance = base.split("<!-- guidance -->")[: s + 1]
        if robo and s == 3:
            from harness_rua.core.experience import library

            entries, texts = library()
            key = "bimanual-coordination"
            guidance.append(texts[key, "main"])
            # Only the short transferable lessons. Full playbooks name LIBERO-only tools.
            for related in entries[key].metadata.children:
                guidance.append(re.split(r"(?<=\.)\s+", texts[related, "main"], maxsplit=1)[0])
        text = "\n".join(part.strip() for part in guidance) + "\nActions: " + actions[t].strip()
        if robo and t in (1, 2, 3) and geometry_tool == "triangulate":
            text += "\n" + geometry.strip()
        return text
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
