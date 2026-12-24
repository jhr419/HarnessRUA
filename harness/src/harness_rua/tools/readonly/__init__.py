"""Opt-in Python registry. Deliberately absent from model-visible tool_schemas()."""

import json
import time
from pathlib import Path
from threading import RLock
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from harness_rua.tools.tier1_core import ToolError

from .candidates import Bounds, Constraints, generate
from .geometry import object_summary, region_summary
from .snapshot import Frozen, ObservationSnapshot, _save, digest
from .sweep import evaluate


class Query(Frozen):
    observation_id: str


class ObjectQuery(Query):
    target_ref: str
    features: tuple[Literal["contour", "annotation", "sections", "axes"], ...] = ()


class RegionQuery(Query):
    dest_ref: str
    features: tuple[Literal["normal", "slot", "opening", "obstacles"], ...] = ()


class PlanQuery(Query):
    step_ref: str
    constraints: Constraints = Constraints()
    limit: int = Field(default=4, ge=1, le=24, strict=True)


class CheckQuery(Query):
    candidate_id: str


QUERIES = {
    "perc_get_object_geometry": ObjectQuery,
    "perc_get_region_geometry": RegionQuery,
    "plan_manipulation_candidates": PlanQuery,
    "check_motion_feasibility": CheckQuery,
}


def _json(value):
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(type(value).__name__)


class ReadOnlyTools:
    def __init__(self, snapshot: ObservationSnapshot, bundle_root: Path, *, bounds=Bounds()):
        self._scene = ObservationSnapshot.model_validate(snapshot.model_dump())
        self._bounds = Bounds.model_validate(bounds.model_dump())
        self._root = Path(bundle_root)
        self._root.mkdir(parents=True, exist_ok=True)
        self._snapshot_ref = _save(self._root, ".json", self._scene.model_dump_json().encode())
        self._candidates = {}
        self._lock = RLock()

    def call(self, name, arguments):
        with self._lock:
            if name not in QUERIES:
                raise ToolError("EXC_UNAUTHORIZED_TOOL")
            request = QUERIES[name].model_validate(arguments)
            scene = self._scene
            if request.observation_id != scene.observation_id:
                raise ToolError("EXC_STALE_OBSERVATION")
            start = time.perf_counter()
            data, reasons, refs = self._query(request)
            result = dict(
                observation_id=scene.observation_id,
                scene_version=scene.scene_version,
                source=scene.source,
                frame=scene.frame,
                units=scene.units,
                timestamp_s=scene.timestamp_s,
                calibration=scene.calibration,
                availability="unknown"
                if not data or data.get("candidates") == [] or data.get("verdict") == "uncertain"
                else "partial"
                if reasons
                else "available",
                evidence=[self._snapshot_ref, *refs],
                unknown=list(dict.fromkeys(reasons)),
                data=data,
            )
            raw = json.dumps(result, allow_nan=False, default=_json, separators=(",", ":"))
            result = json.loads(raw)
            audit = dict(
                name=name,
                arguments=request.model_dump(mode="json"),
                result=result,
                bounds=self._bounds.model_dump(),
                elapsed_ms=1000 * (time.perf_counter() - start),
                bytes=len(raw.encode()),
            )
            path = self._root / "geometry_queries.jsonl"
            if path.is_symlink():
                raise ValueError("Invalid audit path")
            with path.open("a", encoding="utf8") as f:
                f.write(json.dumps(audit, allow_nan=False) + "\n")
            return result

    def resolve(self, candidate_id):
        with self._lock:
            if candidate_id not in self._candidates:
                raise ToolError("EXC_UNKNOWN_CANDIDATE")
            return self._candidates[candidate_id].model_copy(deep=True)

    def _query(self, q):
        scene = self._scene
        if isinstance(q, (ObjectQuery, RegionQuery)):
            b = scene.body(q.target_ref if isinstance(q, ObjectQuery) else q.dest_ref)
            if b is None:
                return {}, ["missing geometry", *scene.unknown], []
            if isinstance(q, ObjectQuery):
                return object_summary(b, self._root, q.features)
            return region_summary(scene, b)
        if isinstance(q, PlanQuery):
            return self._plan(q)
        candidate = self._candidates.get(q.candidate_id)
        if candidate is None:
            raise ToolError("EXC_UNKNOWN_CANDIDATE")
        result, reasons = evaluate(scene, candidate, self._bounds)
        return result, reasons, [q.candidate_id]

    def _plan(self, q):
        scene = self._scene
        step = next((s for s in scene.steps if s.ref == q.step_ref), None)
        if not step:
            return {}, ["unknown step"], []
        rows = []
        seen = set()
        rejected = []
        try:
            for plan in generate(scene, step, q.constraints, self._bounds, expanded=q.limit > 4):
                key = plan.path_key
                if key in seen:
                    continue
                seen.add(key)
                if plan.previously_failed(scene):
                    rejected.append(dict(path_key=key, reason="previously failed path"))
                    continue
                cid = "candidate-" + digest(
                    [scene.observation_id, step.ref, key, self._bounds.model_dump()]
                )
                self._candidates[cid] = plan
                rows.append(plan.summary(cid))
                if len(rows) >= q.limit:
                    break
        except (ValueError, ToolError) as ex:
            return dict(candidates=[], rejected=rejected), [str(ex)], []
        reasons = list(scene.unknown)
        for k in (step.target, step.dest):
            reasons.extend(scene.body(k).unknown)
        if not rows:
            reasons.append("no distinct unfailed path")
        return dict(candidates=rows, rejected=rejected), reasons, [step.target, step.dest]
