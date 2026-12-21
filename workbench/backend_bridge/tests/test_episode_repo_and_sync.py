import json
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from harness_rua_workbench.episode_repo import EpisodeRepository
from harness_rua_workbench.server import create_app


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def build_episode(root: Path, layout="legacy_v02", name="job"):
    if layout == "bundle_v1":
        folder = root / "episodes" / name
        event_path = folder / "events.jsonl"
        media = folder
        image_ref = "llm_frames/call_001_img_0.png"
        image = folder / image_ref
        video = media / "video.mp4"
        frames = media / "frames.jsonl"
        meta = media / "video.video.json"
    else:
        folder = root
        event_path = root / "trajectories" / f"{name}.jsonl"
        media = root / "media" / name
        image_ref = f"sft_frames/{name}/call_001_img_0.png"
        image = root / image_ref
        video = media / "continuous.mp4"
        frames = media / "continuous.frames.jsonl"
        meta = media / "continuous.video.json"
    records = [
        {"type": "EpisodeStartEvent", "timestamp": 100, "job_id": name,
         "config": {"benchmark": "fixture_suite", "model": "fixture_model", "seed": 3}},
        {"type": "StateEnterEvent", "timestamp": 100, "state_id": "observe",
         "snapshot": {"instruction": "Move fixture", "active_camera": "fixture_camera"}},
        {"type": "StateEnterEvent", "timestamp": 102, "state_id": "think"},
        {"type": "LLMCallEvent", "timestamp": 103, "purpose": "detect", "image_refs": [image_ref],
         "messages": [{"role": "user", "content": "inspect"}], "raw_response": {"bbox_1000": [1, 2, 3, 4]},
         "prompt_tokens": 15, "completion_tokens": 6, "producer_extension": "preserved"},
        {"type": "ToolEvent", "timestamp": 104, "state_id": "think", "retry_group": "group",
         "call": {"name": "fixture_tool", "arguments": {"value": 1}}, "result": {"ok": False}},
        {"type": "ToolEvent", "timestamp": 105, "state_id": "think", "retry_group": "group",
         "resolved": True, "is_l1_retry": True,
         "call": {"name": "fixture_tool", "arguments": {"value": 2}}, "result": {"ok": True}},
        {"type": "LLMCallEvent", "timestamp": 106, "purpose": "recovery", "image_refs": [image_ref]},
        {"type": "StateEnterEvent", "timestamp": 111, "state_id": "finish"},
        {"type": "EpisodeEndEvent", "timestamp": 112, "harness_done": True,
         "objective_success": False, "metrics": {"false_positive": True}},
    ]
    write_jsonl(event_path, records)
    write_jsonl(frames, [
        {"frame_index": 0, "simulation_time": 0, "wall_clock_elapsed_s": 0, "state_id": "observe",
         "cameras": ["fixture_camera"]},
        {"frame_index": 1, "simulation_time": .05, "wall_clock_elapsed_s": 1, "state_id": "observe"},
        {"frame_index": 2, "simulation_time": .10, "wall_clock_elapsed_s": 10, "state_id": "finish"},
    ])
    video.write_bytes(bytes(range(256)) * 4)
    meta.write_text(json.dumps({"fps": 20, "frames": 3, "camera_width": 512,
                                "camera_height": 512, "height": 552, "cameras": ["fixture_camera"]}))
    image.parent.mkdir(parents=True, exist_ok=True)
    image.write_bytes(b"fixture image")
    if layout == "bundle_v1":
        (folder / "manifest.json").write_text(json.dumps({
            "episode_uid": name, "job_id": name, "instruction": "Bundle instruction",
            "states": ["observe", "think", "finish"], "cameras": ["fixture_camera"],
            "tools_schema": [{"type": "function", "function": {"name": "fixture_tool",
                              "parameters": {"type": "object", "properties": {"value": {"type": "integer"}},
                                             "required": ["value"]}}}],
        }))
    return event_path, records


@pytest.fixture
def repository(tmp_path):
    build_episode(tmp_path / "new", "bundle_v1", "bundle")
    build_episode(tmp_path / "old")
    return EpisodeRepository([tmp_path])


def test_discover_both_layouts_and_static_thinking_cluster(repository):
    items = repository.list_episodes()
    assert {item.layout_kind for item in items} == {"bundle_v1", "legacy_v02"}
    for item in items:
        detail = repository.get_episode(item.episode_uid)
        assert [event.video_frame_idx for event in detail.events] == [0, 0, 1, 1, 1, 1, 1, 2, 2]
        assert [event.sim_time_s for event in detail.events[2:7]] == [.05] * 5
        assert detail.events[3].wall_clock_s == 3
        assert detail.events[3].model_extra["producer_extension"] == "preserved"
        assert detail.events[4].pruned_from_llm_context
        assert not detail.events[5].pruned_from_llm_context
        assert detail.events[3].resolved_image_urls == [
            f"/api/v2/episodes/{item.episode_uid}/assets/llm_frames/call_001_img_0.png"]
        assert detail.summary.llm_calls == 2
        assert detail.summary.tool_calls == 2
        assert detail.summary.prompt_tokens == 15
        assert detail.summary.completion_tokens == 6
        assert detail.summary.false_positive
        assert detail.header_height == 40
        assert detail.manifest.states
        assert detail.manifest.tools[0].name == "fixture_tool"
        assert detail.manifest.cameras[0].camera_id == "fixture_camera"
        instant = next(seg for seg in detail.state_segments if seg.state_id == "think")
        assert instant.start_frame == instant.end_frame == 1
        assert instant.start_event_idx == 2 and instant.end_event_idx == 6
    assert repository.get_episode("bundle").manifest.tools[0].parameters["required"] == ["value"]
    assert repository.get_episode("job").manifest.inferred


def test_explicit_frames_win_and_negative_indexes_use_wall_clock(tmp_path):
    path, rows = build_episode(tmp_path)
    rows[3].update(video_frame_idx=2, sim_time_s=7.5, wall_clock_s=9, event_index=30)
    rows[4].update(video_frame_idx=-1, sim_time_s=0, wall_clock_s=0, event_index=-1)
    write_jsonl(path, rows)
    detail = EpisodeRepository([tmp_path]).get_episode("job")
    assert detail.events[3].video_frame_idx == 2
    assert detail.events[3].sim_time_s == 7.5
    assert detail.events[3].wall_clock_s == 9
    assert detail.events[3].event_index == 30
    assert detail.events[4].video_frame_idx == 1
    assert detail.events[4].sim_time_s == .05
    assert detail.events[4].wall_clock_s == 4
    assert detail.events[4].event_index == 4


def test_bisect_boundaries_and_duplicate_clock_values(tmp_path):
    path, rows = build_episode(tmp_path)
    rows[3]["timestamp"] = 99
    rows[4]["timestamp"] = 101
    write_jsonl(path, rows)
    frames = tmp_path / "media/job/continuous.frames.jsonl"
    frame_rows = [json.loads(line) for line in frames.read_text().splitlines()]
    frame_rows[2]["wall_clock_elapsed_s"] = 1
    write_jsonl(frames, frame_rows)
    detail = EpisodeRepository([tmp_path]).get_episode("job")
    assert detail.events[3].video_frame_idx == 0
    assert detail.events[3].wall_clock_s == 0
    assert detail.events[4].video_frame_idx == 2  # bisect_right selects last exact match
    assert detail.events[-1].video_frame_idx == 2


def test_unresolved_or_later_failure_is_not_pruned(tmp_path):
    path, rows = build_episode(tmp_path)
    rows.insert(6, {**rows[4], "timestamp": 105.5})
    rows.insert(7, {**rows[4], "retry_group": "unresolved", "timestamp": 105.7})
    write_jsonl(path, rows)
    detail = EpisodeRepository([tmp_path]).get_episode("job")
    assert detail.events[4].pruned_from_llm_context
    assert not detail.events[6].pruned_from_llm_context
    assert not detail.events[7].pruned_from_llm_context


def test_range_exact_400_bytes_and_images(repository):
    with TestClient(create_app(repository=repository)) as client:
        response = client.get("/api/v2/episodes/job/video", headers={"Range": "bytes=100-499"})
        assert response.status_code == 206
        assert response.content == (bytes(range(256)) * 4)[100:500]
        assert response.headers["content-range"] == "bytes 100-499/1024"
        assert response.headers["content-length"] == "400"
        assert response.headers["accept-ranges"] == "bytes"
        assert response.headers["content-type"] == "video/mp4"
        detail = client.get("/api/v2/episodes/job").json()
        response = client.get(detail["events"][3]["resolved_image_urls"][0])
        assert response.content == b"fixture image"
        assert response.headers["x-content-type-options"] == "nosniff"


@pytest.mark.parametrize("header,expected,status", [
    (None, slice(None), 200), ("bytes=1000-", slice(1000, 1024), 206),
    ("bytes=-24", slice(1000, 1024), 206), ("bytes=-9999", slice(None), 206),
    ("bytes=1000-9999", slice(1000, 1024), 206), ("bytes=0-0", slice(0, 1), 206),
    ("bytes=1024-", None, 416), ("bytes=9-2", None, 416), ("bytes=-0", None, 416),
    ("bytes=0-1,4-6", None, 416), ("words=0-1", None, 416), ("bytes=-", None, 416),
])
def test_range_forms(repository, header, expected, status):
    with TestClient(create_app(repository=repository)) as client:
        response = client.get("/api/v2/episodes/job/video", headers={"Range": header} if header else {})
        assert response.status_code == status
        if expected is not None:
            assert response.content == (bytes(range(256)) * 4)[expected]
            assert int(response.headers["content-length"]) == len(response.content)
        else:
            assert response.headers["content-range"] == "bytes */1024"
        head = client.head("/api/v2/episodes/job/video", headers={"Range": header} if header else {})
        assert head.status_code == status
        assert head.content == b""
        assert head.headers["content-length"] == response.headers["content-length"]


def test_asset_traversal_symlinks_and_foreign_episode(tmp_path):
    build_episode(tmp_path)
    build_episode(tmp_path, "bundle_v1", "bundle")
    secret = tmp_path / "secret.png"
    secret.write_bytes(b"private")
    (tmp_path / "sft_frames/job/escape.png").symlink_to(secret)
    (tmp_path / "episodes/bundle/llm_frames/escape.png").symlink_to(secret)
    repo = EpisodeRepository([tmp_path])
    for uid in ("job", "bundle"):
        for relative in ("../secret.png", str(secret), "llm_frames/escape.png", "manifest.json",
                         "llm_frames/../secret.png", "llm_frames/..\\secret.png"):
            with pytest.raises(HTTPException) as exc:
                repo.asset_path(uid, relative)
            assert exc.value.status_code == 404
    path = tmp_path / "trajectories/job.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[3]["image_refs"] += ["../secret.png", "sft_frames/other/secret.png", str(secret), "sft_frames/job/escape.png"]
    write_jsonl(path, rows)
    assert len(repo.get_episode("job").events[3].resolved_image_urls) == 1


def test_incremental_rescan_collisions_removals_and_partial_writer(tmp_path):
    path, _ = build_episode(tmp_path / "a")
    with path.open("a") as stream:
        stream.write('{"type":')
    repo = EpisodeRepository([tmp_path, tmp_path / "a"])
    assert len(repo.list_episodes()) == 1
    original = repo._details["job"][1]
    assert repo.rescan()[0].episode_uid == "job"
    assert repo._details["job"][1] is original
    other, _ = build_episode(tmp_path / "b")
    assert len(repo.rescan()) == 2
    identifiers = {item.episode_uid for item in repo.list_episodes()}
    assert "job" in identifiers and len(identifiers) == 2
    assert {item.episode_uid for item in repo.rescan()} == identifiers
    copy = repo.get_episode("job")
    copy.events.clear()
    assert repo.get_episode("job").events
    other.unlink()
    assert len(repo.rescan()) == 1


def test_no_video_or_frames_and_keyframes_fallback(tmp_path):
    build_episode(tmp_path)
    media = tmp_path / "media/job"
    (media / "continuous.mp4").rename(media / "keyframes.mp4")
    assert EpisodeRepository([tmp_path]).get_episode("job").summary.has_video
    (media / "keyframes.mp4").unlink()
    (media / "continuous.frames.jsonl").unlink()
    repo = EpisodeRepository([tmp_path])
    detail = repo.get_episode("job")
    assert detail.video_url is None
    assert not detail.summary.has_video
    assert all(e.video_frame_idx == 0 for e in detail.events)
    assert detail.state_segments
    with TestClient(create_app(repository=repo)) as client:
        assert client.get("/api/v2/episodes/job/video").status_code == 404
        assert client.get("/api/v2/episodes/missing").status_code == 404
        assert client.get("/api/v2/mode").json()["has_live_target"] is False
        assert len(client.get("/api/v2/episodes?status=false_positive").json()) == 1
        assert client.get("/api/v2/episodes?status=success").json() == []
        assert client.get("/api/v2/episodes?model=other").json() == []
        build_episode(tmp_path, "bundle_v1", "new")
        assert len(client.post("/api/v2/episodes/rescan").json()) == 2


def test_corrupt_interior_row_reported_without_hiding_valid_episodes(tmp_path):
    path, _ = build_episode(tmp_path / "bad")
    path.write_text('{"type":\n{}\n')
    build_episode(tmp_path / "good", "bundle_v1", "valid")
    repo = EpisodeRepository([tmp_path])
    assert [item.episode_uid for item in repo.list_episodes()] == ["valid"]
    assert str(path) in repo.scan_errors


def test_non_monotonic_frame_clock_reported(tmp_path):
    build_episode(tmp_path)
    path = tmp_path / "media/job/continuous.frames.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[-1]["wall_clock_elapsed_s"] = .5
    write_jsonl(path, rows)
    repo = EpisodeRepository([tmp_path])
    assert not repo.list_episodes()
    assert "monotonic" in next(iter(repo.scan_errors.values()))


def test_entire_sft_directory_symlink_cannot_escape(tmp_path):
    build_episode(tmp_path / "run")
    root = tmp_path / "run/sft_frames/job"
    root.rename(tmp_path / "external")
    root.symlink_to(tmp_path / "external", target_is_directory=True)
    repo = EpisodeRepository([tmp_path / "run"])
    assert repo.get_episode("job").events[3].resolved_image_urls == []
    with pytest.raises(HTTPException):
        repo.asset_path("job", "llm_frames/call_001_img_0.png")


def test_empty_video_and_changed_event_cache(tmp_path):
    path, rows = build_episode(tmp_path)
    repo = EpisodeRepository([tmp_path])
    (tmp_path / "media/job/continuous.mp4").write_bytes(b"")
    with TestClient(create_app(repository=repo)) as client:
        assert client.get("/api/v2/episodes/job/video").content == b""
        response = client.get("/api/v2/episodes/job/video", headers={"range": "bytes=0-0"})
        assert response.status_code == 416
        assert response.headers["content-range"] == "bytes */0"
    rows[3]["prompt_tokens"] = 100
    write_jsonl(path, rows)
    assert repo.get_episode("job").summary.prompt_tokens == 100


def test_missing_manifest_and_multiple_instantaneous_states_are_preserved(tmp_path):
    path, rows = build_episode(tmp_path, "bundle_v1", "portable")
    path.with_name("manifest.json").unlink()
    rows.insert(6, {"type": "StateEnterEvent", "timestamp": 105.1, "state_id": "custom_reasoning"})
    rows.insert(7, {"type": "StateEnterEvent", "timestamp": 105.2, "state_id": "custom_verification"})
    write_jsonl(path, rows)
    # Copying just this bundle is sufficient; its parent need not be named episodes.
    repo = EpisodeRepository([path.parent])
    detail = repo.get_episode("portable")
    assert detail.manifest.inferred
    for state in ("think", "custom_reasoning", "custom_verification"):
        segment = next(s for s in detail.state_segments if s.state_id == state)
        assert segment.start_frame == segment.end_frame == 1
    assert {state.state_id for state in detail.manifest.states} >= {
        "custom_reasoning", "custom_verification"}
    assert detail.manifest.tools[0].parameters["properties"]["value"] == {"type": "integer"}
