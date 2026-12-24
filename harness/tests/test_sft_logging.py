from copy import deepcopy
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from PIL import Image

from harness_rua.core.event_log import EpisodeEndEvent, EpisodeStartEvent, EventLogger
from harness_rua.llm.client import OpenAICompatibleClient, ScriptedMockLLMClient, image_part
from harness_rua.runner.episode_runner import run_single_episode


def api_response(content='{"ok":true}', finish_reason="stop"):
    return SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=4),
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(tool_calls=None, content=content),
            )
        ],
        model_dump=lambda **_: {
            "choices": [{"finish_reason": finish_reason, "message": {"content": content}}]
        },
    )


def image_messages():
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Locate the target."},
                image_part(np.full((8, 10, 3), (255, 0, 0), np.uint8)),
                image_part(np.full((8, 10, 3), (0, 255, 0), np.uint8)),
            ],
        }
    ]


@pytest.mark.parametrize("kind", ["api", "mock"])
def test_sft_png_paths_messages_and_unmodified_request(tmp_path, kind):
    logger = EventLogger(tmp_path / "trajectories" / "job.jsonl")
    requests = []
    client = (
        ScriptedMockLLMClient(logger=logger)
        if kind == "mock"
        else OpenAICompatibleClient(model="test", base_url="http://localhost:1/v1", logger=logger)
    )
    if kind == "api":

        def create(**kwargs):
            requests.append(kwargs)
            return api_response()

        client.client.chat.completions.create = create
    original = image_messages()
    before = deepcopy(original)
    try:
        client.complete(original, purpose="verify_done")
        assert original == before
        wire = requests[0]["messages"] if requests else client.messages[0]
        assert wire[-1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
        event = logger.events[0]
        assert event["purpose"] == "verify_done"
        assert event["image_refs"] == [f"sft_frames/job/call_001_img_{i}.png" for i in range(2)]
        for i, ref in enumerate(event["image_refs"]):
            path = tmp_path / ref
            with Image.open(path) as saved:
                assert saved.size == (10, 8)
                np.testing.assert_array_equal(
                    np.array(saved)[0, 0], (255, 0, 0) if i == 0 else (0, 255, 0)
                )
            assert event["messages"][-1]["content"][i + 1]["image_url"]["url"] == ref
        assert "data:image/png;base64," not in logger.path.read_text()
        client.complete(original)
        assert logger.events[-1]["purpose"] == "general"
        assert logger.events[-1]["image_refs"][0].endswith("call_002_img_0.png")
    finally:
        if kind == "api":
            client.client.close()
        logger.close()


def test_empty_length_completion_retries_once_without_cap(tmp_path):
    logger = EventLogger(tmp_path / "trajectories" / "limited.jsonl")
    client = OpenAICompatibleClient(model="test", base_url="http://localhost:1/v1", logger=logger)
    requests = []

    def create(**kwargs):
        requests.append(deepcopy(kwargs))
        return api_response(None, "length") if len(requests) == 1 else api_response()

    client.client.chat.completions.create = create
    try:
        assert client.complete(image_messages(), purpose="detect_target") == {"ok": True}
        assert requests[0]["max_completion_tokens"] == 2048
        assert "max_completion_tokens" not in requests[1]
        assert requests[0]["messages"] == requests[1]["messages"]
        assert client.calls == 2 and len(logger.events) == 2
        assert all(e["purpose"] == "detect_target" for e in logger.events)
        assert logger.events[0]["image_refs"] != logger.events[1]["image_refs"]
        assert logger.events[0]["raw_response"]["choices"][0]["finish_reason"] == "length"
    finally:
        client.client.close()
        logger.close()


@pytest.mark.parametrize(
    "cap,content,finish,expected_calls",
    [
        (None, '{"ok":true}', "stop", 1),
        (17, '{"ok":true}', "length", 1),
        (17, None, "length", 2),
        (None, None, "length", 1),
    ],
)
def test_token_limit_configuration_and_bounded_fallback(cap, content, finish, expected_calls):
    client = OpenAICompatibleClient(
        model="test", base_url="http://localhost:1/v1", max_completion_tokens=cap
    )
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return api_response(content, finish)

    client.client.chat.completions.create = create
    try:
        if content is None:
            with pytest.raises(ValueError, match="no visible JSON"):
                client.complete([{"role": "user", "content": "test"}])
        else:
            assert client.complete([{"role": "user", "content": "test"}]) == {"ok": True}
        assert len(calls) == expected_calls
        assert calls[0].get("max_completion_tokens") == cap
        assert client.calls == expected_calls
    finally:
        client.client.close()


def test_failed_api_call_retains_sft_input_and_infra_classification(tmp_path):
    logger = EventLogger(tmp_path / "trajectories" / "failure.jsonl")
    client = OpenAICompatibleClient(model="test", base_url="http://localhost:1/v1", logger=logger)

    def fail(**kwargs):
        raise httpx.ConnectError("injected network outage")

    client.client.chat.completions.create = fail
    try:
        with pytest.raises(httpx.ConnectError):
            client.complete(image_messages(), purpose="recovery")
        event = logger.events[0]
        assert event["purpose"] == "recovery" and len(event["image_refs"]) == 2
        assert event["raw_response"]["infra_crash"]
        assert "base64" not in logger.path.read_text()
    finally:
        client.client.close()
        logger.close()


def test_episode_retry_archives_matching_sft_images(tmp_path):
    path = tmp_path / "trajectories/job.jsonl"
    logger = EventLogger(path)
    logger.append(EpisodeStartEvent(job_id="job"))
    client = ScriptedMockLLMClient(logger=logger)
    client.complete(image_messages())
    ref = logger.events[-1]["image_refs"][0]
    original_png = (tmp_path / ref).read_bytes()
    logger.append(
        EpisodeEndEvent(
            harness_done=False,
            objective_success=False,
            infra_crash=True,
            metrics={"job_id": "job", "infra_crash": True},
        )
    )
    logger.close()
    result = run_single_episode(
        {
            "job_id": "job",
            "output_dir": str(tmp_path),
            "env": "mujoco_stub",
            "model": "scripted",
            "timeout_s": 15,
        }
    )
    assert result["harness_done"] and not result["infra_crash"]
    archived = list((path.parent / "attempts").glob("*/trajectories/job.jsonl"))
    assert len(archived) == 1
    old = next(e for e in EventLogger.read(archived[0]) if e["type"] == "LLMCallEvent")
    assert (archived[0].parent.parent / old["image_refs"][0]).read_bytes() == original_png
    new = next(e for e in EventLogger.read(path) if e["type"] == "LLMCallEvent")
    assert (tmp_path / new["image_refs"][0]).read_bytes() != original_png
    assert new["purpose"] == "agent_decision"
