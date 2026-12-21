import base64
import os
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
from harness_rua_workbench.protocol import (
    CameraFramePacket,
    ControlCommand,
    ManualToolInvokeRequest,
    SyncedEventRecord,
    decode_u16_zlib_b64_to_depth_m,
    encode_depth_m_to_u16_zlib_b64,
)
from pydantic import ValidationError


def test_depth_round_trip_is_little_endian_millimetres():
    depth = np.array([[0, 1.234, 65.535], [float("nan"), -1, 99]])
    encoded = encode_depth_m_to_u16_zlib_b64(depth)
    raw = zlib.decompress(base64.b64decode(encoded))
    assert raw == np.array([[0, 1234, 65535], [0, 0, 65535]], dtype="<u2").tobytes()
    result = decode_u16_zlib_b64_to_depth_m(encoded, 3, 2)
    np.testing.assert_allclose(
        result, [[0, 1.234, 65.535], [0, 0, 65.535]], atol=0.00001
    )


def test_depth_rejects_invalid_shape_and_payload():
    with pytest.raises(ValueError):
        encode_depth_m_to_u16_zlib_b64(np.array([1]))
    encoded = encode_depth_m_to_u16_zlib_b64(np.zeros((2, 2)))
    for width, height in [(0, 2), (3, 2), (100000, 100000)]:
        with pytest.raises(ValueError):
            decode_u16_zlib_b64_to_depth_m(encoded, width, height)
    with pytest.raises(ValueError):
        decode_u16_zlib_b64_to_depth_m(
            base64.b64encode(base64.b64decode(encoded) + b"extra").decode(), 2, 2
        )


def test_protocol_validation_and_unknown_fields_round_trip():
    record = SyncedEventRecord(
        event_index=0,
        type="ProducerEvent",
        wall_clock_s=0,
        sim_time_s=0,
        video_frame_idx=0,
        extra_context={"x": 3},
    )
    assert record.model_dump()["extra_context"] == {"x": 3}
    with pytest.raises(ValidationError):
        ControlCommand(command="unknown")
    with pytest.raises(ValidationError):
        ManualToolInvokeRequest(name="")
    assert ControlCommand(command="step_tool").command == "step_tool"
    CameraFramePacket(
        camera_id="custom",
        width=2,
        height=2,
        rgb_jpeg_b64="",
        K=np.eye(3).tolist(),
        cam_to_world=np.eye(4).tolist(),
    )


def test_clean_replay_environment_has_no_simulators():
    code = """
import importlib.abc
import sys
class RejectSimulatorImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'mujoco', 'libero', 'harness_rua', 'cv2'}:
            raise ImportError('Forbidden dependency: ' + fullname)
sys.meta_path.insert(0, RejectSimulatorImports())
from harness_rua_workbench.server import create_app
from harness_rua_workbench.episode_repo import EpisodeRepository
assert create_app(repository=EpisodeRepository([]))
from fastapi.testclient import TestClient
with TestClient(create_app(enable_live_demo=True)) as client:
    assert client.get("/api/v2/live/state").status_code == 200
"""
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        },
    )
