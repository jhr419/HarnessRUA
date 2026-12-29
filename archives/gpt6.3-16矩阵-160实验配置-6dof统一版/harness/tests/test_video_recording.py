import json
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from harness_rua.runner.video import MultiCameraVideoRecorder


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="ffmpeg and ffprobe are required for encoding checks",
)
def test_continuous_dual_camera_h264_and_frame_manifest(tmp_path):
    path = tmp_path / "continuous.mp4"
    cameras = ("fixed", "wrist")
    recorder = MultiCameraVideoRecorder(path, cameras, width=64, height=64, fps=20)
    try:
        for n in range(10):
            views = {
                "fixed": np.full((64, 64, 3), (30 + n * 15, 20, 20), np.uint8),
                "wrist": np.full((64, 64, 3), (20, 30 + n * 15, 20), np.uint8),
            }
            recorder.capture(views, n * 0.05)
        with pytest.raises(ValueError, match="every configured camera"):
            recorder.capture({"fixed": views["fixed"]}, 0.5)
        with pytest.raises(ValueError, match="skipped or duplicated"):
            recorder.capture(views, 0.6)
    finally:
        recorder.close()
    recorder.close()
    probe = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)]
        )
    )
    stream = probe["streams"][0]
    assert stream["codec_name"] == "h264" and stream["pix_fmt"] == "yuv420p"
    assert (stream["width"], stream["height"]) == (128, 104)
    assert stream["nb_frames"] == "10" and stream["r_frame_rate"] == "20/1"
    manifest = [
        json.loads(line) for line in path.with_suffix(".frames.jsonl").read_text().splitlines()
    ]
    assert [f["frame_index"] for f in manifest] == list(range(10))
    assert all(f["cameras"] == list(cameras) for f in manifest)
    np.testing.assert_allclose(np.diff([f["simulation_time"] for f in manifest]), 0.05)
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    assert len(frames) == 10
    assert frames[-1][80, 32, 2] > frames[0][80, 32, 2] + 100
    assert frames[-1][80, 96, 1] > frames[0][80, 96, 1] + 100
