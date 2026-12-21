"""Validate a copied Episode Bundle without consulting a simulator or its original directory."""

import argparse
import json
import re
import subprocess
from pathlib import Path

from PIL import Image


def audit(root):
    from harness_rua.llm.redaction import redact

    for path in root.rglob("*"):
        if path.name == "providers.json" or path.is_symlink():
            raise ValueError(f"Unexpected private file or link: {path.name}")
        if path.suffix in {".json", ".jsonl", ".log", ".md", ".txt"}:
            for line in path.open():
                if redact(line) != line or re.search(r'(?i)"(?:api_key|password|token|secret)"\s*:\s*"(?!\[REDACTED\])[^"]+', line):
                    raise ValueError(f"Possible credential in {path.name}")
    manifest = json.loads((root / "manifest.json").read_text())
    events = [json.loads(x) for x in (root / "events.jsonl").read_text().splitlines()]
    frames = [json.loads(x) for x in (root / "frames.jsonl").read_text().splitlines()]
    assert manifest["status"] == "complete"
    assert [e["event_index"] for e in events] == list(range(len(events)))
    for field in ["wall_clock_s", "sim_time_s"]:
        assert all(a[field] <= b[field] + 1e-6 for a, b in zip(events, events[1:])), field
    assert all(0 <= e["video_frame_idx"] < len(frames) for e in events)
    for e in events:
        assert frames[e["video_frame_idx"]]["simulation_time"] <= e["sim_time_s"] + 1e-6
        for ref in e.get("image_refs", []):
            assert ref.startswith("llm_frames/") and ".." not in Path(ref).parts
            with Image.open(root / ref) as image:
                image.load()
    assert all("active_tool" in f for f in frames)
    assert all(
        b["simulation_time"] >= a["simulation_time"] - 1e-6
        for a, b in zip(frames, frames[1:])
        if b.get("frame_kind") != "snapshot"
    )
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(root / "video.mp4")],
        capture_output=True,
        text=True,
        check=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert int(stream["nb_frames"]) == len(frames)
    assert stream["codec_name"] == "h264" and stream["pix_fmt"] == "yuv420p"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", str(root / "video.mp4"), "-f", "null", "-"],
        capture_output=True,
        check=True,
    )
    return {
        "episode_uid": manifest["episode_uid"],
        "events": len(events),
        "frames": len(frames),
        "llm_calls": sum(e["type"] == "LLMCallEvent" for e in events),
        "image_refs": sum(len(e.get("image_refs", [])) for e in events),
        "portable": True,
        "decode_ok": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.bundle), indent=2))
