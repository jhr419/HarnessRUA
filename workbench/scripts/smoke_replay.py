"""Read-only audit of real artifacts. Writes only an optional external JSON report."""

import argparse
import io
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend_bridge/src"))
from fastapi.testclient import TestClient
from harness_rua_workbench.episode_repo import EpisodeRepository
from harness_rua_workbench.server import create_app
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", action="append", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    roots = [root.resolve() for root in args.runs_dir]
    if args.report and any(
        args.report.resolve().is_relative_to(root) for root in roots
    ):
        parser.error("Report must be outside the input trees")

    def inventory():
        return {
            str(path): (path.stat().st_size, path.stat().st_mtime_ns)
            for root in roots
            for path in root.rglob("*")
            if path.is_file()
        }

    before = inventory()
    repo = EpisodeRepository(roots)
    items = repo.list_episodes()
    counts = Counter()
    missing = []
    failures = []
    with TestClient(create_app(repository=repo)) as client:
        for item in items:
            detail = repo.get_episode(item.episode_uid)
            counts[item.layout_kind] += 1
            frame_map = {frame.frame_index: frame for frame in detail.frames}
            counts["events"] += len(detail.events)
            counts["state_segments"] += len(detail.state_segments)
            for event in detail.events:
                if frame_map and event.video_frame_idx not in frame_map:
                    failures.append(
                        [item.episode_uid, event.event_index, "unknown_frame"]
                    )
                if event.type != "LLMCallEvent":
                    continue
                counts["llm_calls"] += 1
                refs = event.model_extra.get("image_refs", [])
                if len(refs) != len(event.resolved_image_urls):
                    missing.append(
                        {
                            "episode_uid": item.episode_uid,
                            "event_index": event.event_index,
                            "references": len(refs),
                            "resolved": len(event.resolved_image_urls),
                        }
                    )
                for url in event.resolved_image_urls:
                    response = client.get(url)
                    if response.status_code != 200:
                        failures.append(
                            [item.episode_uid, event.event_index, "image_http"]
                        )
                    try:
                        Image.open(io.BytesIO(response.content)).verify()
                    except (OSError, SyntaxError, ValueError):
                        failures.append([item.episode_uid, event.event_index, "invalid_image"])
                    counts["images"] += 1
            for segment in detail.state_segments:
                if segment.end_frame < segment.start_frame:
                    failures.append([item.episode_uid, "invalid_segment"])
            if detail.video_url:
                counts["videos"] += 1
                response = client.get(
                    detail.video_url, headers={"Range": "bytes=100-499"}
                )
                video = repo.location(item.episode_uid).video
                with video.open("rb") as stream:
                    stream.seek(100)
                    expected = stream.read(400)
                if expected and (
                    response.status_code != 206 or response.content != expected
                ):
                    failures.append([item.episode_uid, "video_range"])
    unchanged = before == inventory()
    report = {
        "episodes": len(items),
        "counts": dict(counts),
        "scan_errors": repo.scan_errors,
        "validation_failures": failures,
        "missing_source_images": missing,
        "input_unchanged": unchanged,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return int(bool(repo.scan_errors or failures or not unchanged or not items))


if __name__ == "__main__":
    raise SystemExit(main())
