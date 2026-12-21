#!/usr/bin/env python3
"""Run only when datasets and compatible LIBERO/robosuite installations exist."""

import argparse
import importlib.util
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="outputs/libero_sanity")
    parser.add_argument("--num-gpus", type=int, default=None)
    parser.add_argument("--benchmark", default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--episode-idx", type=int, default=0)
    args = parser.parse_args(argv)
    missing = [name for name in ("libero", "robosuite") if importlib.util.find_spec(name) is None]
    if missing:
        print("LIBERO sanity check NOT RUN; missing: " + ", ".join(missing))
        print("Install LIBERO from https://github.com/Lifelong-Robot-Learning/LIBERO")
        print("Use the robosuite version pinned by that checkout; install its requirements,")
        print(
            "run `pip install -e /path/to/LIBERO`, and download/configure the BDDL/init datasets."
        )
        print("See README.md for instructions. Core MuJoCo tests do not require LIBERO.")
        return 0
    import cv2
    import numpy as np
    from harness_rua.adapters.libero_adapter import LiberoEnvAdapter
    from harness_rua.core.types import Pose3D
    from PIL import Image

    adapter = LiberoEnvAdapter(
        benchmark_name=args.benchmark,
        task_id=args.task_id,
        episode_idx=args.episode_idx,
        num_gpus=args.num_gpus,
    )
    summary = {
        "benchmark": args.benchmark,
        "task_id": args.task_id,
        "episode_idx": args.episode_idx,
        "cameras": {},
    }
    try:
        frames = adapter.reset(seed=0)
        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        for cid, frame in frames.items():
            Image.fromarray(frame.rgb).save(output / f"{cid}_rgb.png")
            np.save(output / f"{cid}_depth_m.npy", frame.depth_m)
            valid = np.isfinite(frame.depth_m) & (frame.depth_m > 0)
            scale = np.zeros_like(frame.depth_m, dtype=np.uint8)
            if valid.any():
                lo, hi = np.percentile(frame.depth_m[valid], [1, 99])
                scale[valid] = np.clip(
                    (frame.depth_m[valid] - lo) / max(hi - lo, 1e-6) * 255, 0, 255
                )
            colored = cv2.applyColorMap(scale, cv2.COLORMAP_TURBO)
            cv2.imwrite(str(output / f"{cid}_depth.png"), colored)
            summary["cameras"][cid] = {
                "K": frame.K.tolist(),
                "cam_to_world": frame.cam_to_world.tolist(),
                "valid_depth_fraction": float(valid.mean()),
                "depth_range_m": [
                    float(frame.depth_m[valid].min()),
                    float(frame.depth_m[valid].max()),
                ]
                if valid.any()
                else [],
            }
            print(f"{cid}\nK=\n{frame.K}\ncam_to_world=\n{frame.cam_to_world}")
        current = adapter.get_arm_state().tcp_pose_world
        target = Pose3D(
            xyz=(current.xyz[0], current.xyz[1], current.xyz[2] + 0.05),
            quat_xyzw=current.quat_xyzw,
            frame_id=current.frame_id,
        )
        result = adapter.follow_waypoints("arm_0", [target])
        error = np.linalg.norm(np.array(adapter.get_arm_state().tcp_pose_world.xyz) - target.xyz)
        assert result.success and error < 0.008, (result, error)
        summary.update(
            instruction=adapter.instruction,
            move_error_m=float(error),
            move_status=result.status.value,
            passed=True,
        )
        print(f"OSC_POSE +5 cm move passed, position error={error:.6f} m")
    finally:
        adapter.close()
    summary["environment_closed"] = True
    (output / "sanity.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("LIBERO sanity check passed and environment closed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
