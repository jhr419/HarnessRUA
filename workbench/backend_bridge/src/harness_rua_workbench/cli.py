"""Portable replay/live entry point; external experiment directories stay read-only."""

import argparse
import os
from pathlib import Path

import uvicorn

from .server import create_app


def main():
    parser = argparse.ArgumentParser(
        description="HarnessRUA Workbench replay and live bridge"
    )
    parser.add_argument(
        "--runs-dir",
        action="append",
        type=Path,
        help="Read-only experiment directory; repeat to scan multiple roots",
    )
    parser.add_argument(
        "--enable-live-demo",
        "--live-demo",
        action="store_true",
        dest="enable_live_demo",
    )
    parser.add_argument(
        "--sample-dir",
        type=Path,
        default=Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "harness-rua-workbench/samples",
        help="Example library when no --runs-dir is supplied",
    )
    parser.add_argument("--harness-dir", type=Path)
    parser.add_argument("--harness-python", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--frontend-dist", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    runs_dirs = args.runs_dir
    from .harness_locator import locate

    if runs_dirs is None and not locate(
        args.harness_dir, args.harness_python, args.output_root
    ):
        from .demo_target import ensure_sample_replay_bundle

        ensure_sample_replay_bundle(args.sample_dir)
        runs_dirs = [args.sample_dir]
    uvicorn.run(
        create_app(
            runs_dirs,
            background_scan=runs_dirs != [args.sample_dir],
            harness_dir=args.harness_dir,
            harness_python=args.harness_python,
            output_root=args.output_root,
            local=args.host in ("localhost", "127.0.0.1", "::1"),
            enable_live_demo=args.enable_live_demo,
            frontend_dist=args.frontend_dist,
        ),
        host=args.host,
        port=args.port,
    )


if __name__ == "__main__":
    main()
