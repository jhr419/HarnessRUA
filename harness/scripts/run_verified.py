"""Launch the CLI only from this checkout, optionally pinning a trusted preflight manifest."""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--expected-preflight", type=Path)
    args, flags = parser.parse_known_args()
    root = Path(__file__).resolve().parents[1] / "src" / "harness_rua"
    spec = importlib.util.find_spec("harness_rua")
    if not spec or not spec.origin or Path(spec.origin).resolve() != root / "__init__.py":
        raise SystemExit(
            f"Refusing unexpected import {getattr(spec, 'origin', None)}; expected {root}"
        )
    from harness_rua.runner.preflight import run_preflight

    report = run_preflight(root)
    if not report["ok"] or report["version"] != "0.6.1":
        raise SystemExit(f"Preflight failed: {report}")
    if args.expected_preflight:
        expected = json.loads(args.expected_preflight.read_text())
        if not expected["ok"] or any(report[k] != expected[k] for k in ("version", "file_hashes")):
            raise SystemExit("Unexpected package version or file hashes")
    os.environ["HARNESS_RUA_EXPECT_PACKAGE_ROOT"] = str(root)
    from harness_rua.cli import main as cli

    return cli(flags)


if __name__ == "__main__":
    sys.exit(main())
