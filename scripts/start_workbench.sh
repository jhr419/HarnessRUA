#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
core="$root/harness"
external="${HARNESS_RUA_HARNESS_DIR:-${RUA_HARNESS_DIR:-}}"
for arg in "$@"; do
    case "$arg" in
        --harness-dir*|--harness-python*|--help) external=1 ;;
    esac
done
if [[ -z "$external" && ! -x "$core/.venv-libero/bin/python" && ! -x "$core/.venv/bin/python" ]]; then
    if command -v uv >/dev/null 2>&1; then
        uv venv --python 3.12 "$core/.venv"
        uv pip install --python "$core/.venv/bin/python" "$core"
    else
        python3 -m venv "$core/.venv"
        "$core/.venv/bin/python" -m pip install "$core"
    fi
fi
exec "$root/workbench/scripts/start.sh" "$@"
