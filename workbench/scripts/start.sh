#!/usr/bin/env bash
set -eo pipefail
WORKBENCH_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
WORKBENCH_ENV="$WORKBENCH_ROOT/backend_bridge/.venv"
# Forward --harness-dir, --harness-python and --output-root unchanged.
export HARNESS_RUA_HARNESS_DIR="${HARNESS_RUA_HARNESS_DIR:-${RUA_HARNESS_DIR:-$WORKBENCH_ROOT/../harness}}"
rebuild=0
dev=0
port=8765
args=()
while (($#)); do
    case "$1" in
        --rebuild) rebuild=1; shift ;;
        --dev) dev=1; shift ;;
        --port) [[ $# -ge 2 ]] || { echo '--port requires a value' >&2; exit 2; }; port="$2"; args+=("$1" "$2"); shift 2 ;;
        --port=*) port="${1#*=}"; args+=("$1"); shift ;;
        *) args+=("$1"); shift ;;
    esac
done
if [[ ! -x "$WORKBENCH_ENV/bin/python" ]]; then
    if command -v uv >/dev/null 2>&1; then
        uv venv "$WORKBENCH_ENV" --python '>=3.10'
    else
        python3 -m venv "$WORKBENCH_ENV"
    fi
fi
stamp="$WORKBENCH_ENV/.workbench-installed"
if [[ ! -f "$stamp" ]] || [[ "$WORKBENCH_ROOT/backend_bridge/pyproject.toml" -nt "$stamp" ]] || [[ -n "$(find "$WORKBENCH_ROOT/backend_bridge/src" -type f -name '*.py' -newer "$stamp" -print -quit 2>/dev/null || true)" ]]; then
    if command -v uv >/dev/null 2>&1; then
        uv pip install --reinstall-package harness-rua-workbench --python "$WORKBENCH_ENV/bin/python" "$WORKBENCH_ROOT/backend_bridge"
    else
        "$WORKBENCH_ENV/bin/python" -m pip install "$WORKBENCH_ROOT/backend_bridge"
    fi
    touch "$stamp"
fi
if [[ "$rebuild" == 1 || ! -f "$WORKBENCH_ROOT/frontend/dist/index.html" || "$dev" == 1 ]]; then
    command -v npm >/dev/null 2>&1 || { echo 'Node.js/npm is required to build or develop the frontend.' >&2; exit 1; }
    if [[ ! -d "$WORKBENCH_ROOT/frontend/node_modules" || "$WORKBENCH_ROOT/frontend/package-lock.json" -nt "$WORKBENCH_ROOT/frontend/node_modules/.package-lock.json" ]]; then
        npm --prefix "$WORKBENCH_ROOT/frontend" ci
    fi
    if [[ "$rebuild" == 1 || ! -f "$WORKBENCH_ROOT/frontend/dist/index.html" ]]; then
        npm --prefix "$WORKBENCH_ROOT/frontend" run build
    fi
fi
if [[ "$dev" == 1 ]]; then
    exec "$WORKBENCH_ENV/bin/python" "$WORKBENCH_ROOT/scripts/dev.py" "$port" --frontend-dist "$WORKBENCH_ROOT/frontend/dist" "${args[@]}"
fi
exec "$WORKBENCH_ENV/bin/python" -m harness_rua_workbench.cli --frontend-dist "$WORKBENCH_ROOT/frontend/dist" "${args[@]}"
