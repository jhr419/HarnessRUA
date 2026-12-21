#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root/harness"
libero_commit=8f1084e3132a39270c3a13ebe37270a43ece2a01
if [[ ! -d vendor/LIBERO/.git ]]; then
  mkdir -p vendor
  git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git vendor/LIBERO
  git -C vendor/LIBERO checkout "$libero_commit"
fi
if [[ "$(git -C vendor/LIBERO rev-parse HEAD)" != "$libero_commit" ]]; then
  echo "Expected LIBERO $libero_commit; existing checkout left unchanged." >&2
  exit 1
fi
if [[ "${1:-}" != --config-only ]]; then
uv venv --python 3.10 --allow-existing .venv-libero
uv pip install --python .venv-libero/bin/python -r requirements/libero-py310.txt -e '.[dev]'
uv pip install --python .venv-libero/bin/python --no-deps -e vendor/LIBERO
fi
.venv-libero/bin/python - <<'PY'
from pathlib import Path
import yaml
root = Path('vendor/LIBERO/libero/libero').resolve()
datasets = root.parent / 'datasets'
datasets.mkdir(exist_ok=True)
config = Path('.libero/config.yaml')
config.parent.mkdir(exist_ok=True)
config.write_text(yaml.safe_dump({
    'benchmark_root': str(root), 'bddl_files': str(root / 'bddl_files'),
    'init_states': str(root / 'init_files'), 'datasets': str(datasets), 'assets': str(root / 'assets'),
}))
print('Project-local LIBERO config created. No ~/.libero configuration was modified.')
PY
printf '%s\n' 'Ready: LIBERO_CONFIG_PATH=$PWD/.libero .venv-libero/bin/python ../scripts/verify_libero_env.py'
