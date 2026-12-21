import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("with_uv", [True, False])
def test_bootstrap_and_quoted_forwarding(tmp_path, with_uv):
    root = tmp_path / "project with spaces"
    (root / "scripts").mkdir(parents=True)
    (root / "backend_bridge/src").mkdir(parents=True)
    (root / "frontend").mkdir()
    (root / "backend_bridge/pyproject.toml").write_text("")
    source = Path(__file__).resolve().parents[2] / "scripts/start.sh"
    shutil.copy2(source, root / "scripts/start.sh")
    binaries = tmp_path / "bin"
    binaries.mkdir()

    def executable(name, body):
        path = binaries / name
        path.write_text("#!/bin/bash\nset -e\n" + body)
        path.chmod(0o755)

    executable(
        "make-env",
        """mkdir -p "$1/bin"
cat > "$1/bin/python" <<'PYTHON'
#!/bin/bash
printf '%s\\n' "$@" > "$CAPTURE"
PYTHON
chmod +x "$1/bin/python"
""",
    )
    executable("python3", 'test "$1" = -m; test "$2" = venv; make-env "$3"\n')
    if with_uv:
        executable(
            "uv",
            'if [ "$1" = venv ]; then make-env "$2"; fi\nprintf "%s\\n" "$*" >> "$UV_LOG"\n',
        )
    executable(
        "npm",
        """printf '%s\\n' "$*" >> "$NPM_LOG"
mkdir -p "$2/node_modules" "$2/dist"
if [ "$3" = run ]; then touch "$2/dist/index.html"; fi
""",
    )
    env = {
        **os.environ,
        "PATH": f"{binaries}:/usr/bin:/bin",
        "CAPTURE": str(tmp_path / "args"),
        "UV_LOG": str(tmp_path / "uv"),
        "NPM_LOG": str(tmp_path / "npm"),
    }
    subprocess.run(
        [
            "/bin/bash",
            str(root / "scripts/start.sh"),
            *(["--rebuild"] if with_uv else []),
            "--runs-dir",
            "relative outputs/with spaces",
            "--port=8899",
        ],
        env=env,
        cwd=tmp_path,
        check=True,
    )
    args = (tmp_path / "args").read_text().splitlines()
    assert "--rebuild" not in args
    assert args[-3:] == ["--runs-dir", "relative outputs/with spaces", "--port=8899"]
    assert (root / "backend_bridge/.venv/.workbench-installed").exists()
    assert "run build" in (tmp_path / "npm").read_text()
    assert (tmp_path / "uv").exists() == with_uv

    old_log = (tmp_path / "npm").read_text()
    subprocess.run(
        ["/bin/bash", str(root / "scripts/start.sh")], env=env, cwd=tmp_path, check=True
    )
    assert "--runs-dir" not in (tmp_path / "args").read_text()
    # A valid existing dist needs neither npm nor a rebuild.
    assert old_log == (tmp_path / "npm").read_text()
