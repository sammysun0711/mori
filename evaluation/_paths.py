"""Paths shared by the evaluation runners, independent of checkout location."""
import os
from pathlib import Path

EVALUATION_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVALUATION_DIR.parent


def resolve_build_dir(value=None):
    path = Path(value or os.environ.get("MORI_EVAL_BUILD_DIR", "build-evaluation")).expanduser()
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()


def runtime_environment(build_dir):
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(filter(None, [
        str(build_dir / "src/io"), str(build_dir / "src/application"),
        env.get("LD_LIBRARY_PATH", ""),
    ]))
    return env


def require_binary(path):
    if not path.is_file() or not os.access(path, os.X_OK):
        raise RuntimeError(f"Missing executable: {path}. Run bash {EVALUATION_DIR / 'build.sh'} first.")
    return path
