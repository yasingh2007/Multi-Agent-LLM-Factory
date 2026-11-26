from __future__ import annotations

from pathlib import Path


def load_dotenv_stdlib(path: Path) -> bool:
    """Load KEY=VALUE lines into os.environ. Returns True if file existed."""
    import os

    if not path.is_file():
        return False
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
    return True


def try_load_project_env(root: Path) -> None:
    dotenv = root / ".env"
    try:
        from dotenv import load_dotenv  # type: ignore

        if dotenv.is_file():
            load_dotenv(dotenv, override=False)
            return
    except ImportError:
        pass
    load_dotenv_stdlib(dotenv)