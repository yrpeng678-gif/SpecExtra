"""Portable local configuration for SpecExtra (no credentials in source)."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
_ENV_FILE = PROJECT_ROOT / ".env"
if _ENV_FILE.is_file():
    from dotenv import load_dotenv
    load_dotenv(_ENV_FILE, override=False)


def project_path(name: str, default: str = "") -> str:
    """Read a path from the environment; resolve relative paths from this project."""
    value = os.getenv(name, default).strip()
    if not value:
        return ""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return str(path.resolve())
