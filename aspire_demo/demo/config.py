"""Load the project's local .env as data; never execute it as a shell script."""

from pathlib import Path

from dotenv import load_dotenv

PROJECT_ENV = Path(__file__).resolve().parents[1] / ".env"


def load_local_env(path=None):
    # An exported environment variable takes precedence. Preserve literal $ in keys.
    return load_dotenv(
        dotenv_path=PROJECT_ENV if path is None else path,
        override=False,
        interpolate=False,
        encoding="utf-8",
    )
