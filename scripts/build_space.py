"""Refresh the small SDK subset bundled with the Hugging Face Space."""

from pathlib import Path
from shutil import copy2

ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    "__init__.py",
    "engine.py",
    "models.py",
    "tokenization.py",
    "schemas.py",
    "scoring.py",
    "settings.py",
)


def main() -> None:
    destination = ROOT / "space" / "fable"
    destination.mkdir(parents=True, exist_ok=True)
    for name in MODULES:
        copy2(ROOT / "src" / "fable" / name, destination / name)
    config = ROOT / "space" / "config"
    config.mkdir(parents=True, exist_ok=True)
    copy2(ROOT / "config" / "fact_scoring.json", config / "fact_scoring.json")
    copy2(ROOT / "LICENSE", ROOT / "space" / "LICENSE")


if __name__ == "__main__":
    main()
