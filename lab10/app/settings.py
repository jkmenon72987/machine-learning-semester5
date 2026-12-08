"""Lab 10 configuration and paths (everything relative to the lab10/ folder)."""

import os
from pathlib import Path

import yaml

LAB_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = LAB_DIR / "configs" / "config.yaml"

with open(CONFIG_PATH, "r", encoding="utf-8") as _file:
    CONFIG = yaml.safe_load(_file)


def lab_path(relative):
    """Resolve a config path relative to lab10/."""
    return LAB_DIR / relative


# Environment overrides (used by tests and the load-test runner).
MODEL_PATH = Path(os.environ.get("LAB10_MODEL_PATH", lab_path(CONFIG["model"]["artifact"])))
MODEL_CARD_PATH = lab_path(CONFIG["model"]["card"])
REQUEST_LOG_PATH = Path(os.environ.get("LAB10_REQUEST_LOG", lab_path(CONFIG["logging"]["requests_file"])))
