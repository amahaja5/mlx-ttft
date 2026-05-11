"""Shared filesystem paths for the agentsim application."""

from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PACKAGE_ROOT.parent
AGENTSIM_ROOT = SRC_ROOT.parent
REPO_ROOT = AGENTSIM_ROOT.parent

ENV_PATH = AGENTSIM_ROOT / ".env"
TEMPLATES_DIR_DEFAULT = AGENTSIM_ROOT / "templates"
MODELS_DIR = AGENTSIM_ROOT / "models"
