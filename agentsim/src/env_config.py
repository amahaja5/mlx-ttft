"""Environment configuration for the application.

This module loads environment variables and provides configuration settings.

Environment Loading Priority:
1. First: Load from .env file (if exists at project root)
2. Fallback: Use OS environment variables
3. Default: Use hardcoded defaults if neither exists

NOTE: This module MUST NOT use logging during import to avoid circular dependencies.
      Logging will be configured based on LOG_LEVEL from this module.
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from scenario_agent.paths import AGENTSIM_ROOT, SRC_ROOT

# Backward-compatible aliases used elsewhere in the app.
SRC_DIR = SRC_ROOT
PROJECT_ROOT = AGENTSIM_ROOT

# Load .env file from project root if it exists, otherwise use OS environment variables
env_path = PROJECT_ROOT / ".env"
if env_path.exists():
    load_dotenv(dotenv_path=env_path, override=False)

else:
    pass

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================
# Logging level
# Source: .env file or OS env var "LOG_LEVEL"
# Options: DEBUG, INFO, WARNING, ERROR, CRITICAL
# Default: INFO
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# Enable detailed logging
# Source: .env file or OS env var "ENABLE_DETAILED_LOGGING"
# Options: true, false
# Default: false
ENABLE_DETAILED_LOGGING = os.getenv("ENABLE_DETAILED_LOGGING", "false").lower() == "true"

# ============================================================================
# TEMPLATES CONFIGURATION
# ============================================================================
# Templates directory configuration
# Source: .env file or OS env var "TEMPLATES_DIR"
# Can be relative to project root or an absolute path
# Default: "templates" (resolves to project-root/templates/)
TEMPLATES_DIR_ENV = os.getenv("TEMPLATES_DIR", "templates")

# Resolve the templates directory path
if Path(TEMPLATES_DIR_ENV).is_absolute():
    TEMPLATES_DIR = Path(TEMPLATES_DIR_ENV)
else:
    # Relative to the agentsim project root.
    TEMPLATES_DIR = PROJECT_ROOT / TEMPLATES_DIR_ENV

# Don't log here - would cause circular dependency
# Instead, logger.py will log this after initialization
