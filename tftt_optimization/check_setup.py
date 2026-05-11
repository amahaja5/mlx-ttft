from __future__ import annotations

import argparse
import importlib.metadata as metadata
from pathlib import Path

from common import parse_dotenv, port_open, print_table, sanitize_env


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the agentsim/MLX TTFT setup")
    parser.add_argument(
        "--agentsim-root",
        type=Path,
        default=(Path(__file__).resolve().parent.parent / "agentsim"),
    )
    args = parser.parse_args()
    root = args.agentsim_root.resolve()

    env_path = root / ".env"
    env_values = sanitize_env(parse_dotenv(env_path))

    packages = {}
    for package_name in ("mlx", "mlx-lm", "openai", "fastapi", "httpx", "streamlit"):
        try:
            packages[package_name] = metadata.version(package_name)
        except metadata.PackageNotFoundError:
            packages[package_name] = "missing"

    env_rows = [
        ("agentsim_root", root),
        ("env_present", env_path.exists()),
        ("mlx_server_8080_up", port_open("127.0.0.1", 8080)),
        ("agentsim_api_8001_up", port_open("127.0.0.1", 8001)),
    ]
    print("Environment")
    print_table(env_rows)
    print()

    print("Key .env values")
    print_table([(key, value) for key, value in env_values.items() if key in {
        "OPENAI_BASE_URL",
        "MODEL_NAME",
        "TEMPLATES_DIR",
        "SYSTEM_PROMPT_TEMPLATE",
        "TTS_ENGINE",
        "TTS_ENABLED",
        "LOG_LEVEL",
        "ENABLE_DETAILED_LOGGING",
    }])
    print()

    print("Package versions")
    print_table(packages.items())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
