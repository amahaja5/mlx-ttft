from __future__ import annotations

import sys

from run_server import main as run_server_main


def _compat_argv(argv: list[str]) -> list[str]:
    if any(arg == "--backend" or arg.startswith("--backend=") for arg in argv):
        return argv
    return ["--backend", "proxy", *argv]


def main() -> None:
    argv = sys.argv[1:]
    print(
        "Compatibility wrapper: delegating to `run_server.py --backend proxy`.",
        file=sys.stderr,
    )
    run_server_main(_compat_argv(argv))


if __name__ == "__main__":
    main()
