"""Console entry point for the ``ecocompute-mlcube`` PyPI distribution.

The three subcommands wrap the repository scripts shipped unmodified under
``_bundle/tools/``: ``demo``, ``validate`` and ``doctor``. Each keeps its own
exit-code contract (see tools/demo.py, tools/validate.py, tools/doctor.py);
this module only dispatches, and reports usage errors as exit code 64
(EX_USAGE) - the code the validator itself uses - so a typo can never be
confused with a schema-invalid report (2).
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

from . import __version__

EXIT_USAGE = 64

_BUNDLE = Path(__file__).resolve().parent / "_bundle"
_TOOLS = _BUNDLE / "tools"

HELP = """\
usage: ecocompute [-h] [--version] <command> [options]

EcoCompute on CPU: verify a shipped energy report, validate your own, or
check whether this machine can run a real measurement.

commands:
  demo      the 30-second CPU demo - the validator over two shipped example
            reports, one intact and one tampered (exit 0 both behaved)
  validate  validate an energy.json report: schema-valid is not
            protocol-conformant; `ecocompute validate --help` lists options
  doctor    plain-language check of the prerequisites for a real GPU
            measurement (NVML, GPU, VRAM, MIG, Docker, model cache)

options:
  -h, --help  show this help and exit
  --version   show the package version and exit

Package: ecocompute {version} - https://github.com/hongping-zh/ecocompute-mlcube
The wheel ships the CPU tools (demo, validate, doctor), the JSON schema and
the two example reports; the measurement container and quickstart stay in the
repository.
"""


def _load_tool(name: str):
    """Import a bundled tools/ script (demo, validate, doctor).

    The scripts resolve their repo-relative paths (schema/, examples/) from
    their own __file__, so under _bundle/ the repository layout holds and
    they run unmodified.
    """
    tools = str(_TOOLS)
    if tools not in sys.path:
        sys.path.insert(0, tools)
    return importlib.import_module(name)


def _usage_error(message: str) -> int:
    sys.stderr.write("usage: ecocompute [-h] [--version] <command> [options]\n")
    sys.stderr.write(f"error: {message}\n")
    sys.stderr.write("commands: demo, validate, doctor (see `ecocompute --help`)\n")
    return EXIT_USAGE


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        return _usage_error("a command is required")
    cmd, rest = args[0], args[1:]

    if cmd in ("-h", "--help"):
        print(HELP.format(version=__version__))
        return 0
    if cmd == "--version":
        print(f"ecocompute {__version__}")
        return 0
    if cmd == "demo":
        if rest:
            return _usage_error(f"unrecognized arguments: {' '.join(rest)}")
        return _load_tool("demo").main()
    if cmd == "doctor":
        if rest:
            return _usage_error(f"unrecognized arguments: {' '.join(rest)}")
        try:
            return _load_tool("doctor").main()
        except SystemExit:
            raise
        except Exception as e:  # same last resort as tools/doctor.py __main__
            print(f"doctor itself failed unexpectedly: {e}", file=sys.stderr)
            return 2
    if cmd == "validate":
        return _load_tool("validate").main(rest)
    return _usage_error(
        f"unknown command {cmd!r} (choose from demo, validate, doctor)")
