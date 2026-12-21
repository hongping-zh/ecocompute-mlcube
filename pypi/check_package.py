#!/usr/bin/env python3
"""Pre-build checks for the PyPI package in pypi/ (no build, no network).

  1. the bundle under pypi/src/ecocompute/_bundle/ is byte-identical
     (LF-normalised) to its repo sources, with no stray files;
  2. pyproject.toml agrees with the package: name, console script, Python
     floor, no runtime dependencies, version == ecocompute.__version__ ==
     CITATION.cff, package-data covers every bundled file;
  3. the CLI works from the source tree via `python -m ecocompute`
     (version, help, demo, validate exit codes, doctor, usage errors);
  4. docs name the same distribution as pyproject.toml (badge, pipx command)
     and tools/demo.py's docstring does not call jsonschema a hard dependency.

CI runs this before building pypi/; locally: `python pypi/check_package.py`.
Python 3.10 needs `pip install tomli` (3.11+ has tomllib).
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import subprocess
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError:
        tomllib = None

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SRC = HERE / "src"
PKG_DIR = SRC / "ecocompute"
BUNDLE = PKG_DIR / "_bundle"

sys.path.insert(0, str(HERE))
import sync_bundle  # noqa: E402

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    line = f"  [{'PASS' if ok else 'FAIL'}] {name}"
    if detail and not ok:
        line += f" - {detail}"
    print(line)
    if not ok:
        failures.append(name)


def _lf(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n")


def _rel(path: Path) -> str:
    return path.relative_to(REPO).as_posix()


def _package_version() -> str:
    text = (PKG_DIR / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'__version__ = "([^"]+)"', text)
    return m.group(1) if m else ""


def check_bundle() -> None:
    pairs = sync_bundle.pairs()
    bad = []
    for src, dst in pairs:
        if not dst.is_file():
            bad.append(f"missing {_rel(dst)}")
        elif _lf(dst.read_bytes()) != _lf(src.read_bytes()):
            bad.append(f"drift {_rel(dst)} != {_rel(src)}")
    shipped = {p for p in BUNDLE.rglob("*") if p.is_file()
               and "__pycache__" not in p.parts and p.suffix != ".pyc"}
    expected = {dst for _, dst in pairs}
    for extra in sorted(shipped - expected):
        bad.append(f"unexpected {_rel(extra)}")
    check(f"bundle in sync with repo sources ({len(pairs)} files)", not bad,
          "; ".join(bad) + " -> run: python pypi/sync_bundle.py")


def check_metadata() -> None:
    if tomllib is None:
        check("pyproject.toml parses", False,
              "tomllib missing (Python 3.10: pip install tomli)")
        return
    meta = tomllib.loads((HERE / "pyproject.toml").read_text(encoding="utf-8"))
    project = meta["project"]
    tool = meta["tool"]["setuptools"]
    version = _package_version()
    cff = (REPO / "CITATION.cff").read_text(encoding="utf-8")

    check("project name is ecocompute-mlcube",
          project.get("name") == "ecocompute-mlcube")
    check("version is read from ecocompute.__version__",
          tool.get("dynamic", {}).get("version", {}).get("attr")
          == "ecocompute.__version__")
    check(f"package version {version!r} matches CITATION.cff",
          bool(version) and f'version: "{version}"' in cff)
    scripts = project.get("scripts") or {}
    check("console scripts ecocompute + ecocompute-mlcube = ecocompute.cli:main",
          scripts.get("ecocompute") == "ecocompute.cli:main"
          and scripts.get("ecocompute-mlcube") == "ecocompute.cli:main")
    check("requires-python >= 3.10",
          project.get("requires-python") == ">=3.10")
    check("no runtime dependencies (pipx run is a one-package install)",
          project.get("dependencies") == [])

    patterns = tool.get("package-data", {}).get("ecocompute", [])
    missing = []
    for _, dst in sync_bundle.pairs():
        if not dst.is_relative_to(PKG_DIR):
            continue
        rel = dst.relative_to(PKG_DIR).as_posix()
        if not any(fnmatch.fnmatch(rel, pat) for pat in patterns):
            missing.append(rel)
    check("package-data covers every bundled file", not missing,
          ", ".join(missing))


def _run(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(SRC), PYTHONIOENCODING="utf-8",
               PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-m", "ecocompute", *args],
                          capture_output=True, text=True, encoding="utf-8",
                          env=env, timeout=120)


def check_cli() -> None:
    version = _package_version()
    p = _run("--version")
    check("--version prints the package version",
          p.returncode == 0 and p.stdout.strip() == f"ecocompute {version}",
          (p.stdout + p.stderr).strip())
    p = _run("--help")
    check("--help lists demo / validate / doctor",
          p.returncode == 0
          and all(c in p.stdout for c in ("demo", "validate", "doctor")),
          p.stderr.strip())
    p = _run("validate", "--help")
    check("validate --help shows the validator options",
          p.returncode == 0 and "--profile" in p.stdout
          and "--json" in p.stdout, p.stderr.strip())
    p = _run("demo")
    check("demo: both shipped cases behave as documented",
          p.returncode == 0 and p.stdout.count("-> PASS") == 2
          and "demo result: both cases behaved as documented" in p.stdout,
          (p.stdout + p.stderr)[-300:])

    example = BUNDLE / "examples" / "accepted-trace" / "energy.json"
    p = _run("validate", str(example), "--json")
    try:
        out = json.loads(p.stdout)
    except json.JSONDecodeError:
        out = {}
    check("validate: schema-valid example exits 1 with a JSON verdict",
          p.returncode == 1 and out.get("verdict") == "schema-valid"
          and out.get("profile") == "v1.1-core",
          (p.stdout + p.stderr)[-300:])
    p = _run("validate", str(BUNDLE / "examples" / "does-not-exist.json"))
    check("validate: unreadable input exits 3", p.returncode == 3,
          p.stderr.strip())

    p = _run("doctor")
    check("doctor runs to a summary without a traceback",
          p.returncode in (0, 1) and "doctor summary" in p.stdout
          and "Traceback" not in (p.stdout + p.stderr),
          (p.stdout + p.stderr)[-300:])

    codes = [_run().returncode, _run("frobnicate").returncode,
             _run("demo", "extra").returncode, _run("doctor", "--nope").returncode,
             _run("validate").returncode]
    check("usage errors exit 64 (never 2, which means schema-invalid)",
          codes == [64] * 5, str(codes))


def check_docs() -> None:
    name = ""
    if tomllib is not None:
        meta = tomllib.loads((HERE / "pyproject.toml").read_text(encoding="utf-8"))
        name = meta.get("project", {}).get("name", "")
    pipx_cmd = f"pipx run {name} demo"
    repo_readme = (REPO / "README.md").read_text(encoding="utf-8")
    pkg_readme = (HERE / "README.md").read_text(encoding="utf-8")
    check(f"README + pypi/README name the PyPI command ({pipx_cmd})",
          bool(name) and pipx_cmd in repo_readme and pipx_cmd in pkg_readme)
    check(f"README badge links pypi.org/project/{name}/",
          bool(name) and f"pypi.org/project/{name}/" in repo_readme
          and f"img.shields.io/pypi/v/{name}.svg" in repo_readme)
    demo_head = (REPO / "tools" / "demo.py").read_text(encoding="utf-8")[:2000]
    flat = " ".join(demo_head.split())
    check("tools/demo.py docstring: jsonschema is optional, not a hard dependency",
          "only dependency is jsonschema" not in flat
          and "jsonschema is optional" in flat)


def main() -> int:
    print("== pypi package checks (source tree, no build) ==")
    check_bundle()
    check_metadata()
    check_cli()
    check_docs()
    if failures:
        print(f"\n{len(failures)} check(s) failed")
        for name in failures:
            print(f"  - {name}")
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
