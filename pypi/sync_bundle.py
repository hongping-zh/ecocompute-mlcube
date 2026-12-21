#!/usr/bin/env python3
"""Sync the PyPI bundle under pypi/src/ecocompute/_bundle/ with repo sources.

The wheel must be self-contained, so the files below are copied verbatim
(LF line endings) into the package; the repo copies stay canonical:

  tools/demo.py, tools/doctor.py, tools/validate.py -> _bundle/tools/
  schema/energy.schema.json                         -> _bundle/schema/
  examples/accepted-trace/                          -> _bundle/examples/
  examples/rejected-tampered-trace/                 -> _bundle/examples/
  LICENSE, NOTICE                                   -> pypi/

tools/validate.py and schema/energy.schema.json are hash-pinned in
TECHNICAL.md, so the copies are exact: the validator hash a reviewer computes
on the repo file also matches the file inside the wheel.

Usage:
  python pypi/sync_bundle.py            # rewrite the copies from the repo
  python pypi/sync_bundle.py --check    # report drift, exit 1 if any (no writes)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent

# (source relative to REPO, destination relative to PKG)
FILES = (
    ("tools/demo.py", "src/ecocompute/_bundle/tools/demo.py"),
    ("tools/doctor.py", "src/ecocompute/_bundle/tools/doctor.py"),
    ("tools/validate.py", "src/ecocompute/_bundle/tools/validate.py"),
    ("schema/energy.schema.json",
     "src/ecocompute/_bundle/schema/energy.schema.json"),
    ("LICENSE", "LICENSE"),
    ("NOTICE", "NOTICE"),
)
DIRS = (
    ("examples/accepted-trace",
     "src/ecocompute/_bundle/examples/accepted-trace"),
    ("examples/rejected-tampered-trace",
     "src/ecocompute/_bundle/examples/rejected-tampered-trace"),
)


def _lf(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n")


def pairs() -> list[tuple[Path, Path]]:
    """Every (repo source, package copy) pair the bundle consists of."""
    out: list[tuple[Path, Path]] = []
    for src, dst in FILES:
        out.append((REPO / src, PKG / dst))
    for src_dir, dst_dir in DIRS:
        for src in sorted((REPO / src_dir).iterdir()):
            if src.is_file():
                out.append((src, PKG / dst_dir / src.name))
    return out


def _rel(path: Path) -> str:
    return path.relative_to(REPO).as_posix()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true",
                    help="report drift without writing")
    args = ap.parse_args(argv)

    changed = []
    for src, dst in pairs():
        want = _lf(src.read_bytes())
        have = _lf(dst.read_bytes()) if dst.is_file() else None
        if have == want:
            continue
        changed.append((src, dst))
        if not args.check:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(want)

    if args.check:
        for src, dst in changed:
            print(f"drift: {_rel(src)} -> {_rel(dst)}")
        if changed:
            print("bundle out of sync; run: python pypi/sync_bundle.py")
            return 1
        print(f"bundle in sync ({len(pairs())} files)")
        return 0

    for src, dst in changed:
        print(f"synced: {_rel(src)} -> {_rel(dst)}")
    print(f"{len(changed)} file(s) updated, {len(pairs())} checked")
    return 0


if __name__ == "__main__":
    sys.exit(main())
