#!/usr/bin/env python3
"""Every "current release" pointer must name the same tag.

The repo has no single version constant: quickstart.sh, run.sh and the docs
each spell the tag out, and they had drifted to r4/r5/r6/r7 at once (an
external review, 2026-12-12). Release assets are tag-pinned and have been
re-uploaded before, so a stale pointer sends users to an older asset without
any error — exactly how the site's one-liner ended up executing the r4
quickstart.

This check is deliberately an equality check, not a "latest tag" check: the
tag a release PR prepares does not exist yet, and the point is that every
pointer moves together. CHANGELOG.md is excluded because it records history.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = [
    "quickstart.sh",
    "run.sh",
    "README.md",
    "QUICKSTART.md",
    "SECURITY.md",
    ".zenodo.json",
    "TECHNICAL.md",
]
PATTERN = re.compile(r"schema-1\.4-r(\d+)")


def main():
    found = {}
    for name in FILES:
        text = (ROOT / name).read_text(encoding="utf-8")
        matches = PATTERN.findall(text)
        if matches:
            found[name] = matches

    if not found:
        print("FAIL: no schema-1.4-rN pins found in %s" % ", ".join(FILES),
              file=sys.stderr)
        return 1

    versions = sorted({version for matches in found.values() for version in matches},
                      key=int)
    if len(versions) > 1:
        print("FAIL: release pins disagree: %s"
              % ", ".join("r" + v for v in versions), file=sys.stderr)
        for name, matches in found.items():
            print("  %-16s %s" % (name, ", ".join("r" + m for m in matches)),
                  file=sys.stderr)
        return 1

    print("release pins agree on schema-1.4-r%s: %d reference(s) across %d file(s)"
          % (versions[0], sum(len(m) for m in found.values()), len(found)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
