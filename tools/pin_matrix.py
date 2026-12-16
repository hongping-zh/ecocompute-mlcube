#!/usr/bin/env python3
"""Supported pinned stacks (pin_matrix.json) and host-tier selection.

The published image stack is the reference tier (requirements.txt /
requirements.lock.txt). Native hosts whose torch/CUDA build cannot load the
reference bitsandbytes get a documented tier instead of an arbitrary newest
release: torch 2.7.x + CUDA 12.6 -> bitsandbytes 0.46.0 (issue #52).

Stdlib only so autodl/00_setup.sh can call it before installing anything.

Usage:
    python tools/pin_matrix.py select --torch-version 2.7.1+cu126 --torch-cuda 12.6
    python tools/pin_matrix.py pins --tier torch2.7-cu126 --without-torch
    python tools/pin_matrix.py list
"""
import argparse
import json
import sys
from pathlib import Path

MATRIX_PATH = Path(__file__).resolve().parent.parent / "pin_matrix.json"


def load_matrix(path=None):
    with open(path or MATRIX_PATH, encoding="utf-8") as fh:
        data = json.load(fh)
    tiers = data.get("tiers")
    if not isinstance(tiers, list) or not tiers:
        raise ValueError("pin matrix has no tiers")
    return data


def tier_by_id(tier_id, matrix=None):
    for tier in (matrix or load_matrix())["tiers"]:
        if tier["id"] == tier_id:
            return tier
    return None


def _normalize_version(value):
    return str(value or "").strip().split("+", 1)[0]


def select_tier(torch_version, torch_cuda, packages=None, matrix=None):
    """Return the matching tier, or None when the host/report is not listed.

    Host selection matches torch's major.minor prefix and exact
    ``torch.version.cuda``. When ``packages`` is given (a report's
    ``software.packages``), every non-torch pin of the tier must match too.
    """
    version = _normalize_version(torch_version)
    cuda = str(torch_cuda or "").strip()
    candidates = [
        tier for tier in (matrix or load_matrix())["tiers"]
        if version.startswith(tier["torch_prefix"])
        and cuda == tier["torch_cuda"]
    ]
    if not packages:
        return candidates[0] if candidates else None
    normalized = {
        str(name).lower(): _normalize_version(ver)
        for name, ver in packages.items() if ver is not None
    }
    for tier in candidates:
        pins = {name.lower(): ver for name, ver in tier["pins"].items()}
        if all(normalized.get(name) == ver
               for name, ver in pins.items() if name != "torch"):
            return tier
    return None


def requirement_lines(tier, include_torch=True):
    """Exact-pin requirement lines for a tier, in matrix order."""
    return [
        "%s==%s" % (name, version)
        for name, version in tier["pins"].items()
        if include_torch or name.lower() != "torch"
    ]


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    sel = sub.add_parser("select", help="print the tier id for host torch/CUDA")
    sel.add_argument("--torch-version", required=True)
    sel.add_argument("--torch-cuda", required=True)

    pins = sub.add_parser("pins", help="print requirements-format lines for a tier")
    pins.add_argument("--tier", required=True)
    pins.add_argument("--without-torch", action="store_true",
                      help="omit torch (native setup reuses the host build)")

    sub.add_parser("list", help="list matrix tiers")

    args = ap.parse_args(argv)
    matrix = load_matrix()

    if args.command == "select":
        tier = select_tier(args.torch_version, args.torch_cuda, matrix=matrix)
        if tier is None:
            return 1
        print(tier["id"])
        return 0

    if args.command == "pins":
        tier = tier_by_id(args.tier, matrix=matrix)
        if tier is None:
            print("unknown pin-matrix tier: %s" % args.tier, file=sys.stderr)
            return 2
        for line in requirement_lines(tier, include_torch=not args.without_torch):
            print(line)
        return 0

    for tier in matrix["tiers"]:
        print("%-16s torch %-7s CUDA %-4s bitsandbytes %-6s%s" % (
            tier["id"], tier["torch_prefix"] + "x", tier["torch_cuda"],
            tier["pins"]["bitsandbytes"],
            " (reference)" if tier.get("reference") else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
