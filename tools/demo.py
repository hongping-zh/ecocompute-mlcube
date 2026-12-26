#!/usr/bin/env python3
"""EcoCompute demo - the verification story, on CPU, in seconds.

No GPU, no torch, no model download: Python 3.10+ only - jsonschema is
optional (a bundled stdlib checker covers the shipped schema). The demo
runs tools/validate.py over the two reports shipped under examples/ and
checks that the re-computation clauses (4.7.5/4.7.6) behave exactly as
designed:

  accepted-trace            schema-valid; the digest and re-integration
                            clauses are SILENT: the sidecar CSV's raw
                            bytes hash to the declared sha256, and the
                            trapezoid re-integration of the in-window
                            rows matches the declared integral.
  rejected-tampered-trace   schema-valid; 4.7.5 fires (the sidecar
                            bytes no longer hash to the declared digest
                            - tamper detection) and 4.7.6 fires (the
                            re-integration no longer matches the
                            headline).

Both fixtures are intentionally NOT protocol-conformant as whole
reports: they are illustrative (no same-session FP16 baseline, non-core
token/iteration counts, software-block gaps). The demo asserts only the
tamper-detection behavior - the part a reviewer without a GPU can
verify end to end, the same re-computation the software paper's
Validation and testing section describes.

Exit codes:
  0  both cases behaved as documented
  1  a case did not behave as documented (validator regression)
  3  fixtures unreadable (broken checkout)

Usage:
  python tools/demo.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import validate  # noqa: E402

EXAMPLES = REPO / "examples"
SCHEMA = json.loads(validate.DEFAULT_SCHEMA.read_text(encoding="utf-8"))
CASES = [
    ("accepted-trace", "intact sidecar: digest + re-integration quiet", False),
    ("rejected-tampered-trace", "tampered sidecar: 4.7.5/4.7.6 must fire", True),
]


def run_case(case_dir: Path, expect_tamper_detected: bool) -> tuple[bool, list[str]]:
    """Validate one shipped example. Returns (behaved_as_documented, lines).

    The verdict must be schema-valid either way (both fixtures pass the
    structure schema; what differs is the sidecar re-computation), and
    the 4.7.5/4.7.6 clauses must be present exactly in the tampered one.
    """
    report = json.loads((case_dir / "energy.json").read_text(encoding="utf-8"))
    verdict, violations, _notes = validate.validate_report(
        report, SCHEMA, "v1.1-core", report_dir=case_dir)

    lines = [f"  verdict: {verdict} ({len(violations)} violations)"]
    digest_hits = [v for v in violations if "4.7.5" in v]
    integral_hits = [v for v in violations if "4.7.6" in v]

    if verdict != "schema-valid":
        lines.append("  unexpected verdict (both fixtures are schema-valid by construction)")
        return False, lines

    if expect_tamper_detected:
        behaved = bool(digest_hits) and bool(integral_hits)
        if digest_hits:
            lines.append("  4.7.5 FIRED: " + digest_hits[0].split("] ", 1)[-1][:100])
        else:
            lines.append("  4.7.5 did not fire - tampering went undetected (regression!)")
        if integral_hits:
            lines.append("  4.7.6 FIRED: " + integral_hits[0].split("] ", 1)[-1][:100])
        else:
            lines.append("  4.7.6 did not fire (regression!)")
    else:
        behaved = not digest_hits and not integral_hits
        if behaved:
            lines.append("  4.7.5/4.7.6 quiet: sidecar bytes hash to the declared digest and")
            lines.append("  the trapezoid re-integration matches the declared headline")
        else:
            lines.append("  4.7.5/4.7.6 fired on the INTACT fixture (false positive - regression!)")
    return behaved, lines


def main() -> int:
    print("== EcoCompute demo (CPU only, no GPU / torch / model download) ==")
    print("Two shipped reports, one validator run each: does the sidecar")
    print("re-computation separate an intact record from a tampered one?\n")

    all_ok = True
    for name, purpose, expect_tamper in CASES:
        case_dir = EXAMPLES / name
        print(f"[{name}]  expected: {purpose}")
        try:
            ok, lines = run_case(case_dir, expect_tamper)
        except (OSError, json.JSONDecodeError) as e:
            print(f"  cannot read fixture: {e}")
            return 3
        for line in lines:
            print(line)
        print(f"  -> {'PASS' if ok else 'FAIL'}\n")
        all_ok = all_ok and ok

    if all_ok:
        print("demo result: both cases behaved as documented (exit 0)")
        print("next steps: a real measurement needs a GPU - see QUICKSTART.md;")
        print("doctor checks yours: python tools/doctor.py  (PyPI install: ecocompute doctor)")
        return 0
    print("demo result: a case misbehaved - validator regression (exit 1)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
