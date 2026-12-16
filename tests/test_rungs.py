"""Rung contract for the three validation verdicts.

The CLI, the Python API and the shipped fixtures must agree on what each rung
means: a no-GPU estimate is schema-valid at best; a measured report that is
protocol-conformant is not yet dataset-eligible without its L0 sidecars; and
the shipped conformant fixture clears both profiles.
"""
import json
import subprocess
import sys
from pathlib import Path

import jsonschema

REPO = Path(__file__).resolve().parent.parent
FIX = REPO / "tests" / "fixtures"
SCHEMA = json.loads((REPO / "schema" / "energy.schema.json").read_text())
sys.path.insert(0, str(REPO / "tools"))
import validate  # noqa: E402


def _cli_json(report_path, *extra):
    r = subprocess.run(
        [sys.executable, str(REPO / "tools" / "validate.py"),
         str(report_path), "--json", *extra],
        capture_output=True, text=True, timeout=60)
    return r.returncode, json.loads(r.stdout)


def test_no_gpu_estimate_is_schema_valid_but_never_conformant(tmp_path):
    subprocess.run(
        [sys.executable, str(REPO / "entrypoint.py"), "energy_estimate",
         "--dry_run", "--parameters_file",
         "workspace/parameters/energy_params.yaml",
         "--gpu_arch", "blackwell", "--output_dir", str(tmp_path)],
        cwd=REPO, check=True, capture_output=True, text=True, timeout=120)
    report = json.loads((tmp_path / "energy.json").read_text())
    jsonschema.validate(report, SCHEMA)

    verdict, viol, _ = validate.validate_report(report, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid"
    assert len(viol) == 1 and "§4.1.4]" in viol[0], viol

    code, payload = _cli_json(tmp_path / "energy.json")
    assert code == 1, payload
    assert payload["verdict"] == "schema-valid", payload
    assert len(payload["violations"]) == 1, payload
    assert "§4.1.4]" in payload["violations"][0], payload


def test_measured_report_without_sidecars_is_conformant_not_eligible():
    report = json.loads((FIX / "conformant-v1.1.json").read_text())
    report.pop("power_trace")
    verdict, viol, _ = validate.validate_report(report, SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol
    assert viol == []

    verdict, viol, _ = validate.validate_report(
        report, SCHEMA, "dataset-eligible", report_dir=None)
    assert verdict == "protocol-conformant", viol
    joined = "\n".join(viol)
    assert "no whole-run power-trace sidecar attached" in joined, joined


def test_conformant_fixture_clears_dataset_eligible_via_cli():
    code, payload = _cli_json(
        FIX / "conformant-v1.1.json", "--profile", "dataset-eligible")
    assert code == 0, payload
    assert payload["verdict"] == "dataset-eligible", payload
    assert payload["violations"] == [], payload
    assert any("DATASET level" in n for n in payload["notes"]), payload
