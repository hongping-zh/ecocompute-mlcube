"""Tests for tools/validate.py: schema-valid is not protocol-conformant.

The three verdicts must stay distinct:

  schema-valid          structure passes energy.schema.json
  protocol-conformant   structure + every Protocol v1.1 MUST (v1.1-core)
  dataset-eligible      conformance + reportability extras

Fixtures:
  re-measured-4090-nf4.json   the real 2026-09-25 trial-A report (schema-valid;
                              honest gaps: no thermal block, no window statement,
                              no window note, no decoding strategy, no L0 sidecars)
  conformant-v1.1.json        the same report + thermal block + window/decoding/
                              arm-order records, fully conformant
  energy.no-gpu.json          the no-GPU estimate path (schema-valid; only the
                              non-measured root-cause violation, 4.1.4)
"""
import copy
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import validate  # noqa: E402

SCHEMA = json.loads((REPO / "schema" / "energy.schema.json").read_text())
FIX = REPO / "tests" / "fixtures"


def load(name):
    return json.loads((FIX / name).read_text())


def test_real_retest_report_is_schema_valid_but_not_conformant():
    """The 2026-09-25 two-card re-test report (schema 1.3): structure fine,
    but it records no thermal block, no window statement, no decoding
    strategy, and no full-L0 measure_window sidecar for either arm. The
    schema-1.5-only window_note MUST is version-gated and does not apply to
    this legacy report."""
    verdict, viol, _ = validate.validate_report(
        load("re-measured-4090-nf4.json"), SCHEMA, "v1.1-core")
    assert verdict == "schema-valid"
    joined = "\n".join(viol)
    for frag in ("thermal block missing", "window not stated",
                 "decoding strategy not recorded",
                 "no verifiable L0 measure-window sidecar for role 'primary'",
                 "no verifiable L0 measure-window sidecar for role "
                 "'fp16_baseline'"):
        assert frag in joined, joined
    assert "window_note missing" not in joined, joined
    assert len(viol) == 5, joined


def test_conformant_fixture_passes_core():
    verdict, viol, _ = validate.validate_report(
        load("conformant-v1.1.json"), SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol
    assert viol == []


def test_conformant_fixture_is_dataset_eligible():
    """The re-test report carries a whole-run power trace, so the conformant
    fixture is also dataset-eligible (replication counts stay dataset-level)."""
    verdict, viol, notes = validate.validate_report(
        load("conformant-v1.1.json"), SCHEMA, "dataset-eligible", report_dir=FIX)
    assert verdict == "dataset-eligible", viol
    assert any("DATASET level" in n for n in notes)


def test_no_gpu_report_flags_only_the_non_measured_root_cause():
    """D1: a schema-valid non-measured report is held back by the provenance
    root cause (4.1.4) alone. Measured-only gaps (software contents, thermal,
    arm order, warm-up) must not cascade on top of it."""
    verdict, viol, _ = validate.validate_report(
        json.loads((REPO / "examples" / "energy.no-gpu.json").read_text()),
        SCHEMA, "v1.1-core")
    assert verdict == "schema-valid"
    joined = "\n".join(viol)
    assert len(viol) == 1, joined
    assert "§4.1.4]" in viol[0], joined
    assert "protocol conformance requires a measured report" in viol[0], joined
    for frag in ("warm-up", "software block missing", "arm order not recorded"):
        assert frag not in joined, joined


def test_measured_report_requires_a_window_note():
    # Schema 1.5 requires the field with minLength 1 on a measured report;
    # whitespace-only passes the schema and is still rejected by the validator.
    for mutate in (
            lambda m: m.pop("window_note"),
            lambda m: m.__setitem__("window_note", "")):
        d = load("conformant-v1.1.json")
        mutate(d["measurement"])
        verdict, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
        assert verdict == "schema-invalid", viol
        assert any("window_note" in v or "measurement" in v for v in viol), viol
    d = load("conformant-v1.1.json")
    d["measurement"]["window_note"] = "   "
    verdict, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    joined = "\n".join(viol)
    assert "§4.4.2]" in joined and "window_note missing" in joined, joined

    # legacy schema 1.4 reports do not acquire the 1.5 requirement
    old = load("conformant-v1.1.json")
    old["schema_version"] = "ecocompute-energy/1.4"
    old["measurement"].pop("window_note")
    verdict, viol, _ = validate.validate_report(old, SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol


def test_non_measured_report_skips_measured_only_requirements():
    """D1: a report is measured only when basis == measured AND
    measurement_source == direct-nvml. Every other combination is
    non-measured: schema-valid at best, with only the 4.1.4 provenance root
    cause - measured-only checks (and their arithmetic) do not cascade."""
    d = load("conformant-v1.1.json")
    d["results"]["basis"] = "interpolated"
    d["measurement_source"] = "ecocompute-dataset (no local GPU)"
    d["measurement"]["window"] = "whole-process"
    del d["measurement"]["window_note"]
    # protocol-core values that differ from 256/10/10 Hz/warm-up, while the
    # tokens_generated arithmetic still closes (128 x 20 = 2560)
    d["measurement"]["tokens_per_run"] = 128
    d["measurement"]["iterations"] = 20
    d["measurement"]["warmup"] = 0
    d["measurement"]["sample_rate_hz"] = 1
    del d["thermal"]
    d["software"] = {}
    d["workload"]["params_b"] = None
    d["workload"].pop("decoding", None)
    verdict, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", (verdict, viol)
    assert len(viol) == 1, viol
    assert "§4.1.4]" in viol[0] and "protocol conformance requires" in viol[0], viol

    # even a contradictory measured-only headline is not graded on a
    # non-measured report (D1: only the provenance root cause)
    d2 = load("conformant-v1.1.json")
    d2["results"]["basis"] = "interpolated"
    d2["measurement_source"] = "ecocompute-dataset (no local GPU)"
    d2["results"]["total_energy_joules"] = 123.0
    _, viol2, _ = validate.validate_report(d2, SCHEMA, "v1.1-core")
    assert len(viol2) == 1 and "§4.1.4]" in viol2[0], viol2


def test_measured_report_requires_positive_params_b():
    # Schema 1.5 makes params_b a positive number on measured reports; the
    # schema rejects missing/null/non-positive values before semantics.
    for value in (None, 0, -3.0):
        d = load("conformant-v1.1.json")
        d["workload"]["params_b"] = value
        verdict, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
        assert verdict == "schema-invalid", (value, viol)
        assert any("params_b" in v for v in viol), (value, viol)
    # legacy 1.4 reports are not retroactively required to carry params_b
    old = load("conformant-v1.1.json")
    old["schema_version"] = "ecocompute-energy/1.4"
    old["workload"]["params_b"] = None
    verdict, viol, _ = validate.validate_report(old, SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol
    # non-measured: null is allowed (only the 4.1.4 root cause is reported)
    d = load("conformant-v1.1.json")
    d["results"]["basis"] = "interpolated"
    d["measurement_source"] = "ecocompute-dataset (no local GPU)"
    d["workload"]["params_b"] = None
    _, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert not any("params_b" in v for v in viol), viol


def test_measured_report_must_record_the_pin_comparison_verdict():
    d = load("conformant-v1.1.json")
    d["software"].pop("matches_reference_pins")
    d["software"].pop("differs_from_reference_pins")
    d["software"].pop("comparability_note")
    verdict, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert verdict == "schema-invalid", viol
    assert any("matches_reference_pins" in v for v in viol), viol

    # legacy 1.4 measured reports are exempt from the new schema MUST and
    # the version-gated validator MUST (D4/D11: no retroactive breakage)
    old = load("conformant-v1.1.json")
    old["schema_version"] = "ecocompute-energy/1.4"
    old["software"].pop("matches_reference_pins")
    old["software"].pop("differs_from_reference_pins")
    old["software"].pop("comparability_note")
    verdict, viol, _ = validate.validate_report(old, SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol

    # matches: false must explain itself with differences and a caveat
    d = load("conformant-v1.1.json")
    d["software"]["differs_from_reference_pins"] = []
    _, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert any("§4.5.3]" in v and "differs_from_reference_pins is empty or missing"
               in v for v in viol), viol

    d = load("conformant-v1.1.json")
    d["software"].pop("differs_from_reference_pins")
    _, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert any("§4.5.3]" in v and "differs_from_reference_pins is empty or missing"
               in v for v in viol), viol

    d = load("conformant-v1.1.json")
    d["software"].pop("comparability_note")
    _, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert any("§4.5.3]" in v and "comparability_note is missing or empty"
               in v for v in viol), viol

    d = load("conformant-v1.1.json")
    d["software"]["comparability_note"] = "   "
    _, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert any("§4.5.3]" in v and "comparability_note is missing or empty"
               in v for v in viol), viol


def test_steady_mode_without_steady_state_warns_but_stays_conformant():
    d = load("conformant-v1.1.json")
    d["thermal"]["mode"] = "steady"
    d["thermal"]["steady_state_reached"] = False
    verdict, viol, notes = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol
    assert any("steady_state_reached is false" in n and "4.6.4" in n
               for n in notes), notes

    d = load("conformant-v1.1.json")
    d["thermal"]["mode"] = "cold"
    d["thermal"]["steady_state_reached"] = False
    verdict, viol, notes = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol
    assert notes == [], notes


def test_schema_invalid_report_fails_first():
    d = load("conformant-v1.1.json")
    d["measurement"]["sample_rate_hz"] = "fast"  # not a number at all
    verdict, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert verdict == "schema-invalid"
    assert viol


def test_quantized_without_fp16_baseline_is_a_violation():
    d = load("conformant-v1.1.json")
    d["results"]["vs_fp16_energy_pct"] = None
    d["results"]["fp16_energy_per_token_mj"] = None
    verdict, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid"
    assert any("FP16 baseline" in v for v in viol)


def test_measured_basis_requires_direct_nvml():
    d = load("conformant-v1.1.json")
    d["measurement_source"] = "vendor-typical-power"
    verdict, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid"
    assert any("direct-nvml" in v for v in viol)


def test_direct_nvml_requires_measured_basis():
    """4.1.4 is two-way: direct-NVML is an on-device measurement, so pairing
    it with a non-measured results.basis contradicts the provenance."""
    d = load("conformant-v1.1.json")
    d["results"]["basis"] = "interpolated"
    verdict, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    assert any("§4.1.4]" in v and "direct-nvml" in v and "results.basis" in v
               for v in viol), viol


def test_non_measured_report_cannot_be_protocol_conformant():
    """The B-rung certificate is for measured reports only. An otherwise
    complete fallback-labelled report is schema-valid at best, even when all
    of its arithmetic closes."""
    d = load("conformant-v1.1.json")
    d["results"]["basis"] = "interpolated"
    d["measurement_source"] = "ecocompute-dataset (no local GPU)"
    verdict, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    joined = "\n".join(viol)
    assert "§4.1.4]" in joined and "protocol conformance requires" in joined, joined
    assert not any("4.7.7" in v for v in viol), viol


def test_basis_flip_with_direct_nvml_reports_only_the_provenance_root_cause():
    """basis=interpolated with direct-nvml is non-measured (D1): the 4.1.4
    contradiction is the only v1.1-core violation; the measured-only 4.2
    baseline check does not cascade onto it."""
    d = load("conformant-v1.1.json")
    d["results"]["basis"] = "interpolated"
    d["results"]["vs_fp16_energy_pct"] = None
    d["results"]["fp16_energy_per_token_mj"] = None
    verdict, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    assert len(viol) == 1 and "§4.1.4]" in viol[0], viol
    assert "direct-nvml" in viol[0], viol
    assert not any("FP16 baseline" in v for v in viol), viol


def test_honest_thermal_failure_states_pass():
    """steady_state_reached: false and basis: 'unavailable' are VALID - only
    fabrication fails."""
    d = load("conformant-v1.1.json")
    d["thermal"] = {"mode": "cold", "basis": "unavailable",
                    "steady_state_reached": False, "arm_order": "randomized",
                    "note": "card reports no sensor"}
    verdict, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol


def test_thermal_measured_requires_temperatures_and_cooldown():
    """4.6.1: a measured thermal block without the temperature records and
    cooldown is not conformant - 'mode+basis' alone is exactly the gap the
    negative probe found."""
    d = load("conformant-v1.1.json")
    d["thermal"] = {"mode": "cold", "basis": "measured",
                    "arm_order": "randomized"}
    verdict, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid"
    joined = "\n".join(viol)
    for frag in ("warmup_runs", "cooldown_s", "temperature_start_c",
                 "temperature_end_c", "temperature_peak_c",
                 "temperature_steady_c"):
        assert frag in joined, joined


def test_steady_temperature_excused_only_by_honest_marker():
    d = load("conformant-v1.1.json")
    d["thermal"]["temperature_steady_c"] = None
    d["thermal"]["steady_state_reached"] = False  # honest: never settled
    verdict, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol
    d["thermal"]["steady_state_reached"] = None  # not honest, just absent
    verdict, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid"
    assert any("temperature_steady_c" in v for v in viol)


def test_arm_order_recorded_or_disclosed():
    d = load("conformant-v1.1.json")
    del d["thermal"]["arm_order"]
    verdict, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid"
    assert any("arm order not recorded" in v for v in viol)
    keep_note = d["thermal"]["note"]
    d["thermal"]["note"] = ""  # fixed order, deviation nowhere disclosed
    d["thermal"]["arm_order"] = "fixed"
    verdict, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid"
    assert any("deviation is not disclosed" in v for v in viol)
    d["thermal"]["arm_order"] = "fixed (same-day reruns, disclosed)"
    d["thermal"]["note"] = keep_note + " Arms ran back to back; deviation from 4.6.2 disclosed here."
    verdict, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol


def test_measured_report_requires_nvml_method():
    """4.1.1: the power source MUST be NVML - 'method': anything else breaks a
    measured claim even when measurement_source says direct-nvml."""
    d = load("conformant-v1.1.json")
    d["measurement"]["method"] = "vendor power estimate (SMI)"
    verdict, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid"
    assert any("NVML" in v for v in viol)


def test_core_requires_tokens_iterations_window_decoding_present():
    """Missing protocol facts can never be protocol-conformant: an
    unrecorded 256/10/generation/greedy cannot be verified (4.3.2/4.4.2).
    A 1.2 report may omit tokens_per_run/iterations at the SCHEMA level -
    the validator must still refuse conformance for them."""
    d = load("conformant-v1.1.json")
    d["schema_version"] = "ecocompute-energy/1.2"
    for k in ("tokens_per_run", "iterations", "window"):
        del d["measurement"][k]
    del d["workload"]["decoding"]
    verdict, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid"
    joined = "\n".join(viol)
    for frag in ("tokens_per_run not recorded", "decode iterations not recorded",
                 "window not stated", "decoding strategy not recorded"):
        assert frag in joined, joined


def test_v13_report_with_wrong_values_is_caught_by_the_validator():
    """Schema 1.3 already requires tokens_per_run/iterations to EXIST; the
    validator is what catches WRONG values (1 instead of 10, 128 instead of
    256)."""
    d = load("conformant-v1.1.json")
    d["measurement"]["iterations"] = 1
    d["measurement"]["tokens_per_run"] = 128
    verdict, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid"
    joined = "\n".join(viol)
    assert "decode iterations is 1" in joined
    assert "tokens_per_run is 128" in joined


def test_schema_1_0_is_below_the_protocol_floor():
    """4.5.2: conformance is defined against 1.2+; a 1.0 report is schema-valid
    but never protocol-conformant, however complete it looks."""
    d = load("conformant-v1.1.json")
    d["schema_version"] = "ecocompute-energy/1.0"
    verdict, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid"
    assert any("1.2 or later" in v for v in viol)


def test_negative_probe_report_is_rejected():
    """Regression: the hand-built report that used to sail through as
    'protocol violations: 0 / protocol-conformant'. Every one of its gaps
    must now be caught."""
    bad = {
        "schema_version": "ecocompute-energy/1.3",
        "benchmark": "ecocompute-energy-methodology",
        "scenario": "SingleStream",
        "system_under_test": {"gpu": "RTX 4090", "gpu_arch": "ada",
                              "accelerator_count": 1},
        "workload": {"model_name": "Qwen/Qwen2.5-3B", "params_b": 3.0,
                     "precision": "NF4", "batch_size": 1, "context_length": 2048},
        "measurement": {"method": "nvidia-smi power averaging",
                        "sample_rate_hz": 10, "tokens_per_run": 256,
                        "iterations": 1, "warmup": 1},
        "software": {"python": "3.10",
                     "packages": {"torch": "2", "transformers": "4",
                                  "bitsandbytes": "0.5"},
                     "nvidia_driver": "595"},
        "measurement_source": "direct-nvml",
        "results": {"total_energy_joules": 1.0, "tokens_generated": 256,
                    "energy_per_token_mj": 3.9, "avg_power_watts": 100.0,
                    "throughput_tokens_per_s": 25.0, "basis": "measured",
                    "fp16_energy_per_token_mj": 3.5, "vs_fp16_energy_pct": 11.0},
        "thermal": {"mode": "cold", "basis": "measured"},
    }
    verdict, viol, _ = validate.validate_report(bad, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", (verdict, viol)
    joined = "\n".join(viol)
    for frag in ("NVML on-device",            # 4.1.1 method
                 "decode iterations is 1",    # 4.3.2 iterations == 10
                 "window not stated",         # 4.4.1
                 "decoding strategy not recorded",  # 4.3.2 greedy
                 "arm order not recorded",    # 4.6.2
                 "temperature_start_c", "cooldown_s"):  # 4.6.1
        assert frag in joined, joined


def test_pin_mismatch_must_be_flagged():
    d = load("conformant-v1.1.json")
    d["software"]["differs_from_reference_pins"] = ["bitsandbytes==0.50.2"]
    d["software"]["matches_reference_pins"] = True  # inconsistent
    verdict, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid"
    assert any("matches_reference_pins" in v for v in viol)


def test_batch_size_2_is_flagged_as_off_core():
    d = load("conformant-v1.1.json")
    d["workload"]["batch_size"] = 2
    verdict, viol, _ = validate.validate_report(d, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid"
    assert any("batch" in v for v in viol)


def test_cli_exit_codes(tmp_path):
    """0 conformant, 1 schema-valid-but-violating, 2 schema-invalid."""
    import subprocess
    ok = subprocess.run(
        [sys.executable, str(REPO / "tools" / "validate.py"),
         str(FIX / "conformant-v1.1.json")], capture_output=True)
    viol = subprocess.run(
        [sys.executable, str(REPO / "tools" / "validate.py"),
         str(FIX / "re-measured-4090-nf4.json")], capture_output=True)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema_version": "ecocompute-energy/1.3"}))
    inv = subprocess.run(
        [sys.executable, str(REPO / "tools" / "validate.py"), str(bad)],
        capture_output=True)
    assert ok.returncode == 0
    assert viol.returncode == 1
    assert inv.returncode == 2


def test_entrypoint_validate_subcommand(tmp_path):
    """`python entrypoint.py validate report.json` is the user-facing alias."""
    import subprocess
    r = subprocess.run(
        [sys.executable, str(REPO / "entrypoint.py"), "validate",
         str(FIX / "conformant-v1.1.json")], capture_output=True, text=True)
    assert r.returncode == 0
    assert "protocol-conformant" in r.stdout


# --- 4.7 power-trace L0 fields (schema 1.3-r7) -----------------------------

def _l0_report(entry_extra, block_extra=None):
    r = load("conformant-v1.1.json")
    entry = {"role": "primary", "precision": "NF4", "file": "power_trace.csv",
             "stream": "measure_window", "samples": 3, "dropped_samples": 0,
             "sha256": "a" * 64, "bytes": 12,
             "sample_window": {"first_sample": 0, "last_sample": 2},
             "integral": {"rule": "trapezoid-csv-v1", "value": 9076.849,
                          "unit": "joules", "note": "n"}}
    entry.update(entry_extra)
    # schema 1.4 (r12): a measured report with an NF4 primary and an FP16
    # comparison needs a full-L0 measure_window target per arm.
    fp16 = {"role": "fp16_baseline", "precision": "FP16",
            "file": "power_trace_fp16.csv", "stream": "measure_window",
            "samples": 3, "dropped_samples": 0, "sha256": "b" * 64,
            "bytes": 12, "sample_window": {"first_sample": 0, "last_sample": 2},
            "integral": {"rule": "trapezoid-csv-v1", "value": 8771.55,
                         "unit": "joules", "note": "n"}}
    r["power_trace"]["files"] = [entry, fp16]
    if block_extra:
        r["power_trace"].update(block_extra)
    return r


def test_l0_fields_on_conformant_report_stay_conformant():
    verdict, viol, _ = validate.validate_report(_l0_report({}), SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol


def test_l0_revision_requires_digests_on_every_file():
    r = _l0_report({}, {"l0_revision": "1.3-r7"})
    del r["power_trace"]["files"][0]["sha256"]
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid"
    assert any("4.7.1" in v for v in viol), viol


def test_measure_window_file_must_carry_the_full_l0_set():
    r = _l0_report({})
    del r["power_trace"]["files"][0]["integral"]
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid"
    assert any("4.7.2" in v and "integral" in v for v in viol), viol


def test_sample_window_indices_must_be_coherent_with_samples():
    r = _l0_report({"sample_window": {"first_sample": 0, "last_sample": 7}})
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid"
    assert any("4.7.4" in v for v in viol), viol
    r2 = _l0_report({"sample_window": {"first_sample": 2, "last_sample": 1}})
    _, viol2, _ = validate.validate_report(r2, SCHEMA, "v1.1-core")
    assert any("4.7.4" in v for v in viol2), viol2


# --- 4.7.5-4.7.8 L0 recompute clauses (validator re-derives from disk) ------

import hashlib  # noqa: E402

EXAMPLES = REPO / "examples"


def _write_sidecar(tmp_path, rows, newline="\n",
                   name="power_trace_measure.csv", wfmt="{:.1f}"):
    """Write a t_s,power_w CSV; returns (path, raw_bytes)."""
    lines = ["t_s,power_w"] + [f"{t:.3f},{wfmt.format(w)}" for t, w in rows]
    raw = ("\r\n" if newline == "\r\n" else "\n").join(lines).encode()
    p = tmp_path / name
    p.write_bytes(raw)
    return p, raw


def _example_report(report_dir):
    """The shipped accepted example, loaded and re-validated from its dir."""
    r = json.loads((report_dir / "energy.json").read_text())
    return r


def _conformant_l0_report(tmp_path, rows=None, newline="\n"):
    """A minimal conformant r7 report + on-disk sidecar built with real code.

    rows default: 4 samples at 10 Hz over 0.3 s, trapezoid =
    (1.0+2.0)/2*0.1 + (2.0+1.5)/2*0.1 + (1.5+1.0)/2*0.1 = 0.45 J exactly.
    The rest of the headline is made self-consistent (total = per-token x
    tokens; vs-FP16 follows from the two per-token figures) so each L0 test
    isolates the edge it means to test.
    """
    if rows is None:
        rows = [(0.0, 1.0), (0.1, 2.0), (0.2, 1.5), (0.3, 1.0)]
    _, raw = _write_sidecar(tmp_path, rows, newline)
    total = 0.0
    for (t1, w1), (t2, w2) in zip(rows, rows[1:]):
        total += (w1 + w2) / 2.0 * (t2 - t1)
    total = round(total, 6)
    e_mj = round(total * 1000.0 / 2560, 3)
    f_mj = round(e_mj * 0.9, 3)
    vs = round((e_mj / f_mj - 1.0) * 100.0, 1) if f_mj else 0.0
    fp16_total = round(f_mj * 2560 / 1000.0, 6)
    _, fp16_raw = _write_sidecar(
        tmp_path, [(0.0, 0.0), (0.1, fp16_total * 20.0)], newline,
        name="power_trace_fp16_measure.csv", wfmt="{:.6f}")
    r = _l0_report({
        "file": "power_trace_measure.csv",
        "samples": len(rows),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "sample_window": {"first_sample": 0, "last_sample": len(rows) - 1},
        "integral": {"rule": "trapezoid-csv-v1", "value": total,
                     "unit": "joules", "note": "n"},
    })
    fp16 = r["power_trace"]["files"][1]
    fp16.update({
        "file": "power_trace_fp16_measure.csv",
        "samples": 2,
        "sha256": hashlib.sha256(fp16_raw).hexdigest(),
        "bytes": len(fp16_raw),
        "sample_window": {"first_sample": 0, "last_sample": 1},
        "integral": {"rule": "trapezoid-csv-v1", "value": fp16_total,
                     "unit": "joules", "note": "n"},
    })
    # headline must agree with the integral for a measure_window entry, and
    # the headline chain must close on itself
    r["results"]["total_energy_joules"] = total
    r["results"]["energy_per_token_mj"] = e_mj
    r["results"]["fp16_energy_per_token_mj"] = f_mj
    r["results"]["vs_fp16_energy_pct"] = vs
    # 4.7.9: power / throughput must reproduce the per-token headline
    if e_mj > 0:
        r["results"]["throughput_tokens_per_s"] = round(
            r["results"]["avg_power_watts"] * 1000.0 / e_mj, 4)
    return r


def test_validator_accepts_a_consistent_sidecar(tmp_path):
    r = _conformant_l0_report(tmp_path)
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert verdict == "protocol-conformant", viol


def test_validator_accepts_crlf_sidecar_covered_by_its_digest(tmp_path):
    # the digest is over raw bytes (CRLF included); parsing tolerates CRLF,
    # so a legitimately CRLF-written file must still pass both 4.7.5 and 4.7.6
    r = _conformant_l0_report(tmp_path, newline="\r\n")
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert verdict == "protocol-conformant", viol


def test_validator_flags_a_tampered_sidecar(tmp_path):
    r = _conformant_l0_report(tmp_path)
    p = tmp_path / "power_trace_measure.csv"
    raw = p.read_bytes().replace(b"2.0", b"9.0")
    p.write_bytes(raw)
    _, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert any("4.7.5" in v and "tampered" in v for v in viol), viol


def test_validator_flags_a_truncated_sidecar(tmp_path):
    r = _conformant_l0_report(tmp_path)
    p = tmp_path / "power_trace_measure.csv"
    raw = p.read_bytes()
    p.write_bytes(raw[:raw.rindex(b"\n")])  # cut at a line boundary
    _, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert any("4.7.5" in v and "truncated" in v for v in viol), viol


def test_validator_flags_a_missing_sidecar(tmp_path):
    r = _conformant_l0_report(tmp_path)
    (tmp_path / "power_trace_measure.csv").unlink()
    _, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert any("4.7.5" in v and "not found" in v for v in viol), viol


def test_validator_flags_an_absolute_sidecar_path(tmp_path):
    # path escape: pathlib drops report_dir when the right operand is
    # absolute, so an absolute files[].file would have the recompute read
    # (and certify) a file outside the validated directory — rejected even
    # when the digest honestly matches that out-of-tree file
    r = _conformant_l0_report(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    csv = tmp_path / "power_trace_measure.csv"
    csv.rename(elsewhere / csv.name)
    r["power_trace"]["files"][0]["file"] = str(elsewhere / csv.name)
    _, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert any("4.7.5" in v and "escape" in v for v in viol), viol
    # and the out-of-tree file is never read: no digest mismatch is reported
    assert not any("does not match" in v for v in viol), viol


def test_validator_flags_a_dotdot_sidecar_path(tmp_path):
    # '..' segments walk out of the report directory just like an absolute
    # path; the co-location contract rejects them too
    r = _conformant_l0_report(tmp_path)
    outside = tmp_path.parent / "dotdot_elsewhere"
    outside.mkdir(exist_ok=True)
    csv = tmp_path / "power_trace_measure.csv"
    csv.rename(outside / csv.name)
    r["power_trace"]["files"][0]["file"] = "../dotdot_elsewhere/" + csv.name
    _, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert any("4.7.5" in v and "escape" in v for v in viol), viol


def test_validator_flags_an_escaping_path_even_without_a_digest(tmp_path):
    # the co-location gate is not conditioned on a declared digest: a
    # digest-less whole_run entry must not point outside the tree either
    r = _conformant_l0_report(tmp_path)
    fe = r["power_trace"]["files"][0]
    for key in ("sha256", "bytes", "sample_window", "integral"):
        fe.pop(key, None)
    fe["stream"] = "whole_run"
    fe["file"] = "/etc/elsewhere/power_trace_measure.csv"  # Posix absolute
    _, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert any("4.7.5" in v and "escape" in v for v in viol), viol


def test_validator_rederives_the_integral_from_disk(tmp_path):
    r = _conformant_l0_report(tmp_path)
    r["power_trace"]["files"][0]["integral"]["value"] = 4.6  # falsified
    _, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert any("4.7.6" in v and "0.450000" in v for v in viol), viol


def test_validator_links_the_integral_to_the_headline(tmp_path):
    r = _conformant_l0_report(tmp_path)
    r["results"]["total_energy_joules"] = 1724.855  # headline drifted
    _, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert any("4.7.7" in v for v in viol), viol


def test_validator_links_integral_to_headline_without_files_too():
    # 4.7.7 is a pure cross-field check: it must fire even dict-only
    r = _l0_report({"integral": {"rule": "trapezoid-csv-v1",
                                 "value": 123.4, "unit": "joules",
                                 "note": "n"}})
    _, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert any("4.7.7" in v for v in viol), viol


# --- issue #52: 4.7.7 links each arm to ITS OWN headline --------------------

def _two_arm_l0_report(tmp_path=None, write_files=True):
    """The real issue #52 numbers: an NF4 primary at 7831.968186 J and a
    same-session FP16 baseline at 8665.838637 J, 2560 tokens each.

    The old 4.7.7 compared BOTH measure-window integrals against the primary
    results.total_energy_joules and flagged this valid report; the FP16 arm
    must link to fp16_energy_per_token_mj (3385.093 mJ/token) instead.
    """
    entries = []
    for role, precision, fname, total in (
            ("primary", "NF4", "power_trace_measure.csv", 7831.968186),
            ("fp16_baseline", "FP16", "power_trace_fp16_measure.csv",
             8665.838637)):
        raw = None
        if write_files:
            # two rows at 10 Hz: trapezoid = (0 + 20*total)/2 * 0.1 s == total
            _, raw = _write_sidecar(tmp_path,
                                    [(0.0, 0.0), (0.1, total * 20.0)],
                                    name=fname, wfmt="{:.6f}")
        entries.append({
            "role": role, "precision": precision, "file": fname,
            "stream": "measure_window", "samples": 2, "dropped_samples": 0,
            "sha256": hashlib.sha256(raw).hexdigest() if raw else "a" * 64,
            "bytes": len(raw) if raw else 12,
            "sample_window": {"first_sample": 0, "last_sample": 1},
            "integral": {"rule": "trapezoid-csv-v1", "value": total,
                         "unit": "joules", "note": "n"},
        })
    r = _l0_report({})
    r["power_trace"]["files"] = entries
    r["results"].update({
        "total_energy_joules": 7831.968,
        "tokens_generated": 2560,
        "energy_per_token_mj": 3059.363,
        "fp16_energy_per_token_mj": 3385.093,
        "vs_fp16_energy_pct": -9.6,
        # 4.7.9: the stored power and throughput must reproduce the headline
        "avg_power_watts": 96.3,
        "throughput_tokens_per_s": round(96.3 * 1000.0 / 3059.363, 4),
    })
    return r


def test_multi_arm_report_links_each_integral_to_its_own_headline(tmp_path):
    r = _two_arm_l0_report(tmp_path)
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert verdict == "protocol-conformant", viol


def test_issue_52_numbers_pass_without_files_too():
    r = _two_arm_l0_report(write_files=False)
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol


def test_fp16_link_allows_the_mj_quantization_floor(tmp_path):
    # 8665.838637 J vs 3385.093 mJ/token x 2560 implies a 8665.838080 J
    # total: a 0.557 mJ gap that is INHERENT to the %.3f mJ/token storage,
    # not a drift. A naive 0.5 mJ tolerance would still flag this valid
    # report (the first cut of the issue-52 fix did); the floor is
    # n_tokens x 0.5 uJ/token.
    r = _two_arm_l0_report(tmp_path)
    gap = 8665.838637 - r["results"]["fp16_energy_per_token_mj"] * 2560 / 1000.0
    assert 5e-4 < gap <= 5e-7 * (2560 + 1)
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert verdict == "protocol-conformant", viol


def test_fp16_integral_cannot_borrow_the_primary_total(tmp_path):
    # an FP16 sidecar whose integral equals the PRIMARY total is internally
    # consistent (4.7.6 quiet) but is not the FP16 arm's headline: 4.7.7
    # must fire on the FP16 file only
    r = _two_arm_l0_report(tmp_path)
    fe = r["power_trace"]["files"][1]
    _, raw = _write_sidecar(tmp_path,
                            [(0.0, 0.0), (0.1, 7831.968186 * 20.0)],
                            name=fe["file"], wfmt="{:.6f}")
    fe["sha256"] = hashlib.sha256(raw).hexdigest()
    fe["bytes"] = len(raw)
    fe["integral"]["value"] = 7831.968186
    _, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert any("4.7.7" in v and "files[1]" in v for v in viol), viol
    assert not any("4.7.6" in v for v in viol), viol
    assert not any("4.7.7" in v and "files[0]" in v for v in viol), viol


def test_fp16_link_fails_without_tokens_generated(tmp_path):
    # the FP16 headline is per-token: without tokens_generated the implied
    # total cannot be reconstructed. Silently skipping the link would let a
    # report drop the field and declare ANY FP16 integral, so the claim is
    # unverifiable - a violation, not a pass (review of issue #52's fix)
    r = _two_arm_l0_report(tmp_path)
    del r["results"]["tokens_generated"]
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert verdict == "schema-valid"
    assert any("4.7.7" in v and "unverifiable" in v for v in viol), viol


def test_fp16_integral_claim_needs_tokens_even_when_primary_links(tmp_path):
    # the concrete bypass: drop tokens_generated AND declare a fabricated
    # 9000 J FP16 integral; the sidecar, digest and integral all agree, so
    # only the 4.7.7 unverifiable check stands between this and a pass
    r = _two_arm_l0_report(tmp_path)
    del r["results"]["tokens_generated"]
    fe = r["power_trace"]["files"][1]
    _, raw = _write_sidecar(tmp_path, [(0.0, 0.0), (0.1, 9000.0 * 20.0)],
                            name=fe["file"], wfmt="{:.6f}")
    fe["sha256"] = hashlib.sha256(raw).hexdigest()
    fe["bytes"] = len(raw)
    fe["integral"]["value"] = 9000.0
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert verdict == "schema-valid"
    assert any("4.7.7" in v and "unverifiable" in v for v in viol), viol
    assert not any("4.7.6" in v for v in viol), viol


def test_fp16_link_accepts_an_integral_token_count(tmp_path):
    # JSON 2560.0 is an integer per JSON Schema; the link must compute, not
    # silently skip on a type-strict isinstance(..., int)
    r = _two_arm_l0_report(tmp_path)
    r["results"]["tokens_generated"] = 2560.0
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert verdict == "protocol-conformant", viol


def test_a_second_fp16_baseline_window_is_rejected():
    # one report carries one FP16 headline; a second baseline window would
    # link to the same fp16_energy_per_token_mj figure - ambiguous pairing
    r = _two_arm_l0_report(write_files=False)
    dup = json.loads(json.dumps(r["power_trace"]["files"][1]))
    dup["file"] = "power_trace_fp16_measure_2.csv"
    dup["sha256"] = "b" * 64
    r["power_trace"]["files"].append(dup)
    _, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert any("4.7.7" in v and "fp16_baseline" in v for v in viol), viol


def test_tokens_generated_must_match_tokens_per_run_times_iterations():
    r = _l0_report({})
    r["results"]["tokens_generated"] = 2559
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid"
    assert any("4.3.2" in v and "2559" in v for v in viol), viol


def test_vs_fp16_must_follow_from_the_per_token_ratio(tmp_path):
    # the bypass: set fp16_energy_per_token_mj equal to the primary figure
    # and copy the primary total into the FP16 integral (within the mJ
    # floor, so 4.7.7 stays quiet), keeping the stale vs_fp16 claim. The
    # claim itself must follow from the two stored per-token headlines.
    r = _two_arm_l0_report(tmp_path)
    r["results"]["fp16_energy_per_token_mj"] = 3059.363
    fe = r["power_trace"]["files"][1]
    _, raw = _write_sidecar(tmp_path,
                            [(0.0, 0.0), (0.1, 7831.968186 * 20.0)],
                            name=fe["file"], wfmt="{:.6f}")
    fe["sha256"] = hashlib.sha256(raw).hexdigest()
    fe["bytes"] = len(raw)
    fe["integral"]["value"] = 7831.968186
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert verdict == "schema-valid"
    assert any("4.2.1" in v for v in viol), viol
    assert not any("4.7.7" in v for v in viol), viol


def test_validator_checks_samples_count_against_the_file(tmp_path):
    r = _conformant_l0_report(tmp_path)
    r["power_trace"]["files"][0]["samples"] = 99
    _, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert any("4.7.8" in v for v in viol), viol


def test_shipped_accepted_example_passes_the_recompute_clauses():
    d = EXAMPLES / "accepted-trace"
    r = json.loads((d / "energy.json").read_text())
    # the example is deliberately illustrative (self-declared "not a real
    # measurement"), so full conformance is not the criterion here: the L0
    # recompute clauses (4.7.x) must all pass on the real CSV on disk
    _, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=d)
    assert not any("4.7." in v for v in viol), viol


def test_provenance_identity_is_shape_checked_not_truth_checked():
    """Clause 5.4: provenance.code_commit/image are traceability, not
    endorsement. The validator checks the shape (a non-empty string) and
    deliberately never the truth — anyone can rebuild an image with a
    forged commit string, and that must pass."""
    report = load("conformant-v1.1.json")
    # forged but well-shaped: must NOT trip 5.4
    report["provenance"]["code_commit"] = "0" * 40
    _, viol, _ = validate.validate_report(report, SCHEMA, "v1.1-core")
    assert not any("§4.5.4]" in v for v in viol), viol
    # whitespace-only passes the schema minLength but not 5.4
    report["provenance"]["code_commit"] = "   "
    _, viol, _ = validate.validate_report(report, SCHEMA, "v1.1-core")
    assert any("§4.5.4]" in v for v in viol), viol
    # a non-string is stopped at the schema layer first
    report["provenance"]["code_commit"] = {"nested": True}
    verdict, viol, _ = validate.validate_report(report, SCHEMA, "v1.1-core")
    assert verdict == "schema-invalid", viol
    # absent block entirely is fine (r5-era reports predate it)
    del report["provenance"]
    _, viol, _ = validate.validate_report(report, SCHEMA, "v1.1-core")
    assert not any("§4.5.4]" in v for v in viol), viol


def test_shipped_tampered_example_is_caught_by_the_validator():
    d = EXAMPLES / "rejected-tampered-trace"
    r = json.loads((d / "energy.json").read_text())
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=d)
    assert verdict != "protocol-conformant"
    assert any("4.7.5" in v for v in viol), viol


def test_usage_errors_exit_64_not_colliding_with_schema_invalid_2():
    """argparse's default usage exit is 2 - the same code the CLI documents
    for schema-invalid. A wrapper consuming the exit code could not tell bad
    CLI usage from a broken report. Usage errors must exit 64 (EX_USAGE)."""
    import subprocess

    for argv in ([], ["--nonexistent-flag"]):
        r = subprocess.run(
            [sys.executable, str(REPO / "tools" / "validate.py")] + argv,
            capture_output=True, text=True, timeout=60)
        assert r.returncode == 64, (argv, r.returncode, r.stderr)
        assert "usage:" in r.stderr.lower()


# --- headline chain + achieved sample rate (2026-12-14) ---------------------
# Two bypasses reported from outside:
#  - shrink energy_per_token_mj (re-state vs-FP16 to match) while total and
#    every sidecar stay intact -> the report was protocol-conformant;
#  - declare 10 Hz over a 1 Hz sidecar -> the digest/window/integral are all
#    self-consistent at any rate, so dataset-eligible passed.

def test_total_must_follow_from_per_token_times_tokens(tmp_path):
    """The exact probe: sidecar intact, vs-FP16 made consistent, per-token
    energy shrunk 10x. The total no longer matches its own per-token
    headline, so conformance must fail on the missing chain edge."""
    r = _conformant_l0_report(tmp_path)
    r["results"]["energy_per_token_mj"] = round(
        r["results"]["energy_per_token_mj"] / 10.0, 3)
    # keep 4.2.1 quiet: vs-FP16 still follows from the two stored figures
    r["results"]["vs_fp16_energy_pct"] = round(
        (r["results"]["energy_per_token_mj"]
         / r["results"]["fp16_energy_per_token_mj"] - 1.0) * 100.0, 1)
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert verdict == "schema-valid", viol
    joined = "\n".join(viol)
    assert "§4.7.7]" in joined and "does not round to energy_per_token_mj" in joined, joined
    # the sidecar, its digest and the vs-FP16 arithmetic are all untouched
    assert not any("4.7.5" in v or "4.7.6" in v for v in viol), viol
    assert not any("4.2.1" in v for v in viol), viol


def test_basis_flip_is_non_measured_and_reports_only_the_root_cause(tmp_path):
    """The provenance label cannot buy conformance: basis=interpolated with
    measurement_source=direct-nvml is non-measured (D1). v1.1-core reduces it
    to the 4.1.4 root cause; the measured-only headline chain is not graded
    on a non-measured report."""
    r = _conformant_l0_report(tmp_path)
    r["results"]["energy_per_token_mj"] = round(
        r["results"]["energy_per_token_mj"] / 10.0, 3)
    r["results"]["vs_fp16_energy_pct"] = round(
        (r["results"]["energy_per_token_mj"]
         / r["results"]["fp16_energy_per_token_mj"] - 1.0) * 100.0, 1)
    r["results"]["basis"] = "interpolated"
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert verdict == "schema-valid", viol
    assert len(viol) == 1, viol
    joined = "\n".join(viol)
    assert "§4.1.4]" in joined and "direct-nvml" in joined, joined
    assert not any("4.7.5" in v or "4.7.6" in v or "4.7.7" in v
                   or "4.2.1" in v for v in viol), viol


def test_basis_and_source_flip_is_non_measured_and_not_conformant(tmp_path):
    """Relabelling both provenance fields as a dataset fallback stays
    schema-valid at best: only the 4.1.4 root cause is reported (D1)."""
    r = _conformant_l0_report(tmp_path)
    r["results"]["energy_per_token_mj"] = round(
        r["results"]["energy_per_token_mj"] / 10.0, 3)
    r["results"]["vs_fp16_energy_pct"] = round(
        (r["results"]["energy_per_token_mj"]
         / r["results"]["fp16_energy_per_token_mj"] - 1.0) * 100.0, 1)
    r["results"]["basis"] = "interpolated"
    r["measurement_source"] = "ecocompute-dataset (no local GPU)"
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert verdict == "schema-valid", viol
    assert len(viol) == 1, viol
    joined = "\n".join(viol)
    assert "§4.1.4]" in joined and "protocol conformance requires" in joined, joined
    assert not any("4.7.5" in v or "4.7.6" in v or "4.7.7" in v
                   or "4.2.1" in v for v in viol), viol


def test_measured_report_requires_the_total_for_the_chain():
    r = load("conformant-v1.1.json")
    r["results"]["total_energy_joules"] = None
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    assert any("§4.7.7]" in v and "total_energy_joules" in v for v in viol), viol


def test_measured_report_requires_tokens_for_the_chain():
    r = load("conformant-v1.1.json")
    del r["results"]["tokens_generated"]
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    assert any("§4.7.7]" in v and "tokens_generated" in v for v in viol), viol


def test_sidecar_achieved_rate_must_match_the_declared_rate(tmp_path):
    """A 1 Hz sidecar behind a declared 10 Hz window: digest, window and
    integral are all internally consistent, so only the timestamps reveal
    that the measurement was not sampled at the declared rate."""
    rows = [(float(i), 1.5) for i in range(7)]  # 6 intervals over 6 s = 1 Hz
    r = _conformant_l0_report(tmp_path, rows=rows)
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert verdict == "schema-valid", viol
    joined = "\n".join(viol)
    assert "§4.1.2]" in joined and "below the 10 Hz minimum" in joined, joined
    # nothing else is wrong with this report
    assert not any("4.7.5" in v or "4.7.6" in v or "4.7.7" in v for v in viol), viol
    # dataset-eligible inherits the core violation
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "dataset-eligible", report_dir=tmp_path)
    assert verdict == "schema-valid", viol
    assert any("§4.1.2]" in v for v in viol), viol


def test_achieved_rate_below_a_higher_declared_rate_is_flagged(tmp_path):
    """10 Hz of actual samples behind a declared 20 Hz window: above the
    10 Hz floor, so only the declared-vs-achieved comparison catches it."""
    r = _conformant_l0_report(tmp_path)  # 10 Hz timestamps
    r["measurement"]["sample_rate_hz"] = 20
    r["power_trace"]["sample_rate_hz"] = 20
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert verdict == "schema-valid", viol
    assert any("§4.1.2]" in v and "declares 20" in v for v in viol), viol


def test_a_tampered_window_of_constant_timestamps_is_flagged(tmp_path):
    rows = [(1.0, 1.5)] * 5  # span 0: no rate is derivable
    r = _conformant_l0_report(tmp_path, rows=rows)
    r["results"]["total_energy_joules"] = 0.0  # 7.7 chain: 0 is not positive
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert any("§4.1.2]" in v and "do not advance" in v for v in viol), viol


# Schema 1.3-r10 hardening: the per-token headline can no longer be null on a
# measured report (the chain's first edge), and 4.6.2's enforced cooldown must
# be recorded per arm - present, numeric, and converged (false is a graded
# failure, absent is not a pass). Fractional rates are schema-valid now, but
# the 10 Hz floor still grades them.

def test_measured_null_headline_is_a_violation():
    r = load("conformant-v1.1.json")
    r["results"]["energy_per_token_mj"] = None
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    assert any("§4.7.7]" in v and "energy_per_token_mj is None" in v
               for v in viol), viol


def test_randomized_measured_requires_cooldown_records():
    r = load("conformant-v1.1.json")
    del r["thermal"]["cooldown_converged"]
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    assert any("§4.6.2]" in v and "cooldown_converged not recorded" in v
               for v in viol), viol

    r = load("conformant-v1.1.json")
    r["thermal"]["cooldown_converged"] = False
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    assert any("§4.6.2]" in v and "cooldown_converged is false" in v
               for v in viol), viol

    r = load("conformant-v1.1.json")
    del r["thermal"]["cooldown_s"]
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    assert any("§4.6.2]" in v and "cooldown_s not recorded" in v
               for v in viol), viol


def test_randomized_measured_cooldown_null_is_honest_when_disclosed():
    """cooldown_s: 0 + cooldown_converged: null is the schema's "no enforced
    wait ran" state (idle-reference probe failed / cooldown disabled). It is
    not a timeout - false is - and, disclosed in the note, not a violation."""
    r = load("conformant-v1.1.json")
    r["thermal"]["cooldown_s"] = 0.0
    r["thermal"]["cooldown_converged"] = None
    r["thermal"]["note"] = (
        "Arm order: randomized (seed 7): NF4 first, then the FP16 baseline. "
        "Protocol 4.6.2: no enforced inter-arm cooldown wait ran (no idle "
        "reference could be sampled before the session; cooldown_s: 0, "
        "cooldown_converged: null; 4.6.2's cooldown MUST is a disclosed "
        "deviation of this run).")
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol

    # ... but null must not silently replace the record: without a note that
    # discloses the missing cooldown it is a violation.
    r["thermal"]["note"] = ("Arm order: randomized (seed 7): NF4 first, then "
                            "the FP16 baseline.")
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    assert any("§4.6.2]" in v and "does not disclose" in v for v in viol), viol

    # null with a positive wait is self-contradictory: a wait ran, so its
    # outcome is true or false, not "no wait ran".
    r["thermal"]["note"] = "randomized (seed 7); cooldown not enforced"
    r["thermal"]["cooldown_s"] = 12.0
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    assert any("§4.6.2]" in v and "cooldown_converged is null but cooldown_s is 12.0" in v
               for v in viol), viol


def test_randomized_measured_requires_the_seed_note():
    """4.6.2 randomization is replayable only when the seed and the order it
    produced travel with the report; deleting the note must not pass."""
    r = load("conformant-v1.1.json")
    r["thermal"]["note"] = ""
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    assert any("§4.6.2]" in v and "session note (seed/sequence)" in v
               for v in viol), viol


def test_baseline_cooldown_failure_is_graded_when_present():
    """thermal.cooldown_* describe the primary arm; the baseline arm's
    cooldown is optional in the schema but graded when recorded."""
    r = load("conformant-v1.1.json")
    r["results"]["fp16_cooldown_s"] = 240.0
    r["results"]["fp16_cooldown_converged"] = False
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    assert any("§4.6.2]" in v and "fp16_cooldown_converged is false" in v
               for v in viol), viol

    r["results"]["fp16_cooldown_converged"] = True
    r["results"]["fp16_cooldown_s"] = -5
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    assert any("§4.6.2]" in v and "fp16_cooldown_s is -5" in v
               for v in viol), viol

    # "no enforced wait ran" on the baseline arm travels as null and is not
    # mistaken for a timed-out cooldown.
    r["results"]["fp16_cooldown_s"] = 0.0
    r["results"]["fp16_cooldown_converged"] = None
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol


def test_fractional_rate_below_the_floor_is_a_protocol_violation():
    """Schema 1.3-r10 accepts fractional achieved rates (9.4-9.9 are real
    values), but 4.1.2's floor still grades them: the honest record must not
    become a passing one, and must not be mislabelled schema-invalid either
    (the old integer type turned 9.4 into a schema failure)."""
    for rate in (9.6, 9.4, 5.0, 5):
        r = load("conformant-v1.1.json")
        r["measurement"]["sample_rate_hz"] = rate
        verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
        assert verdict == "schema-valid", viol
        assert any("§4.1.2]" in v and f"{rate!r}, below the 10 Hz minimum" in v
                   for v in viol), viol


# --- stream=whole_run is a provenance label, not an exemption ---------------

def test_whole_run_stream_cannot_switch_off_the_rate_check(tmp_path):
    """Relabelling a sidecar as whole_run must not skip 4.1.2: a 1 Hz trace
    stays a 1 Hz trace whatever its stream says."""
    rows = [(float(i), 1.5) for i in range(7)]  # 6 intervals over 6 s = 1 Hz
    r = _conformant_l0_report(tmp_path, rows=rows)
    fe = r["power_trace"]["files"][0]
    fe["stream"] = "whole_run"
    fe.pop("sample_window")
    fe.pop("integral")
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert verdict == "schema-valid", viol
    joined = "\n".join(viol)
    assert "§4.1.2]" in joined and "below the 10 Hz minimum" in joined, joined
    assert not any("4.7.5" in v for v in viol), viol


def test_digestless_whole_run_sidecar_on_disk_is_still_rate_checked(tmp_path):
    """A pre-L0 (no digest) whole_run entry whose CSV sits next to the report
    is still parsed and graded: no digest must not mean no check."""
    rows = [(float(i), 1.5) for i in range(7)]
    r = _conformant_l0_report(tmp_path, rows=rows)
    fe = r["power_trace"]["files"][0]
    for key in ("sha256", "bytes", "sample_window", "integral"):
        fe.pop(key, None)
    fe["stream"] = "whole_run"
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    joined = "\n".join(viol)
    assert "§4.1.2]" in joined and "below the 10 Hz minimum" in joined, joined
    assert not any("4.7.5" in v for v in viol), viol


def test_whole_run_integral_is_still_linked_to_the_headline(tmp_path):
    r = _conformant_l0_report(tmp_path)
    r["power_trace"]["files"][0]["stream"] = "whole_run"
    r["results"]["total_energy_joules"] = 1724.855  # headline drifted
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert any("§4.7.7]" in v for v in viol), viol


def test_whole_run_relabel_is_not_a_verifiable_l0_target(tmp_path):
    """Schema 1.4 (r12): relabelling the primary measure-window sidecar as
    whole_run used to switch off both the integral/headline link and the
    achieved-rate check while keeping the report conformant. A whole-run
    entry is not an L0 target: the report must name a full-L0 measure_window
    sidecar for every required arm, so this is schema-valid, not conformant."""
    r = _conformant_l0_report(tmp_path)
    r["power_trace"]["files"][0]["stream"] = "whole_run"
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert verdict == "schema-valid", viol
    joined = "\n".join(viol)
    assert "§4.7.2]" in joined and "no verifiable L0 measure-window" in joined
    assert "'primary'" in joined, joined


def test_whole_run_integral_without_a_window_is_rederived_over_the_file(tmp_path):
    r = _conformant_l0_report(tmp_path)
    fe = r["power_trace"]["files"][0]
    fe["stream"] = "whole_run"
    fe.pop("sample_window")
    fe["integral"]["value"] = 4.6  # falsified; file integrates to 0.45
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=tmp_path)
    assert any("§4.7.6]" in v and "0.450000" in v for v in viol), viol


# --- dataset-eligible requires the sidecars to be present -------------------

def test_dataset_eligible_requires_sidecars_next_to_the_report(tmp_path):
    r = _conformant_l0_report(tmp_path)
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "dataset-eligible", report_dir=tmp_path)
    assert verdict == "dataset-eligible", viol

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    # a digest-carrying entry whose CSV is missing already breaks 4.7.5 in core
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "dataset-eligible", report_dir=elsewhere)
    assert verdict == "schema-valid", viol
    assert any("§4.7.5]" in v and "not found" in v for v in viol), viol
    assert any("not present next to the report"
               for v in validate.check_dataset_eligible(r, elsewhere))

    # schema 1.4 (r12): a digest-less (pre-L0) whole_run entry is not a
    # verifiable dataset sidecar at all — core rejects the missing L0 target,
    # and dataset-eligible reports both the absent file and the missing L0
    # target.
    nod = json.loads(json.dumps(r))
    fe = nod["power_trace"]["files"][0]
    for key in ("sha256", "bytes", "sample_window", "integral"):
        fe.pop(key, None)
    fe["stream"] = "whole_run"
    verdict, viol, _ = validate.validate_report(
        nod, SCHEMA, "dataset-eligible", report_dir=elsewhere)
    assert verdict == "schema-valid", viol
    assert any("no verifiable L0 measure-window sidecar for role 'primary'"
               in v for v in viol), viol
    # dataset-eligible itself also rejects the digest-less whole_run entry
    ds = "\n".join(v.text for v in validate.check_dataset_eligible(nod, elsewhere))
    assert "not present next to the report" in ds, ds
    assert "no verifiable L0 measure-window sidecar for role 'primary'" in ds, ds

    # a dict-only caller cannot verify presence, and gets unverified rather
    # than a pass
    verdict, viol, _ = validate.validate_report(nod, SCHEMA, "dataset-eligible")
    assert verdict == "schema-valid", viol
    ds_nodir = "\n".join(v.text for v in validate.check_dataset_eligible(nod))
    assert "cannot be verified without the report directory" in ds_nodir
    assert "no verifiable L0 measure-window sidecar" in ds_nodir


def test_dataset_eligible_rejects_an_escaping_sidecar_reference(tmp_path):
    r = _conformant_l0_report(tmp_path)
    r["power_trace"]["files"][0]["file"] = "../outside.csv"
    viol = validate.check_dataset_eligible(r, tmp_path)
    assert any("escapes the report directory" in v.text for v in viol)
    verdict, viol_core, _ = validate.validate_report(
        r, SCHEMA, "dataset-eligible", report_dir=tmp_path)
    assert verdict == "schema-valid", viol_core
    assert any("escape" in v for v in viol_core), viol_core


def test_dataset_eligible_cli_requires_the_sidecars_next_to_the_report(tmp_path):
    import subprocess
    ok = subprocess.run(
        [sys.executable, str(REPO / "tools" / "validate.py"),
         "--profile", "dataset-eligible", str(FIX / "conformant-v1.1.json")],
        capture_output=True, text=True)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    copied = tmp_path / "energy.json"
    copied.write_text((FIX / "conformant-v1.1.json").read_text())
    bad = subprocess.run(
        [sys.executable, str(REPO / "tools" / "validate.py"),
         "--profile", "dataset-eligible", str(copied)],
        capture_output=True, text=True)
    assert bad.returncode == 1, bad.stdout + bad.stderr
    # core 4.7.5 flags the missing files first; dataset eligibility would
    # also reject them as not present next to the report
    out = bad.stdout + bad.stderr
    assert "§4.7.5]" in out and "not found" in out, out


# --- the validator must work with no jsonschema installed -------------------

def test_validator_falls_back_to_the_builtin_checker_without_jsonschema(monkeypatch):
    monkeypatch.setattr(validate, "jsonschema", None)
    verdict, viol, _ = validate.validate_report(
        load("conformant-v1.1.json"), SCHEMA, "v1.1-core", report_dir=FIX)
    assert verdict == "protocol-conformant", viol

    bad = load("conformant-v1.1.json")
    bad["power_trace"]["files"][0]["sha256"] = "not-a-digest"
    verdict, viol, _ = validate.validate_report(bad, SCHEMA, "v1.1-core")
    assert verdict == "schema-invalid"
    assert any("pattern" in v for v in viol), viol

    bad2 = load("conformant-v1.1.json")
    bad2["provenance"] = {"code_commit": ""}
    verdict, viol, _ = validate.validate_report(bad2, SCHEMA, "v1.1-core")
    assert verdict == "schema-invalid"
    assert any("minLength" in v for v in viol), viol

    bad3 = load("conformant-v1.1.json")
    del bad3["software"]
    verdict, viol, _ = validate.validate_report(bad3, SCHEMA, "v1.1-core")
    assert verdict == "schema-invalid"
    assert any("software" in v for v in viol), viol

    # unknown assertion keywords are refused, never waved through
    errs = validate._builtin_schema_errors({}, {"oneOf": [{"type": "object"}]})
    assert any("does not support schema keyword" in e for e in errs), errs


def test_standalone_validator_cli_runs_without_site_packages(tmp_path):
    """`python -S tools/validate.py` has no jsonschema at all; the CLI must
    still grade reports with the built-in checker."""
    import os
    import subprocess
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    ok = subprocess.run(
        [sys.executable, "-S", str(REPO / "tools" / "validate.py"),
         str(FIX / "conformant-v1.1.json")],
        capture_output=True, text=True, env=env)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "protocol-conformant" in (ok.stdout + ok.stderr)

    bad = json.loads((FIX / "conformant-v1.1.json").read_text())
    bad["power_trace"]["files"][0]["sha256"] = "XYZ"
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(bad))
    r = subprocess.run(
        [sys.executable, "-S", str(REPO / "tools" / "validate.py"), str(p)],
        capture_output=True, text=True, env=env)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "pattern" in (r.stdout + r.stderr)


# --- schema 1.4 (r12): full-L0 targets, dataset verifiability, weak checks ---

def _codes(viol):
    return "\n".join(viol)


def test_measured_report_without_power_trace_block_stays_conformant():
    r = load("conformant-v1.1.json")
    del r["power_trace"]
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol


def test_fp16_single_arm_needs_only_the_primary_l0_target():
    r = _l0_report({})
    r["workload"]["precision"] = "FP16"
    r["power_trace"]["files"] = [r["power_trace"]["files"][0]]
    r["power_trace"]["files"][0]["precision"] = "FP16"
    for key in ("fp16_energy_per_token_mj", "vs_fp16_energy_pct"):
        r["results"].pop(key, None)
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol


def test_measured_l0_target_rejects_missing_stream_or_wrong_stream():
    # stream renamed: the headline link + rate check no longer identify the
    # primary file, so there is no verifiable L0 target for the primary arm
    r = _l0_report({})
    r["power_trace"]["files"][0]["stream"] = "whole_run"
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    assert any("no verifiable L0 measure-window sidecar for role 'primary'"
               in v for v in viol), viol

    # stream field deleted outright: same outcome
    r = _l0_report({})
    del r["power_trace"]["files"][0]["stream"]
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    assert any("no verifiable L0 measure-window sidecar for role 'primary'"
               in v for v in viol), viol


def test_measured_l0_target_requires_the_fp16_baseline_entry():
    r = _l0_report({})
    r["power_trace"]["files"] = [r["power_trace"]["files"][0]]
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    assert any("no verifiable L0 measure-window sidecar for role "
               "'fp16_baseline'" in v for v in viol), viol


def test_partial_l0_claim_must_carry_every_l0_field():
    r = _l0_report({})
    fe = r["power_trace"]["files"][0]
    del fe["sha256"]
    del fe["bytes"]
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    joined = _codes(viol)
    assert "4.7.2]" in joined and "must carry sha256" in joined, joined
    assert "must carry bytes" in joined, joined
    assert "no verifiable L0 measure-window sidecar for role 'primary'" in joined


def test_dataset_eligible_requires_complete_l0_entries_not_just_files(tmp_path):
    r = _conformant_l0_report(tmp_path)
    fe = r["power_trace"]["files"][0]
    fe["stream"] = "whole_run"
    fe.pop("sample_window")
    fe.pop("integral")
    viol = validate.check_dataset_eligible(r, tmp_path)
    assert any("no verifiable L0 measure-window sidecar for role 'primary'"
               in v.text for v in viol), [v.text for v in viol]


def test_dataset_eligible_recomputes_sidecar_digest_on_disk(tmp_path):
    r = _conformant_l0_report(tmp_path)
    p = tmp_path / "power_trace_measure.csv"
    raw = p.read_bytes().replace(b"2.0", b"2.1")
    p.write_bytes(raw)
    viol = validate.check_dataset_eligible(r, tmp_path)
    assert any("recomputed sha256" in v.text and "does not match the "
               "declared digest" in v.text for v in viol), [v.text for v in viol]


def test_dataset_eligible_checks_declared_sidecar_byte_count(tmp_path):
    r = _conformant_l0_report(tmp_path)
    # digest still matches the file; only the declared byte count lies
    r["power_trace"]["files"][0]["bytes"] += 1
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "dataset-eligible", report_dir=tmp_path)
    assert verdict != "dataset-eligible", viol
    joined = _codes(viol)
    assert "4.5/4.4.3]" in joined and "bytes on disk" in joined, joined
    assert "declares" in joined, joined


def test_issue_52_consistent_arms_pass_power_throughput_check():
    r = _two_arm_l0_report(write_files=False)
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol


def test_power_over_throughput_must_reproduce_the_per_token_headline():
    r = _two_arm_l0_report(write_files=False)
    r["results"]["avg_power_watts"] = 120.0
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    joined = _codes(viol)
    assert "4.7.9]" in joined and "primary:" in joined, joined
    assert "does not follow from avg_power_watts 120.0" in joined, joined

    r = _two_arm_l0_report(write_files=False)
    r["results"]["fp16_avg_power_watts"] = 96.3
    r["results"]["fp16_throughput_tokens_per_s"] = 20.0
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    joined = _codes(viol)
    assert "4.7.9]" in joined and "FP16 baseline:" in joined, joined
    assert "fp16_throughput_tokens_per_s 20.0" in joined, joined


def test_power_throughput_check_skips_absent_or_non_positive_fields():
    r = _two_arm_l0_report(write_files=False)
    for key in ("avg_power_watts", "throughput_tokens_per_s",
                "fp16_avg_power_watts", "fp16_throughput_tokens_per_s"):
        r["results"].pop(key, None)
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol


def test_power_throughput_check_is_skipped_for_non_measured_reports():
    r = _two_arm_l0_report(write_files=False)
    r["results"]["avg_power_watts"] = 300.0
    r["results"]["basis"] = "interpolated"
    r["measurement_source"] = "ecocompute-dataset (no local GPU)"
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    assert len(viol) == 1 and "§4.1.4]" in viol[0], viol
    assert not any("4.7.9]" in v for v in viol), viol


def test_thermal_peak_must_be_at_least_every_recorded_reading():
    r = load("conformant-v1.1.json")
    r["thermal"]["temperature_peak_c"] = 25.0  # below start 28 and end 61
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    joined = _codes(viol)
    assert "6.5]" in joined and "below thermal.temperature_start_c 28.0" in joined, joined
    assert "below thermal.temperature_end_c 61.0" in joined, joined

    r = load("conformant-v1.1.json")
    r["thermal"]["temperature_peak_c"] = 50.0  # between start and end
    _, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert any("6.5]" in v and "temperature_end_c" in v for v in viol), viol
    assert not any("6.5]" in v and "temperature_start_c" in v for v in viol), viol

    r = load("conformant-v1.1.json")
    r["thermal"]["temperature_steady_c"] = 70.0
    r["thermal"]["steady_state_reached"] = True
    _, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert any("6.5]" in v and "temperature_steady_c 70.0" in v for v in viol), viol


def test_thermal_peak_is_graded_whatever_the_basis_label():
    r = load("conformant-v1.1.json")
    r["thermal"]["basis"] = "unavailable"
    r["thermal"]["temperature_peak_c"] = 10.0
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert any("6.5]" in v and "temperature_peak_c 10.0" in v for v in viol), viol


def test_engine_model_format_cannot_contradict_the_precision_label():
    def fmt_report(precision, engine, fmt):
        r = load("conformant-v1.1.json")
        r["schema_version"] = "ecocompute-energy/1.4"
        r["workload"]["precision"] = precision
        r["engine"] = {"name": engine, "version": "x"}
        if fmt is not None:
            r["engine"]["model_format"] = fmt
        return r

    cases = [
        ("NF4", "transformers", "gguf-q4_k_m"),
        ("NF4", "transformers", "gptq-4bit"),
        ("NF4", "transformers", "awq"),
        ("NF4", "transformers", "fp8"),
        ("NF4", "transformers", "int8"),
        ("NF4", "transformers", "llm_int8"),
        ("INT8", "transformers", "nf4"),
        ("INT8", "transformers", "int4"),
        ("INT8", "transformers", "gguf_q4_0"),
        ("Q4_0", "llama.cpp", "gguf-q4_k_m"),
    ]
    for precision, engine, fmt in cases:
        r = fmt_report(precision, engine, fmt)
        _, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
        joined = _codes(viol)
        assert "3.2]" in joined and "engine.model_format" in joined, (precision, fmt, joined)
        assert "contradicts the workload precision label" in joined, (precision, fmt, joined)

    ok_cases = [
        ("NF4", "transformers", "bitsandbytes-nf4"),
        ("INT8", "transformers", "bitsandbytes-int8"),
        ("INT8", "transformers", "int8"),
        ("Q4_0", "llama.cpp", "gguf-q4_0"),
        ("NF4", "transformers", None),
    ]
    for precision, engine, fmt in ok_cases:
        r = fmt_report(precision, engine, fmt)
        _, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
        assert not any("3.2]" in v and "model_format" in v for v in viol), (
            precision, fmt, [v for v in viol if "3.2]" in v])

    r = fmt_report("FP16", "llama.cpp", "gguf-f16")
    _, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert not any("3.2]" in v and "model_format" in v for v in viol), viol


def test_quality_block_arithmetic_and_provenance_are_graded():
    r = load("conformant-v1.1.json")
    r["quality"]["value"] = 6.5  # exp(mean_nll) is ~5.8004
    _, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert any("5.5]" in v and "does not follow from mean_nll" in v for v in viol), viol

    r = load("conformant-v1.1.json")
    r["quality"]["delta_vs_fp16_pct"] = 10.0
    _, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert any("5.5]" in v and "delta_vs_fp16_pct is 10.0" in v for v in viol), viol

    r = load("conformant-v1.1.json")
    r["quality"]["value"] = 0
    _, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert any("5.5]" in v and "quality.value is 0" in v for v in viol), viol

    r = load("conformant-v1.1.json")
    r["quality"]["mean_nll"] = -0.5
    _, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert any("5.5]" in v and "mean_nll is -0.5" in v for v in viol), viol

    for field in ("tokens_evaluated", "windows", "seq_len"):
        r = load("conformant-v1.1.json")
        r["quality"][field] = 0
        _, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
        assert any("5.5]" in v and f"quality.{field} is 0" in v for v in viol), (field, viol)

    r = load("conformant-v1.1.json")
    del r["quality"]["corpus"]
    _, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert any("5.5]" in v and "quality.corpus missing" in v for v in viol), viol

    for mut, frag in (
        (lambda q: q["corpus"].__setitem__("name", " "), "quality.corpus.name missing"),
        (lambda q: q["corpus"].__setitem__("bytes", 0), "quality.corpus.bytes is 0"),
        (lambda q: q["corpus"].__setitem__("sha256", "AB" * 32),
         "quality.corpus.sha256 must be a 64-char"),
    ):
        r = load("conformant-v1.1.json")
        mut(r["quality"])
        _, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
        assert any("5.5]" in v and frag in v for v in viol), (frag, viol)

    r = load("conformant-v1.1.json")
    del r["quality"]["delta_vs_fp16_pct"]
    _, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert any("5.5]" in v and "must be recorded together" in v for v in viol), viol

    r = load("conformant-v1.1.json")
    del r["quality"]["fp16_value"]
    _, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert any("5.5]" in v and "must be recorded together" in v for v in viol), viol


def test_quality_without_fp16_pair_requires_a_delta_note_unless_fp16():
    r = load("conformant-v1.1.json")
    del r["quality"]["fp16_value"]
    del r["quality"]["delta_vs_fp16_pct"]
    _, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert any("5.5]" in v and "no delta_note" in v for v in viol), viol

    r["quality"]["delta_note"] = "FP16 baseline probe not run"
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol

    r = load("conformant-v1.1.json")
    r["workload"]["precision"] = "FP16"
    r["power_trace"]["files"] = [r["power_trace"]["files"][0]]
    r["power_trace"]["files"][0]["precision"] = "FP16"
    for key in ("fp16_energy_per_token_mj", "vs_fp16_energy_pct"):
        r["results"].pop(key, None)
    del r["quality"]["fp16_value"]
    del r["quality"]["delta_vs_fp16_pct"]
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert not any("5.5]" in v for v in viol), viol


def test_quality_unavailable_must_record_error_and_carry_no_numbers():
    r = load("conformant-v1.1.json")
    r["quality"] = {"metric": "perplexity", "basis": "unavailable",
                    "error": "OutOfMemoryError: CUDA out of memory"}
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol

    r = load("conformant-v1.1.json")
    r["quality"] = {"metric": "perplexity", "basis": "unavailable"}
    _, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert any("5.5]" in v and "without recording error" in v for v in viol), viol

    r = load("conformant-v1.1.json")
    r["quality"] = {"metric": "perplexity", "basis": "unavailable",
                    "error": "OutOfMemoryError", "value": 5.8004}
    _, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert any("5.5]" in v and "carries measured field(s): value" in v
               for v in viol), viol


def test_schema_1_5_reports_are_valid_and_1_4_1_3_stay_valid():
    r = load("conformant-v1.1.json")
    assert r["schema_version"] == "ecocompute-energy/1.5"
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol
    for version in ("ecocompute-energy/1.4", "ecocompute-energy/1.3"):
        old = load("conformant-v1.1.json")
        old["schema_version"] = version
        verdict, viol, _ = validate.validate_report(old, SCHEMA, "v1.1-core")
        assert verdict == "protocol-conformant", (version, viol)


# --- schema 1.5 (r13): dropped_samples, engine, integration, replication ---

def test_dropped_samples_are_required_on_schema_1_5_measured_reports():
    r = load("conformant-v1.1.json")
    del r["results"]["dropped_samples"]
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-invalid", viol
    assert any("dropped_samples" in v for v in viol), viol

    for value in (-1, 1.5, "0", None):
        r = load("conformant-v1.1.json")
        r["results"]["dropped_samples"] = value
        verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
        assert verdict == "schema-invalid", (value, viol)

    # the semantic check is still directly callable and names 4.1.7
    r = load("conformant-v1.1.json")
    del r["results"]["dropped_samples"]
    direct = [validate._fmt(v) for v in validate.check_protocol_v11_core(r)]
    assert any("1.7]" in v and "dropped_samples" in v for v in direct), direct


def test_fp16_dropped_samples_required_only_when_fp16_baseline_is_claimed():
    r = load("conformant-v1.1.json")
    del r["results"]["fp16_dropped_samples"]
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-invalid", viol
    assert any("fp16_dropped_samples" in v for v in viol), viol

    # FP16 single-arm report has no baseline to report drops for
    fp16 = _l0_report({})
    fp16["workload"]["precision"] = "FP16"
    fp16["power_trace"]["files"] = [fp16["power_trace"]["files"][0]]
    fp16["power_trace"]["files"][0]["precision"] = "FP16"
    for key in ("fp16_energy_per_token_mj", "vs_fp16_energy_pct",
                "fp16_dropped_samples"):
        fp16["results"].pop(key, None)
    verdict, viol, _ = validate.validate_report(fp16, SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol


def test_dropped_samples_must_match_the_same_role_measure_window_sidecar():
    r = load("conformant-v1.1.json")
    r["results"]["dropped_samples"] = 2
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    assert any("1.7]" in v and "measure_window" in v and "primary" in v
               for v in viol), viol

    r = load("conformant-v1.1.json")
    r["results"]["fp16_dropped_samples"] = 3
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    assert any("1.7]" in v and "fp16_baseline" in v for v in viol), viol

    r = load("conformant-v1.1.json")
    r["power_trace"]["files"][0]["dropped_samples"] = 4
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    assert any("1.7]" in v and "measure_window" in v and "primary" in v
               for v in viol), viol


def test_whole_run_tracer_dropped_samples_is_never_compared_to_results():
    r = load("conformant-v1.1.json")
    whole = dict(r["power_trace"]["files"][0])
    whole["stream"] = "whole_run"
    whole["dropped_samples"] = 9      # tracer drops, unrelated to the headline
    whole.pop("sample_window", None)
    whole.pop("integral", None)
    r["power_trace"]["files"].append(whole)
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=FIX)
    assert verdict == "protocol-conformant", viol
    assert not any("1.7]" in v for v in viol), viol


def test_legacy_1_4_report_without_dropped_samples_stays_conformant():
    old = load("conformant-v1.1.json")
    old["schema_version"] = "ecocompute-energy/1.4"
    old["results"].pop("dropped_samples", None)
    old["results"].pop("fp16_dropped_samples", None)
    # even a mismatching measure-window descriptor is not graded on 1.4
    old["power_trace"]["files"][0]["dropped_samples"] = 5
    verdict, viol, _ = validate.validate_report(
        old, SCHEMA, "v1.1-core", report_dir=FIX)
    assert verdict == "protocol-conformant", viol


def test_measurement_integration_is_optional_but_checked_when_present():
    r = load("conformant-v1.1.json")
    del r["measurement"]["integration"]
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol

    for field, bad in (("method", "riemann"), ("clock", "wall"),
                       ("edge_policy", "extrapolate")):
        r = load("conformant-v1.1.json")
        r["measurement"]["integration"][field] = bad
        verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
        assert verdict == "schema-invalid", (field, viol)

    r = load("conformant-v1.1.json")
    r["measurement"]["integration"] = "trapezoid"
    direct = [validate._fmt(v) for v in validate.check_protocol_v11_core(r)]
    assert any("4.2]" in v and "integration" in v for v in direct), direct


def test_optional_replication_counts_are_positive_integers():
    for field, value in (("n_sessions", 1), ("n_sessions", 3),
                         ("n_cards", 1), ("n_cards", 2)):
        r = load("conformant-v1.1.json")
        r["results"][field] = value
        verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
        assert verdict == "protocol-conformant", (field, value, viol)

    for field in ("n_sessions", "n_cards"):
        for value in (0, -1, 1.5, "1"):
            r = load("conformant-v1.1.json")
            r["results"][field] = value
            verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
            assert verdict == "schema-invalid", (field, value, viol)


def test_schema_1_5_measured_engine_identity_must_be_explicit():
    r = load("conformant-v1.1.json")
    del r["engine"]
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-invalid", viol
    assert any("engine" in v for v in viol), viol

    for field in ("name", "version", "model_format"):
        r = load("conformant-v1.1.json")
        r["engine"][field] = "   "
        verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
        assert verdict == "schema-valid", (field, viol)
        assert any("5.1]" in v and f"engine.{field}" in v for v in viol), (
            field, viol)


def test_non_reference_engine_is_not_judged_against_transformers_packages():
    r = load("conformant-v1.1.json")
    r["workload"]["precision"] = "Q4_0"
    r["engine"] = {"name": "llama.cpp", "version": "b4325",
                   "model_format": "gguf-q4_0"}
    r["software"]["packages"] = {"llama.cpp": "b4325"}
    r["power_trace"]["files"][0]["precision"] = "Q4_0"
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=FIX)
    assert verdict == "protocol-conformant", viol
    assert not any("software.packages missing" in v for v in viol), viol

    # dataset-eligible still refuses a non-reference engine (engine-relative)
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "dataset-eligible", report_dir=FIX)
    assert verdict == "protocol-conformant", viol
    assert any("engine-relative" in v for v in viol), viol

    # an empty package list on a non-reference engine is still incomplete
    r["software"]["packages"] = {}
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=FIX)
    assert verdict == "schema-valid", viol
    assert any("5.1]" in v and "software.packages missing" in v
               for v in viol), viol


def test_legacy_non_reference_engine_must_still_name_model_format():
    r = load("conformant-v1.1.json")
    r["schema_version"] = "ecocompute-energy/1.4"
    r["workload"]["precision"] = "Q4_0"
    r["engine"] = {"name": "llama.cpp", "version": "b4325"}
    r["software"]["packages"] = {"llama.cpp": "b4325"}
    r["power_trace"]["files"][0]["precision"] = "Q4_0"
    verdict, viol, _ = validate.validate_report(
        r, SCHEMA, "v1.1-core", report_dir=FIX)
    assert verdict == "schema-valid", viol
    assert any("5.1]" in v and "engine.model_format" in v for v in viol), viol


def test_schema_1_0_non_measured_report_keeps_the_version_floor_and_root_cause():
    r = load("conformant-v1.1.json")
    r["schema_version"] = "ecocompute-energy/1.0"
    r["results"]["basis"] = "interpolated"
    r["measurement_source"] = "ecocompute-dataset (no local GPU)"
    verdict, viol, _ = validate.validate_report(r, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", viol
    joined = "\n".join(viol)
    assert "5.2]" in joined and "1.2 or later" in joined, joined
    assert "4.1.4]" in joined, joined
    assert len(viol) == 2, viol


def test_builtin_checker_implements_exclusive_minimum():
    r = load("conformant-v1.1.json")
    r["workload"]["params_b"] = 0
    errs = validate._builtin_schema_errors(r, SCHEMA)
    assert any("exclusiveMinimum" in e for e in errs), errs
    r["workload"]["params_b"] = 0.0001
    assert validate._builtin_schema_errors(r, SCHEMA) == []


def test_dataset_notes_disclaim_level_c_and_replication_counts():
    joined = "\n".join(validate.DATASET_NOTES)
    assert "not Level C" in joined
    assert "future schema" in joined
    assert "DATASET level" in joined
    assert "n >= 3" in joined and ">= 2 physical cards" in joined
