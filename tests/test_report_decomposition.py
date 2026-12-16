"""The FP16 arm keeps power and throughput, so ΔE% can be re-derived.

``vs_fp16_energy_pct`` is a product of two ratios: quantized/FP16 power and
FP16/quantized throughput. Storing only the product made the split
unrecoverable from a single report (the FP16 sidecar carries its own
``results``, but a reader of the primary report could not see it). Schema 1.3
now allows the two optional fields; this module checks they are written, stay
optional for old reports, and reproduce the headline inside its rounding.
"""
import importlib.util
import json
import types
from pathlib import Path

import jsonschema
import pytest

REPO = Path(__file__).resolve().parent.parent
SCHEMA = json.loads((REPO / "schema" / "energy.schema.json").read_text())
FIXTURE = REPO / "tests" / "fixtures" / "conformant-v1.1.json"

_spec = importlib.util.spec_from_file_location("ecc_entrypoint_decomp",
                                               REPO / "entrypoint.py")
ecc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ecc)


def _params(**over):
    fields = ("parameters_file", "output_dir", "model_name", "model", "precision",
              "gpu_arch", "batch_size", "params_b", "tokens", "iterations", "warmup",
              "sample_rate_hz", "context_length", "dry_run", "power_trace")
    ns = types.SimpleNamespace(**{field: None for field in fields})
    for key, value in over.items():
        setattr(ns, key, value)
    return ecc.load_params(ns)


def _arm(power_w, throughput_tok_s, tokens=1000):
    """A measured arm whose energy per token is exactly P / T."""
    return {
        "gpu_name": "Fake GPU",
        "total_energy_joules": power_w * tokens / throughput_tok_s,
        "tokens_generated": tokens,
        "energy_per_token_mj": power_w / throughput_tok_s * 1000.0,
        "avg_power_watts": power_w,
        "throughput_tokens_per_s": throughput_tok_s,
        "dropped_samples": 0,
    }


def _report(quant, fp16):
    return ecc.build_report(_params(gpu_arch="ada", params_b=3.0),
                            measured=quant, ref=None, fp16_measured=fp16)


def _identity_pct(results):
    return ((results["avg_power_watts"] / results["fp16_avg_power_watts"]) /
            (results["throughput_tokens_per_s"] /
             results["fp16_throughput_tokens_per_s"]) - 1.0) * 100.0


def test_fp16_arm_fields_are_written_and_schema_valid():
    report = _report(_arm(120.0, 40.0), _arm(100.0, 50.0))
    results = report["results"]
    assert results["fp16_avg_power_watts"] == 100.0
    assert results["fp16_throughput_tokens_per_s"] == 50.0
    assert results["vs_fp16_energy_pct"] == 50.0
    jsonschema.validate(report, SCHEMA)


@pytest.mark.parametrize("quant_power,quant_tput,fp16_power,fp16_tput", [
    (120.0, 40.0, 100.0, 50.0),   # throughput loss dominates
    (80.0, 60.0, 100.0, 50.0),    # lower power and higher throughput
    (95.0, 49.5, 100.0, 50.0),    # near break-even
    (60.0, 20.0, 100.0, 50.0),    # power win, throughput loss wins overall
])
def test_delta_identity_reproduces_the_headline(quant_power, quant_tput,
                                                fp16_power, fp16_tput):
    report = _report(_arm(quant_power, quant_tput), _arm(fp16_power, fp16_tput))
    results = report["results"]
    assert _identity_pct(results) == pytest.approx(
        results["vs_fp16_energy_pct"], abs=0.06)


def test_fields_absent_when_no_fp16_arm_was_measured():
    report = _report(_arm(120.0, 40.0), None)
    assert "fp16_avg_power_watts" not in report["results"]
    assert "fp16_throughput_tokens_per_s" not in report["results"]
    jsonschema.validate(report, SCHEMA)


def test_pre_existing_report_without_the_fields_still_validates():
    report = json.loads(FIXTURE.read_text())
    report["results"].pop("fp16_avg_power_watts", None)
    report["results"].pop("fp16_throughput_tokens_per_s", None)
    jsonschema.validate(report, SCHEMA)
    assert "fp16_avg_power_watts" not in SCHEMA["properties"]["results"]["required"]
