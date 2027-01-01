"""Tests for the EcoCompute energy MLCube.

They exercise the entrypoint through its real CLI (the same `energy_estimate`
task MLCube invokes) and check that every report validates against the schema
and preserves the measured-vs-derived honesty guarantees.
"""
import importlib.util
import json
import subprocess
import sys
import time
import types
from pathlib import Path

import jsonschema
import pytest

REPO = Path(__file__).resolve().parent.parent
SCHEMA = json.loads((REPO / "schema" / "energy.schema.json").read_text())
ENTRY = REPO / "entrypoint.py"


def _load_entrypoint():
    spec = importlib.util.spec_from_file_location("ecc_entrypoint", ENTRY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ecc = _load_entrypoint()


def run_cli(out_dir, *args):
    """Run `entrypoint.py energy_estimate --dry_run ...` and return the report."""
    cmd = [sys.executable, str(ENTRY), "energy_estimate", "--dry_run",
           "--output_dir", str(out_dir), *args]
    subprocess.run(cmd, cwd=REPO, check=True, capture_output=True, text=True)
    return json.loads((Path(out_dir) / "energy.json").read_text())


# --- shipped examples -------------------------------------------------------

@pytest.mark.parametrize("name", [
    "energy.no-gpu.json",
    "energy.measured.illustrative.json",
])
def test_example_matches_schema(name):
    report = json.loads((REPO / "examples" / name).read_text())
    jsonschema.validate(report, SCHEMA)
    assert report["certified_benchmark_result"] is False


# --- entrypoint / task behaviour -------------------------------------------

def test_default_params_file_is_schema_valid(tmp_path):
    report = run_cli(tmp_path, "--parameters_file",
                     str(REPO / "workspace" / "parameters" / "energy_params.yaml"))
    jsonschema.validate(report, SCHEMA)


def test_cli_flags_flow_into_workload(tmp_path):
    report = run_cli(tmp_path, "--model", "bert-base-uncased",
                     "--batch_size", "32", "--precision", "NF4",
                     "--gpu_arch", "ampere", "--params_b", "7")
    jsonschema.validate(report, SCHEMA)
    assert report["workload"]["model_name"] == "bert-base-uncased"
    assert report["workload"]["batch_size"] == 32


@pytest.mark.parametrize("batch,scenario", [(1, "SingleStream"), (8, "Offline")])
def test_batch_size_selects_scenario(tmp_path, batch, scenario):
    report = run_cli(tmp_path, "--batch_size", str(batch),
                     "--gpu_arch", "blackwell", "--params_b", "3")
    assert report["scenario"] == scenario
    # Offline semantics: the per-sequence token note travels with batch > 1,
    # and a SingleStream report must not carry it (nothing to clarify).
    if batch > 1:
        assert "per sequence" in report["measurement"]["tokens_per_run_note"]
        assert "batch_size" in report["measurement"]["tokens_per_run_note"]
    else:
        assert "tokens_per_run_note" not in report["measurement"]


def test_no_gpu_path_never_claims_a_fresh_measurement(tmp_path):
    report = run_cli(tmp_path, "--gpu_arch", "blackwell", "--params_b", "3")
    assert "no local GPU" in report["measurement_source"]
    assert report["results"]["basis"] != "measured"
    assert "reference estimate" in report["measurement"]["method"]


def test_parameters_file_swap_changes_output(tmp_path):
    report = run_cli(tmp_path, "--parameters_file",
                     str(REPO / "workspace" / "parameters" / "bert_bs32.yaml"))
    jsonschema.validate(report, SCHEMA)
    assert report["workload"]["batch_size"] == 32
    assert report["scenario"] == "Offline"


# --- scope / LoadGen boundary ----------------------------------------------

def test_report_does_not_overclaim_benchmark_certification(tmp_path):
    report = run_cli(tmp_path, "--gpu_arch", "ada", "--params_b", "7")
    note = report["scenario_note"].lower()
    assert "loadgen" in note and "not" in note
    assert report["certified_benchmark_result"] is False
    assert report["follows_mlcommons_energy_reporting_conventions"] is True


# --- NVML robustness (no real GPU needed) ----------------------------------

def test_power_sampler_survives_failing_reads():
    """A card/driver that raises on every power read must not crash the thread."""
    fake = types.ModuleType("pynvml")

    def _boom(_handle):
        raise RuntimeError("NVML_ERROR_NOT_SUPPORTED")

    fake.nvmlDeviceGetPowerUsage = _boom
    sys.modules["pynvml"] = fake
    try:
        sampler = ecc.PowerSampler(handle=object(), hz=50)
        sampler.start()
        time.sleep(0.3)
        sampler.stop()
    finally:
        del sys.modules["pynvml"]
    assert sampler.samples == []
    assert sampler.error is not None
    assert sampler.dropped >= 1


def test_mid_run_sampler_outage_invalidates_the_run_not_just_zero_samples():
    """A card that stops answering mid-window must set an error, not return a
    truncated integral that silently underestimates the run's energy."""
    fake = types.ModuleType("pynvml")
    state = {"reads": 0}

    def _reads(_handle):
        state["reads"] += 1
        if state["reads"] <= 3:
            return 300000
        raise RuntimeError("NVML_ERROR_GPU_IS_LOST")

    fake.nvmlDeviceGetPowerUsage = _reads
    sys.modules["pynvml"] = fake
    try:
        sampler = ecc.PowerSampler(handle=object(), hz=100)  # give_up_after=5
        sampler.start()
        time.sleep(0.6)
        sampler.stop()
    finally:
        del sys.modules["pynvml"]
    assert len(sampler.samples) == 3
    assert sampler.dropped == 5
    assert not sampler.is_alive()
    assert sampler.error is not None
    assert "mid-measurement" in sampler.error
    assert "underestimate" in sampler.error
    assert "after 3 samples" in sampler.error
    assert "GPU_IS_LOST" in sampler.error


def test_tracer_keeps_retrying_through_a_transient_outage():
    """The whole-run tracer is context, not a headline: give_up_after=0 keeps
    sampling across a burst of failed reads and records the gap in `dropped`."""
    fake = types.ModuleType("pynvml")
    state = {"reads": 0}

    def _reads(_handle):
        state["reads"] += 1
        if 2 <= state["reads"] <= 9:
            raise RuntimeError("NVML_ERROR_TIMEOUT")
        return 250000

    fake.nvmlDeviceGetPowerUsage = _reads
    sys.modules["pynvml"] = fake
    try:
        sampler = ecc.PowerSampler(handle=object(), hz=100, give_up_after=0)
        sampler.start()
        time.sleep(0.5)
        sampler.stop()
    finally:
        del sys.modules["pynvml"]
    assert sampler.error is None
    assert sampler.dropped == 8
    assert len(sampler.samples) >= 10       # sampling resumed after the outage
    assert sampler.samples[-1][0] > 0.3     # ... and ran to the stop


def test_measure_failure_falls_back_without_claiming_measured():
    """If on-device measurement fails, the report uses the dataset path, not 'measured'."""
    params = ecc.load_params(_ns(gpu_arch="blackwell", params_b=3))
    ref = ecc.reference_estimate(3.0, "blackwell", "NF4")
    report = ecc.build_report(params, measured=None, ref=ref,
                              measure_error="NVML power telemetry unavailable")
    jsonschema.validate(report, SCHEMA)
    assert report["results"]["basis"] != "measured"
    assert "measurement failed" in report["measurement_source"]
    assert "NVML" in report["results"]["note"]


# --- AMD / ROCm detection (no real GPU needed) -------------------------------

def _fake_rocm_torch(hip, available, name=None):
    fake = types.ModuleType("torch")
    fake.version = types.SimpleNamespace(hip=hip)
    fake.cuda = types.SimpleNamespace(
        is_available=lambda: available,
        get_device_name=lambda _i: name,
    )
    return fake


def test_probe_amd_gpu_name_is_none_without_rocm(monkeypatch):
    """CUDA-only torch (or no torch at all) never reports an AMD device."""
    monkeypatch.setitem(sys.modules, "torch",
                        _fake_rocm_torch(hip=None, available=True,
                                    name="NVIDIA GeForce RTX 4090"))
    assert ecc.probe_amd_gpu_name() is None
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert ecc.probe_amd_gpu_name() is None


def test_probe_amd_gpu_name_reads_the_rocm_device(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch",
                        _fake_rocm_torch(hip="6.1", available=True,
                                    name="AMD Radeon RX 7900 XTX"))
    assert ecc.probe_amd_gpu_name() == "AMD Radeon RX 7900 XTX"


def test_probe_amd_gpu_name_measures_a_hip_nvcc_host(monkeypatch):
    """ROCm-built torch on NVIDIA hardware (hip-nvcc): NVML sees the same card
    torch runs on, so the host is measurable and must not be called AMD."""
    monkeypatch.setitem(sys.modules, "torch",
                        _fake_rocm_torch(hip="6.1", available=True,
                                    name="NVIDIA GeForce RTX 4090"))
    monkeypatch.setattr(ecc, "probe_gpu_name",
                        lambda: "NVIDIA GeForce RTX 4090")
    assert ecc.probe_amd_gpu_name() is None


def test_probe_amd_gpu_name_keeps_fallback_when_names_disagree(monkeypatch):
    """Mixed-vendor host: NVML initialises but may be reading a different card
    than torch runs on - measuring the wrong card is worse than measuring
    nothing, so the conservative AMD fallback stands."""
    monkeypatch.setitem(sys.modules, "torch",
                        _fake_rocm_torch(hip="6.1", available=True,
                                    name="AMD Radeon RX 7900 XTX"))
    monkeypatch.setattr(ecc, "probe_gpu_name", lambda: "NVIDIA A100")
    assert ecc.probe_amd_gpu_name() == "AMD Radeon RX 7900 XTX"


def test_probe_amd_gpu_name_survives_a_broken_torch(monkeypatch):
    """A torch whose CUDA probe raises must not take the run down with it."""
    fake = types.ModuleType("torch")
    fake.version = types.SimpleNamespace(hip="6.1")
    def _boom():
        raise RuntimeError("HIP error")
    fake.cuda = types.SimpleNamespace(is_available=_boom)
    monkeypatch.setitem(sys.modules, "torch", fake)
    assert ecc.probe_amd_gpu_name() is None


def test_amd_gpu_skips_nvml_and_reports_unavailable(tmp_path, monkeypatch):
    """ROCm host: no doomed NVML attempt, no borrowed NVIDIA curve - the report
    says "unavailable", names the card, and omits nvidia_driver."""
    monkeypatch.setattr(ecc, "probe_amd_gpu_name",
                        lambda: "AMD Radeon RX 7900 XTX")
    # ROCm torch reports cuda.is_available() == True; measurement must still be skipped.
    monkeypatch.setattr(ecc, "gpu_available", lambda: True)
    def _no_measure(*a, **k):
        raise AssertionError("NVML measurement must not be attempted on an AMD GPU")
    monkeypatch.setattr(ecc, "measure_once", _no_measure)
    args = _ns(gpu_arch="blackwell", params_b=3,
               output_dir=str(tmp_path), dry_run=False)
    ecc.run(args)
    report = json.loads((tmp_path / "energy.json").read_text())
    jsonschema.validate(report, SCHEMA)
    assert report["results"]["basis"] == "unavailable"
    assert report["results"]["energy_per_token_mj"] is None
    assert report["system_under_test"]["gpu"] == "AMD Radeon RX 7900 XTX"
    assert report["system_under_test"]["gpu_arch"] not in {
        "turing", "ampere", "ada", "blackwell", "hopper", "volta"}
    assert "nvidia_driver" not in report["software"]
    assert "AMD GPU" in report["measurement_source"]
    assert "AMD Radeon RX 7900 XTX" in report["results"]["note"]
    assert "unavailable" in report["results"]["note"]
    # The downgrade must have an exit: the ROCm telemetry issue link and a
    # misdetection invitation for hip-nvcc-style false positives.
    assert "issues/27" in report["results"]["note"]
    assert "misdetection" in report["results"]["note"]


def test_amd_detection_ignores_an_nvidia_gpu_arch_flag(tmp_path, monkeypatch, capsys):
    """--gpu_arch ada on an AMD host must not compare against an NVIDIA curve."""
    monkeypatch.setattr(ecc, "probe_amd_gpu_name",
                        lambda: "AMD Radeon RX 7900 XTX")
    monkeypatch.setattr(ecc, "gpu_available", lambda: True)
    monkeypatch.setattr(ecc, "measure_once",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    args = _ns(gpu_arch="ada", params_b=3,
               output_dir=str(tmp_path), dry_run=False)
    ecc.run(args)
    report = json.loads((tmp_path / "energy.json").read_text())
    jsonschema.validate(report, SCHEMA)
    assert report["system_under_test"]["gpu_arch"] == "amd-rocm"
    assert report["results"]["basis"] == "unavailable"
    err = capsys.readouterr().err
    assert "ignoring gpu_arch=ada" in err


def test_amd_report_validates_like_the_no_gpu_baseline(tmp_path, monkeypatch):
    """The AMD/unavailable report must validate exactly like the existing
    no-GPU derived report: schema-valid, same protocol-violation set."""
    def _violations(path):
        out = subprocess.run(
            [sys.executable, str(REPO / "tools" / "validate.py"), path],
            capture_output=True, text=True)
        assert "schema-valid:        yes" in out.stdout, out.stdout + out.stderr
        return {line.split("]")[0] + "]"
                for line in out.stdout.splitlines() if line.startswith("  - [")}

    monkeypatch.setattr(ecc, "probe_amd_gpu_name",
                        lambda: "AMD Radeon RX 7900 XTX")
    monkeypatch.setattr(ecc, "gpu_available", lambda: True)
    amd_dir = tmp_path / "amd"
    ecc.run(_ns(gpu_arch="blackwell", params_b=3,
                output_dir=str(amd_dir), dry_run=False))
    amd = _violations(str(amd_dir / "energy.json"))

    monkeypatch.setattr(ecc, "probe_amd_gpu_name", lambda: None)
    monkeypatch.setattr(ecc, "gpu_available", lambda: False)
    ref_dir = tmp_path / "ref"
    ecc.run(_ns(gpu_arch="blackwell", params_b=3,
                output_dir=str(ref_dir), dry_run=False))
    assert amd == _violations(str(ref_dir / "energy.json"))


def test_nvidia_run_is_unaffected_by_the_amd_probe(tmp_path, monkeypatch):
    """No AMD device -> the usual no-GPU fallback text, unchanged."""
    monkeypatch.setattr(ecc, "probe_amd_gpu_name", lambda: None)
    args = _ns(gpu_arch="blackwell", params_b=3,
               output_dir=str(tmp_path), dry_run=False)
    ecc.run(args)
    report = json.loads((tmp_path / "energy.json").read_text())
    jsonschema.validate(report, SCHEMA)
    assert "no local GPU" in report["measurement_source"]


# --- website hooks: --share overlay link + --prefetch (no network needed) -----

def _decode_overlay(url):
    import base64
    import urllib.parse
    blob = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["overlay"][0]
    blob += "=" * (-len(blob) % 4)
    return json.loads(base64.urlsafe_b64decode(blob))


def test_share_url_encodes_overlay_point():
    params = ecc.load_params(_ns(gpu_arch="blackwell", params_b=1.1, precision="NF4"))
    ref = ecc.reference_estimate(1.1, "blackwell", "NF4")
    report = ecc.build_report(params, measured=None, ref=ref)
    url = ecc.share_url("https://quantenergy.tech", report)
    assert url and url.startswith("https://quantenergy.tech/?tab=run&overlay=")
    o = _decode_overlay(url)
    assert o["a"] == "blackwell" and o["N"] == 1.1 and o["p"] == "NF4"
    assert o["e"] == report["results"]["vs_fp16_energy_pct"]
    assert o["b"] == report["results"]["basis"]


def test_share_url_is_none_without_delta():
    """FP16 / unavailable runs have no vs_fp16_energy_pct, so no overlay link."""
    params = ecc.load_params(_ns(gpu_arch="blackwell", params_b=3, precision="FP16"))
    ref = ecc.reference_estimate(3.0, "blackwell", "FP16")
    report = ecc.build_report(params, measured=None, ref=ref)
    report["results"]["vs_fp16_energy_pct"] = None
    assert ecc.share_url("https://quantenergy.tech", report) is None


def test_share_flag_writes_link_file(tmp_path):
    run_cli(tmp_path, "--gpu_arch", "blackwell", "--params_b", "1.1",
            "--precision", "NF4", "--share")
    link = (tmp_path / "share_url.txt").read_text().strip()
    assert link.startswith("https://quantenergy.tech/?tab=run&overlay=")
    report = json.loads((tmp_path / "energy.json").read_text())
    assert report["share_url"] == link


def test_prefetch_is_offline_safe():
    """A dead endpoint must return None quickly and never raise."""
    out = ecc.prefetch_prediction("http://127.0.0.1:9", 1.1, "blackwell", "NF4", 1,
                                  timeout=0.5)
    assert out is None


class _FakeUrlResponse:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self._body


def _fake_site_estimate(monkeypatch, payload):
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=6.0: _FakeUrlResponse(payload))
    return ecc.prefetch_prediction(
        "https://estimator.invalid", 1.1, "blackwell", "NF4", 1)


def test_prefetch_warns_that_legacy_site_prediction_is_not_comparable(
        monkeypatch, capsys):
    data = _fake_site_estimate(monkeypatch, {
        "delta_pct": 12.3, "basis": "interpolated",
        "window_class": "legacy-generation-window"})
    captured = capsys.readouterr()
    assert data["window_class"] == "legacy-generation-window"
    assert "window_class: legacy-generation-window" in captured.out
    assert "site prediction is legacy generation-window" in captured.err
    assert "not directly comparable with this container's decode-only" in captured.err


def test_prefetch_reports_missing_window_class_as_unknown(monkeypatch, capsys):
    _fake_site_estimate(monkeypatch, {"delta_pct": 4.0, "basis": "interpolated"})
    captured = capsys.readouterr()
    assert "window_class: unknown" in captured.out
    assert "comparability with this container's decode-only" in captured.err


def test_prefetch_same_window_class_prints_no_comparability_warning(
        monkeypatch, capsys):
    _fake_site_estimate(monkeypatch, {
        "delta_pct": 4.0, "basis": "interpolated",
        "window_class": "decode-only"})
    captured = capsys.readouterr()
    assert "window_class: decode-only" in captured.out
    assert "warning:" not in captured.err


# --- power-trace sidecars (schema 1.3) ----------------------------------------

def test_power_trace_flag_flows_into_params():
    assert ecc.load_params(_ns(power_trace=True))["power_trace"] is True
    assert ecc.load_params(_ns())["power_trace"] is False


def test_power_trace_block_is_absent_without_a_measurement(tmp_path):
    """The no-GPU reference path measures nothing, so there is nothing to trace."""
    report = run_cli(tmp_path, "--gpu_arch", "blackwell", "--params_b", "3",
                     "--power_trace")
    jsonschema.validate(report, SCHEMA)
    assert "power_trace" not in report


def test_write_power_trace_csv_format(tmp_path):
    p = tmp_path / "power_trace.csv"
    ecc.write_power_trace_csv(str(p), [(0.0, 71.2), (0.1, 289.9), (0.2, 291.3)])
    lines = p.read_text().strip().splitlines()
    assert lines[0] == "t_s,power_w"
    assert lines[1] == "0.000,71.200"
    assert lines[2] == "0.100,289.900"


def test_verify_sidecar_block_recomputes_from_disk_bytes(tmp_path):
    """L0: digest/window/integral must match the CSV *on disk*, not the
    in-memory floats — otherwise a third party re-deriving from the file
    would get different numbers."""
    p = tmp_path / "power_trace.csv"
    # deliberately more precision than %.3f keeps: the on-disk values are
    # what the block must agree with
    ecc.write_power_trace_csv(str(p), [
        (0.000000, 100.00049),
        (0.123456, 289.98765),
        (0.250010, 291.33333),
        (0.400000, 88.12345),
    ])
    block = ecc.verify_sidecar_block(str(p),
                                     {"measure_start_s": 0.123, "measure_end_s": 0.25})
    # digest = sha256 of exactly the file a third party downloads
    import hashlib
    assert block["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
    # window: the %.3f-rounded timestamps 0.123 and 0.250 bound the slice
    assert block["sample_window"] == {"first_sample": 1, "last_sample": 2}
    # integral over the on-disk values (289.988, 291.333), trapezoid with dt=0.127
    # (same expression and operand order as PowerSampler.energy_joules)
    expected = (289.988 + 291.333) / 2.0 * (0.250 - 0.123)
    assert block["integral"]["value"] == round(expected, 6)
    assert block["integral"]["unit"] == "joules"


def test_verify_sidecar_block_is_a_third_party_recomputation(tmp_path):
    """Simulate an independent reader: parse the CSV with no knowledge of the
    in-memory samples and reproduce window + integral bit-for-bit."""
    p = tmp_path / "power_trace.csv"
    raw = [(i / 10.0, 80.0 + 5.0 * i) for i in range(25)]  # 0.0 .. 2.4 s
    ecc.write_power_trace_csv(str(p), raw)
    phases = {"measure_start_s": 0.55, "measure_end_s": 1.9,
              "trace_start_s": 0.0, "trace_end_s": 2.4}
    block = ecc.verify_sidecar_block(str(p), phases)
    # independent re-derivation from the file
    rows = [ln.split(",") for ln in p.read_text().strip().splitlines()[1:]]
    ts = [float(a) for a, _ in rows]
    ws = [float(b) for _, b in rows]
    idx = [i for i, t in enumerate(ts) if phases["measure_start_s"] <= t <= phases["measure_end_s"]]
    assert block["sample_window"]["first_sample"] == idx[0]
    assert block["sample_window"]["last_sample"] == idx[-1]
    value = sum((ws[i] + ws[i + 1]) / 2.0 * (ts[i + 1] - ts[i])
                for i in range(idx[0], idx[-1]))
    assert block["integral"]["value"] == round(value, 6)
    assert "trapezoid" in block["integral"]["rule"]


def test_verify_sidecar_block_edges(tmp_path):
    p = tmp_path / "power_trace.csv"
    ecc.write_power_trace_csv(str(p), [(0.0, 71.2), (0.1, 289.9)])
    # no measurement markers -> digest only, no window/integral claims
    b = ecc.verify_sidecar_block(str(p), {})
    assert set(b) == {"sha256", "bytes"}
    # window holds fewer than two samples -> still no integral claim
    b = ecc.verify_sidecar_block(str(p), {"measure_start_s": 0.05,
                                          "measure_end_s": 0.06})
    assert set(b) == {"sha256", "bytes"}


def test_power_trace_block_with_l0_fields_is_schema_valid(tmp_path):
    """A power_trace block carrying the L0 verifiability fields validates."""
    p = tmp_path / "power_trace_measure.csv"
    ecc.write_power_trace_csv(str(p), [(i / 10.0, 100.0 + i) for i in range(12)])
    l0 = ecc.verify_sidecar_block(str(p), full_window=True)
    entry = {"role": "primary", "precision": "NF4", "file": "power_trace_measure.csv",
             "stream": "measure_window", "samples": 12, "dropped_samples": 0}
    entry.update(l0)
    assert "sha256" in entry and "sample_window" in entry and "integral" in entry
    assert entry["sample_window"] == {"first_sample": 0, "last_sample": 11}
    block = ecc.build_power_trace_block([entry], 10)
    params = ecc.load_params(_ns(gpu_arch="ada", params_b=1.1, precision="NF4"))
    report = ecc.build_report(params, measured=_measured(), ref=None)
    report["power_trace"] = block
    jsonschema.validate(report, SCHEMA)
    assert ecc._check_against_schema(report, SCHEMA) == []


def test_measure_window_sidecar_rederives_the_headline_bit_for_bit(tmp_path):
    """L0 correction (11-17): the integral must verify the number the report
    actually headlines. The dedicated sampler's own samples are dumped to a
    stream=measure_window CSV, and because timestamps are captured already
    quantized to the %.3f the CSV writes, in-memory and on-disk integrals
    are the *same* computation — not merely close."""
    fake = types.ModuleType("pynvml")
    fake.nvmlDeviceGetPowerUsage = lambda _h: 250_000
    sys.modules["pynvml"] = fake
    try:
        s = ecc.PowerSampler(handle=object(), hz=10)
    finally:
        del sys.modules["pynvml"]
    s.samples = [(0.000, 100.0), (0.123, 289.987), (0.250, 291.333), (0.400, 88.123)]
    j = s.energy_joules()
    p = tmp_path / "power_trace_measure.csv"
    ecc.write_power_trace_csv(str(p), s.samples)
    block = ecc.verify_sidecar_block(str(p), full_window=True)
    assert block["sample_window"] == {"first_sample": 0, "last_sample": 3}
    assert block["integral"]["value"] == round(j, 6)
    assert "same integration that produced total_energy_joules" in block["integral"]["note"]
    # independent reader: integrate the file, no knowledge of the sampler
    rows = [ln.split(",") for ln in p.read_text().strip().splitlines()[1:]]
    ts = [float(a) for a, _ in rows]
    ws = [float(b) for _, b in rows]
    disk = 0.0
    for i in range(len(ts) - 1):
        disk += (ws[i] + ws[i + 1]) / 2.0 * (ts[i + 1] - ts[i])
    assert disk == j  # bit-for-bit, not pytest.approx
    assert round(disk, 3) == round(j, 3)


def test_whole_run_sidecar_makes_no_integral_claim(tmp_path):
    """The whole-run trace is a second, unsynchronized 10 Hz stream: it gets a
    digest (integrity of the context file) but never a window/integral claim
    that a reader could mistake for the headline."""
    p = tmp_path / "power_trace.csv"
    ecc.write_power_trace_csv(str(p), [(i / 10.0, 80.0 + i) for i in range(25)])
    phases = {"measure_start_s": 0.55, "measure_end_s": 1.9}
    block = ecc.verify_sidecar_block(str(p), phases)
    assert set(block) >= {"sha256"}  # digest present
    assert "not the source of the reported energy" in block["integral"]["note"]


def test_power_sampler_quantizes_timestamps_to_csv_resolution():
    """run() rounds t to 3 decimals at capture, so what energy_joules()
    integrates and what %.3f writes to the CSV are identical floats."""
    fake = types.ModuleType("pynvml")
    fake.nvmlDeviceGetPowerUsage = lambda _h: 250_123  # 250.123 W
    sys.modules["pynvml"] = fake
    try:
        s = ecc.PowerSampler(handle=object(), hz=100)
        s.start()
        time.sleep(0.15)
        s.stop()
        assert len(s.samples) >= 2
        for t, w in s.samples:
            assert t == round(t, 3)          # exactly what %.3f writes back
            assert w * 1000 == int(w * 1000)  # milliwatt-quantized watts
    finally:
        del sys.modules["pynvml"]


def test_power_trace_block_is_schema_valid_and_pins_the_window():
    files = [
        {"role": "primary", "precision": "NF4", "file": "power_trace.csv",
         "samples": 4, "dropped_samples": 0,
         "phases": {"trace_start_s": 0.0, "load_start_s": 0.01, "model_ready_s": 9.8,
                    "warmup_end_s": 12.4, "measure_start_s": 12.5,
                    "measure_end_s": 51.9, "trace_end_s": 51.91}},
        {"role": "fp16_baseline", "precision": "FP16", "file": "power_trace_fp16.csv",
         "samples": 4, "dropped_samples": 0,
         "phases": {"trace_start_s": 0.0, "load_start_s": 0.01, "model_ready_s": 21.3,
                    "warmup_end_s": 24.9, "measure_start_s": 25.0,
                    "measure_end_s": 62.1, "trace_end_s": 62.11}},
    ]
    block = ecc.build_power_trace_block(files, 10)
    params = ecc.load_params(_ns(gpu_arch="ada", params_b=1.1, precision="NF4"))
    report = ecc.build_report(params, measured=_measured(), ref=None)
    report["power_trace"] = block
    jsonschema.validate(report, SCHEMA)
    # the block must state what the reported figure integrates AND that the
    # sidecar lets a reader re-cut the window without re-running
    note = block["window_note"]
    assert "measure_start_s" in note and "measure_end_s" in note
    assert "re-cut" in note
    ph = block["files"][0]["phases"]
    assert ph["load_start_s"] < ph["measure_start_s"] < ph["measure_end_s"] < ph["trace_end_s"]
    # the builtin fallback checker (no jsonschema in the image) agrees
    errors = ecc._check_against_schema(report, SCHEMA)
    assert errors == []


def test_power_sampler_deadline_pacing_absorbs_read_time():
    """§4.1.2 grades the ACHIEVED rate. A 20 ms read at a 50 ms period must
    still deliver ~20 Hz: deadline-based pacing folds the read into the
    remaining wait. Sleep-after-read charges every tick the read (14.3 Hz
    here) — the old behaviour that made a "10 Hz" loop deliver 8.6-8.9 Hz on
    a real A800 host (issue #52 bundle)."""
    fake = types.ModuleType("pynvml")

    def _slow_read(_h):
        time.sleep(0.02)
        return 200_000

    fake.nvmlDeviceGetPowerUsage = _slow_read
    sys.modules["pynvml"] = fake
    try:
        s = ecc.PowerSampler(handle=object(), hz=20)
        s.start()
        time.sleep(1.0)
        s.stop()
    finally:
        del sys.modules["pynvml"]
    achieved = ecc._achieved_sample_rate_hz(s.samples)
    assert achieved is not None and achieved >= 17.0, (
        "achieved %.1f Hz: read time is being charged to the period" % achieved)


def test_achieved_rate_helper_reads_the_sampler_timestamps():
    rows = [(0.0, 1.0), (0.1, 2.0), (0.2, 1.5), (0.3, 1.0)]
    assert ecc._achieved_sample_rate_hz(rows) == 10.0
    assert ecc._achieved_sample_rate_hz(rows[:3]) == 10.0
    assert ecc._achieved_sample_rate_hz(rows[:1]) is None
    assert ecc._achieved_sample_rate_hz([(0.1, 1.0), (0.1, 2.0)]) is None


def test_report_declares_the_achieved_not_requested_rate():
    """4.1.2: the report MUST record the achieved rate. Two arms at 13.4 /
    13.2 Hz declare 13.2 (the lower arm) — never the requested 10 — and the
    value is not rounded to an integer: 9.6 stays 9.6, so a sub-floor run
    cannot launder itself up to 10 (schema 1.3-r10)."""
    params = ecc.load_params(_ns(gpu_arch="ada", params_b=3, precision="NF4"))
    report = ecc.build_report(
        params, measured=_measured(sample_rate_achieved_hz=13.4), ref=None,
        fp16_measured=_measured(energy_per_token_mj=30.0,
                                sample_rate_achieved_hz=13.2))
    jsonschema.validate(report, SCHEMA)
    assert report["measurement"]["sample_rate_hz"] == 13.2
    slow = ecc.build_report(
        params, measured=_measured(sample_rate_achieved_hz=9.6), ref=None,
        fp16_measured=_measured(energy_per_token_mj=30.0,
                                sample_rate_achieved_hz=9.8))
    jsonschema.validate(slow, SCHEMA)  # fractional: schema-valid, nonconformant
    assert slow["measurement"]["sample_rate_hz"] == 9.6


def test_power_sampler_exposes_a_trace_clock_for_phase_markers():
    """elapsed() gives phase markers a common clock with the sample timestamps."""
    fake = types.ModuleType("pynvml")
    fake.nvmlDeviceGetPowerUsage = lambda _h: 250_000  # 250 W, in milliwatts
    sys.modules["pynvml"] = fake
    try:
        s = ecc.PowerSampler(handle=object(), hz=100)
        s.start()
        time.sleep(0.05)
        mid = s.elapsed()
        s.stop()
        end = s.elapsed()
    finally:
        del sys.modules["pynvml"]
    assert 0.0 < mid <= end < 0.5
    assert s.samples and all(0.0 <= t <= end for t, _ in s.samples)


def test_power_sampler_durations_survive_a_wall_clock_step(monkeypatch):
    """A wall-clock step (NTP correction, manual date change) must not touch
    durations: trace clocks and window timings read time.monotonic, so a
    regression to time.time() would go negative here. The shim keeps a real
    monotonic clock and a fake wall clock that jumps back an hour mid-run."""
    fake = types.ModuleType("pynvml")
    fake.nvmlDeviceGetPowerUsage = lambda _h: 250_000
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    wall = {"t": 1_000_000.0}

    def jumpy_wall_time():
        wall["t"] += 0.01
        if wall["t"] > 1_000_000.5:
            wall["t"] -= 3600.0  # step back one hour, mid-run
        return wall["t"]

    shim = types.ModuleType("time")
    shim.monotonic = time.monotonic
    shim.sleep = time.sleep
    shim.time = jumpy_wall_time
    monkeypatch.setattr(ecc, "time", shim)

    s = ecc.PowerSampler(handle=object(), hz=100)
    s.start()
    time.sleep(0.2)
    s.stop()
    assert len(s.samples) >= 2
    ts = [t for t, _ in s.samples]
    assert all(t >= 0.0 for t in ts)   # a wall-clock step back is invisible
    assert ts == sorted(ts)            # the trace clock never runs backwards
    assert 0.0 < s.elapsed() < 5.0


def _ns(**over):
    """Minimal argparse-like namespace with all run args defaulted to None."""
    fields = ("parameters_file", "output_dir", "model_name", "model", "precision",
              "gpu_arch", "batch_size", "params_b", "tokens", "iterations", "warmup",
              "sample_rate_hz", "context_length", "dry_run", "power_trace")
    ns = types.SimpleNamespace(**{f: None for f in fields})
    for k, v in over.items():
        setattr(ns, k, v)
    return ns


# --- zero-config arch detection --------------------------------------------

@pytest.mark.parametrize("nvml_name,expected", [
    ("NVIDIA GeForce RTX 4090", "ada"),
    ("NVIDIA GeForce RTX 4090 D", "ada"),
    ("NVIDIA L40S", "ada"),
    ("NVIDIA L4", "ada"),
    ("NVIDIA RTX 4000 Ada Generation", "ada"),
    ("NVIDIA GeForce RTX 5090", "blackwell"),
    ("NVIDIA B200", "blackwell"),
    ("NVIDIA H100 80GB HBM3", "hopper"),
    ("NVIDIA H200", "hopper"),
    ("NVIDIA A100-SXM4-40GB", "ampere"),
    ("NVIDIA A800-SXM4-80GB", "ampere"),
    ("NVIDIA A10G", "ampere"),
    ("NVIDIA RTX A6000", "ampere"),
    ("NVIDIA GeForce RTX 3090", "ampere"),
    ("Tesla T4", "turing"),
    ("NVIDIA GeForce RTX 2080 Ti", "turing"),
    ("Tesla V100-SXM2-16GB", "volta"),
    ("Tesla V100S-PCIE-32GB", "volta"),
    ("NVIDIA GeForce GTX 1080", None),
    ("", None),
    (None, None),
])
def test_detect_arch(nvml_name, expected):
    assert ecc.detect_arch(nvml_name) == expected


def test_resolve_arch_keeps_explicit_value(monkeypatch):
    monkeypatch.setattr(ecc, "probe_gpu_name", lambda: "NVIDIA GeForce RTX 4090")
    p = {"gpu_arch": "turing"}
    ecc.resolve_arch(p)
    assert p["gpu_arch"] == "turing", "an explicit arch must never be overridden"


def test_resolve_arch_auto_uses_nvml_name(monkeypatch):
    monkeypatch.setattr(ecc, "probe_gpu_name", lambda: "NVIDIA A100-SXM4-40GB")
    p = {"gpu_arch": "auto"}
    ecc.resolve_arch(p)
    assert p["gpu_arch"] == "ampere"


def test_resolve_arch_auto_without_nvml_does_not_guess(monkeypatch):
    monkeypatch.setattr(ecc, "probe_gpu_name", lambda: None)
    p = {"gpu_arch": "auto"}
    ecc.resolve_arch(p)
    assert p["gpu_arch"] == "unknown"


def test_shipped_params_default_to_auto_arch():
    import yaml
    params = yaml.safe_load(
        (REPO / "workspace" / "parameters" / "energy_params.yaml").read_text())
    assert params["gpu_arch"] == "auto", "the zero-config path relies on this default"


def test_auto_arch_run_is_schema_valid_without_a_gpu(tmp_path):
    """`gpu_arch: auto` on a GPU-less host: no crash, no fabricated measurement."""
    report = run_cli(tmp_path, "--gpu_arch", "auto", "--params_b", "1.1")
    jsonschema.validate(report, SCHEMA)
    assert report["results"]["basis"] != "measured"


# --- in-run schema self-check ----------------------------------------------

def test_validate_report_accepts_a_real_report():
    params = ecc.load_params(_ns(gpu_arch="ada", params_b=1.1, precision="NF4"))
    report = ecc.build_report(params, measured=None,
                              ref=ecc.reference_estimate(1.1, "ada", "NF4"))
    ok, validator, detail = ecc.validate_report(report)
    assert ok is True, (validator, detail)


def test_validate_report_rejects_a_broken_report():
    params = ecc.load_params(_ns(gpu_arch="ada", params_b=1.1, precision="NF4"))
    report = ecc.build_report(params, measured=None,
                              ref=ecc.reference_estimate(1.1, "ada", "NF4"))
    del report["results"]["basis"]
    assert ecc.validate_report(report)[0] is False


def test_builtin_checker_matches_jsonschema_on_the_examples():
    """The dependency-free fallback must agree with jsonschema, since the runtime
    image ships without jsonschema and still reports 'schema: valid'."""
    for name in ("energy.no-gpu.json", "energy.measured.illustrative.json"):
        report = json.loads((REPO / "examples" / name).read_text())
        assert ecc._check_against_schema(report, SCHEMA) == []
    bad = json.loads((REPO / "examples" / "energy.no-gpu.json").read_text())
    bad["scenario"] = "Server"                     # not in the schema's enum
    assert ecc._check_against_schema(bad, SCHEMA)
    bad2 = json.loads((REPO / "examples" / "energy.no-gpu.json").read_text())
    bad2["system_under_test"]["accelerator_count"] = 0     # below minimum
    assert ecc._check_against_schema(bad2, SCHEMA)
    bad3 = json.loads((REPO / "examples" / "energy.no-gpu.json").read_text())
    bad3["software"] = {"packages": {"torch": 2.4}}        # additionalProperties type
    assert ecc._check_against_schema(bad3, SCHEMA)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad3, SCHEMA)


# --- software provenance ----------------------------------------------------

def test_report_records_the_versions_it_ran_on(tmp_path):
    report = run_cli(tmp_path, "--gpu_arch", "ada", "--params_b", "1.1",
                     "--precision", "NF4")
    jsonschema.validate(report, SCHEMA)
    sw = report["software"]
    assert sw["python"].startswith(".".join(str(v) for v in sys.version_info[:2]))
    assert report["measurement"]["warmup"] == 2
    # Nothing was executed on this path, so it must not claim anything about how
    # comparable the (absent) kernels are.
    assert "matches_reference_pins" not in sw


def test_provenance_records_container_identity_or_says_unavailable(tmp_path):
    report = run_cli(tmp_path, "--gpu_arch", "ada", "--params_b", "1.1",
                     "--precision", "NF4")
    jsonschema.validate(report, SCHEMA)
    # The registry tag is a moving label (0.1.0 is re-pushed on every
    # release), so provenance carries build-time identity instead. A bare
    # local run has no container identity to vouch for and must say so
    # honestly rather than pretending.
    pv = report["provenance"]
    assert pv["code_commit"] == "unavailable"
    assert pv["image"] == "unavailable"


def test_measured_report_states_whether_it_used_the_pins():
    params = ecc.load_params(_ns(gpu_arch="ada", params_b=1.1, precision="NF4"))
    # 39.1 mJ/token x 2560 tokens = 100.096 J: the headline chain (§4.7.7)
    # must close even in fixtures.
    measured = {"total_energy_joules": 100.096, "tokens_generated": 2560,
                "energy_per_token_mj": 39.1, "avg_power_watts": 300.0,
                "throughput_tokens_per_s": 100.0, "gpu_name": "NVIDIA GeForce RTX 4090"}
    report = ecc.build_report(params, measured=measured, ref=None)
    jsonschema.validate(report, SCHEMA)
    assert report["results"]["basis"] == "measured"
    assert isinstance(report["software"]["matches_reference_pins"], bool)


def test_pin_mismatch_is_reported_against_requirements(monkeypatch):
    monkeypatch.setattr(ecc, "reference_pins",
                        lambda: {"torch": "2.13.0", "transformers": "4.57.6"})
    monkeypatch.setattr(ecc, "_pkg_version",
                        lambda name: "4.46.3" if name == "transformers" else None)
    sw = ecc.collect_software()
    assert sw["matches_reference_pins"] is False
    assert sw["differs_from_reference_pins"] == ["transformers 4.46.3 != 4.57.6"]
    # torch is expected to differ (it must match the host driver), so it is not
    # compared and must not show up as a comparability problem.
    assert "torch" not in sw["reference_pins"]


def test_matching_pins_report_no_comparability_caveat(monkeypatch):
    monkeypatch.setattr(ecc, "reference_pins", lambda: {"transformers": "4.57.6"})
    monkeypatch.setattr(ecc, "_pkg_version",
                        lambda name: "4.57.6" if name == "transformers" else None)
    sw = ecc.collect_software()
    assert sw["matches_reference_pins"] is True
    assert "comparability_note" not in sw


def test_quantization_hint_is_quiet_for_fp16_and_explains_a_broken_backend():
    assert ecc._quantization_backend_hint("FP16") is None
    # No CUDA torch here, so the probe fails the same way a CUDA-line mismatch
    # does: the hint must name bitsandbytes rather than blame the GPU.
    hint = ecc._quantization_backend_hint("NF4")
    assert hint and "bitsandbytes" in hint


def test_reference_pins_are_read_from_requirements():
    pins = ecc.reference_pins()
    assert pins["transformers"] and pins["bitsandbytes"]


# --- quality probe (perplexity) ---------------------------------------------

class _FakeIds:
    """Just enough of a 1-D LongTensor for the probe's windowing."""

    def __init__(self, n):
        self._n = n

    def numel(self):
        return self._n

    def __getitem__(self, s):
        start, stop, _ = s.indices(self._n)
        return _FakeIds(max(0, stop - start))

    def unsqueeze(self, _dim):
        return self

    def to(self, _device):
        return self


class _FakeModel:
    """Returns the losses it is handed, one per forward call."""

    def __init__(self, losses, max_pos=4096):
        self.losses = list(losses)
        self.calls = []
        self.config = types.SimpleNamespace(max_position_embeddings=max_pos)

    def parameters(self):
        yield types.SimpleNamespace(device="cuda:0")

    def __call__(self, batch, labels=None):
        self.calls.append(batch.numel())
        return types.SimpleNamespace(loss=self.losses.pop(0))


def _fake_torch():
    import contextlib
    return types.SimpleNamespace(no_grad=contextlib.nullcontext)


def _fake_tok(n_tokens):
    def tok(_text, return_tensors=None, add_special_tokens=None):
        return types.SimpleNamespace(input_ids=[_FakeIds(n_tokens)])
    return tok


def test_perplexity_weights_windows_by_predicted_tokens():
    """A short trailing window must not count as much as a full one."""
    import math
    model = _FakeModel([2.0, 4.0])
    out = ecc.perplexity(model, _fake_tok(1500), "text", _fake_torch(), seq_len=1024)
    assert model.calls == [1024, 476]           # non-overlapping windows
    assert out["tokens_evaluated"] == 1023 + 475
    expected = (2.0 * 1023 + 4.0 * 475) / (1023 + 475)
    assert out["mean_nll"] == pytest.approx(expected, abs=1e-5)
    assert out["perplexity"] == pytest.approx(math.exp(expected), abs=1e-3)
    assert out["windows"] == 2


def test_perplexity_window_is_capped_by_the_model_context():
    model = _FakeModel([1.0], max_pos=512)
    out = ecc.perplexity(model, _fake_tok(400), "text", _fake_torch(), seq_len=1024)
    assert out["seq_len"] == 512 and model.calls == [400]


def test_vendored_evaluation_text_is_the_one_the_docs_fingerprint():
    loaded = ecc.load_quality_text()
    readme = (REPO / "quality" / "README.md").read_text()
    assert loaded["corpus"]["sha256"] in readme
    assert loaded["corpus"]["bytes"] > 10000


def _measured(ppl=None, **over):
    # total = per-token x tokens (39.1 x 2560 = 100.096 J) so the synthetic
    # measurement closes the §4.7.7 headline chain; throughput is derived
    # from power / per-token energy (§4.7.9) unless the caller overrides it.
    m = {"total_energy_joules": 100.096, "tokens_generated": 2560,
         "energy_per_token_mj": 39.1, "avg_power_watts": 300.0,
         "throughput_tokens_per_s": 100.0, "gpu_name": "NVIDIA GeForce RTX 4090",
         "quality": None}
    if ppl is not None:
        m["quality"] = {"perplexity": ppl, "mean_nll": 2.0,
                        "tokens_evaluated": 15000, "windows": 15, "seq_len": 1024}
    m.update(over)
    if "throughput_tokens_per_s" not in over:
        e_mj = m.get("energy_per_token_mj")
        p_w = m.get("avg_power_watts")
        if (isinstance(e_mj, (int, float)) and e_mj > 0
                and isinstance(p_w, (int, float))):
            m["throughput_tokens_per_s"] = round(p_w * 1000.0 / e_mj, 4)
    return m


def test_quality_delta_is_relative_to_the_same_run_s_fp16_baseline():
    params = ecc.load_params(_ns(gpu_arch="ada", params_b=1.1, precision="NF4"))
    params["quality_corpus"] = {"name": "eval_text.txt", "bytes": 60600, "sha256": "ab" * 32}
    report = ecc.build_report(params, measured=_measured(ppl=10.5), ref=None,
                              fp16_measured=_measured(ppl=10.0, energy_per_token_mj=30.0))
    jsonschema.validate(report, SCHEMA)
    q = report["quality"]
    assert q["basis"] == "measured" and q["metric"] == "perplexity"
    assert q["delta_vs_fp16_pct"] == pytest.approx(5.0)
    assert q["corpus"]["sha256"] == "ab" * 32
    # The energy figure must be untouched by the probe.
    assert report["results"]["basis"] == "measured"
    assert report["results"]["vs_fp16_energy_pct"] == pytest.approx(30.3, abs=0.1)


def test_quality_without_an_fp16_baseline_refuses_to_imply_a_delta():
    params = ecc.load_params(_ns(gpu_arch="ada", params_b=1.1, precision="NF4"))
    report = ecc.build_report(params, measured=_measured(ppl=10.5), ref=None)
    jsonschema.validate(report, SCHEMA)
    assert "delta_vs_fp16_pct" not in report["quality"]
    assert "no FP16 perplexity" in report["quality"]["delta_note"]


def test_a_failed_quality_probe_leaves_the_energy_measurement_intact():
    params = ecc.load_params(_ns(gpu_arch="ada", params_b=1.1, precision="NF4"))
    measured = _measured()
    measured["quality"] = {"error": "OutOfMemoryError: CUDA out of memory"}
    report = ecc.build_report(params, measured=measured, ref=None,
                              fp16_measured=_measured(energy_per_token_mj=30.0))
    jsonschema.validate(report, SCHEMA)
    assert report["quality"]["basis"] == "unavailable"
    assert "OutOfMemory" in report["quality"]["error"]
    assert report["results"]["basis"] == "measured"


def test_no_probe_means_no_quality_block_at_all(tmp_path):
    params = ecc.load_params(_ns(gpu_arch="ada", params_b=1.1, precision="NF4"))
    report = ecc.build_report(params, measured=_measured(), ref=None)
    jsonschema.validate(report, SCHEMA)
    assert "quality" not in report
    # ... and the dataset-derived path never invents one.
    assert "quality" not in run_cli(tmp_path, "--gpu_arch", "ada", "--params_b", "1.1")


def test_quality_probe_can_be_turned_off_and_reads_a_custom_text(tmp_path):
    off = ecc.load_params(_ns(gpu_arch="ada", no_quality_probe=True))
    assert ecc.resolve_quality(off) is None

    mine = tmp_path / "heldout.txt"
    mine.write_text("some held-out text of my own")
    p = ecc.load_params(_ns(gpu_arch="ada", quality_text=str(mine)))
    loaded = ecc.resolve_quality(p)
    assert loaded["text"].startswith("some held-out")
    assert p["quality_corpus"]["name"] == "heldout.txt"
    assert p["quality_corpus"]["sha256"] != ecc.load_quality_text()["corpus"]["sha256"]


def test_an_unreadable_text_disables_the_probe_rather_than_the_run(tmp_path):
    p = ecc.load_params(_ns(gpu_arch="ada", quality_text=str(tmp_path / "nope.txt")))
    assert ecc.resolve_quality(p) is None


def test_reports_from_before_the_quality_block_are_still_valid():
    old = json.loads((REPO / "examples" / "energy.measured.illustrative.json").read_text())
    old["schema_version"] = "ecocompute-energy/1.0"
    old.pop("quality", None)
    jsonschema.validate(old, SCHEMA)

# --- regression check against the published curve ---------------------------

def _load_checker():
    spec = importlib.util.spec_from_file_location(
        "ecc_check_regression", REPO / "tools" / "check_regression.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


chk = _load_checker()

CURVES = {
    "curves": {
        "ada": {"INT8": {"A": 272.7, "S": 291.9, "Nstar": 2.5938,
                         "resid_std": 22.44, "stack": "0.45.5",
                         "anchors": [{"N": 1.1, "dE": 146.11,
                                      "gpu": "RTX 4090", "n": 1}]}},
        # the published ampere/NF4 shape: degenerate fit, Nstar is null
        "ampere": {"NF4": {"A": -1.0293, "S": 0.0, "Nstar": None,
                           "resid_std": 2.7146, "stack": "unknown",
                           "degenerate": True, "crossover_b": None,
                           "anchors": [{"N": 7.0, "dE": -4.09, "gpu": "A800", "n": 2},
                                       {"N": 14.0, "dE": 2.51, "gpu": "A800", "n": 2}]}},
    },
    "borrow": {},
}


def _report(basis="measured", source="direct-nvml", de=137.9, bnb="0.45.5"):
    return {
        "system_under_test": {"gpu": "NVIDIA GeForce RTX 4090", "gpu_arch": "ada"},
        "workload": {"params_b": 1.1, "precision": "INT8"},
        "measurement": {"window": "generation",
                        "window_class": "legacy-generation-window"},
        "measurement_source": source,
        "results": {"vs_fp16_energy_pct": de, "basis": basis},
        "software": {"packages": {"bitsandbytes": bnb, "torch": "2.13.0"}},
    }


def _run_check(tmp_path, report, k="2", curves=None):
    p = tmp_path / "energy.json"
    c = tmp_path / "curves.json"
    p.write_text(json.dumps(report))
    c.write_text(json.dumps(curves or CURVES))
    return chk.main([str(p), "--curves", str(c), "--k", k])


def test_regression_check_passes_inside_the_band(tmp_path):
    assert _run_check(tmp_path, _report()) == 0


def test_regression_check_fails_outside_the_band(tmp_path):
    assert _run_check(tmp_path, _report(de=10.0)) == 1


def test_regression_check_grades_magnitude_only_on_the_same_stack(tmp_path, capsys):
    # bnb 0.43.3 is the container's own pin stack, not the ada fit stack
    # (0.45.5): the magnitude residual is not attributable to the GPU.
    assert _run_check(tmp_path, _report(bnb="0.43.3")) == 2
    out = capsys.readouterr().out
    assert "CROSS-STACK" in out and "direction only" in out


def test_regression_check_flags_a_flipped_direction_across_stacks(tmp_path):
    # The curve says quantized INT8 is costlier (+185.8%); a cross-stack run
    # that measures it cheaper flips the direction -- that much does travel.
    assert _run_check(tmp_path, _report(de=-10.0, bnb="0.43.3")) == 1


def test_regression_check_treats_an_unknown_fit_stack_as_cross_stack(tmp_path):
    no_stack = json.loads(json.dumps(CURVES))
    del no_stack["curves"]["ada"]["INT8"]["stack"]
    assert _run_check(tmp_path, _report(), curves=no_stack) == 2


def test_regression_check_skips_a_decode_only_report(tmp_path, capsys):
    """The published curves are fitted to legacy generation-window anchors.
    A decode-only measurement is a separate comparability class: comparing it
    to the legacy curve would mix windows and grade the wrong thing."""
    report = _report()
    report["measurement"] = {"window": "generation",
                             "window_class": "decode-only"}
    assert _run_check(tmp_path, report) == 2
    out = capsys.readouterr().out
    assert "decode-only" in out and "legacy generation-window" in out


def test_regression_check_skips_a_report_without_a_window_class(tmp_path, capsys):
    """Fail closed: the class must be declared in machine-readable form, never
    inferred from window_note prose (old reports without the field are skipped)."""
    report = _report()
    del report["measurement"]["window_class"]
    assert _run_check(tmp_path, report) == 2
    out = capsys.readouterr().out
    assert "window_class" in out and "fails" in out


def test_regression_check_refuses_to_grade_a_derived_report(tmp_path):
    # An interpolated report comes *from* the curve: grading it against the
    # curve would always pass and would mean nothing.
    derived = _report(basis="interpolated",
                      source="ecocompute-dataset (on-device measurement failed)")
    assert _run_check(tmp_path, derived) == 2


def test_regression_check_skips_an_architecture_without_a_curve(tmp_path):
    other = _report()
    other["system_under_test"]["gpu_arch"] = "turing"
    assert _run_check(tmp_path, other) == 2


def test_regression_check_prefers_an_anchor_at_the_same_size(tmp_path, capsys):
    # The current ada/INT8 fit sits ~40 pp above its own 1.1B anchor, so a run
    # that agrees with the anchor must pass even though it is far from the fit.
    assert _run_check(tmp_path, _report(de=146.0)) == 0
    assert "anchors at this size" in capsys.readouterr().out


def test_regression_check_predicts_a_degenerate_nstar_null_curve():
    """The published ampere/NF4 curve has Nstar: null (S=0: dE is the constant
    A). predict() used to divide by Nstar and crash with TypeError on a real
    A800/NF4 report."""
    assert chk.predict(CURVES["curves"]["ampere"]["NF4"], 3.0) == pytest.approx(-1.0293)


def _ampere_nf4(de, bnb="0.46.0"):
    r = _report(de=de, bnb=bnb)
    r["system_under_test"] = {"gpu": "NVIDIA A800-SXM4-80GB", "gpu_arch": "ampere"}
    r["workload"] = {"params_b": 3.0, "precision": "NF4"}
    return r


def test_regression_check_grades_a_degenerate_curve_by_direction_across_stacks(
        tmp_path, capsys):
    # bnb 0.46.0 vs the curve's unknown fit stack -> direction only; the
    # predicted direction is the constant A (-1.03 %: quantized cheaper).
    assert _run_check(tmp_path, _ampere_nf4(-10.5)) == 2
    out = capsys.readouterr().out
    assert "curve says dE = -1.0 %" in out and "agrees" in out
    assert _run_check(tmp_path, _ampere_nf4(10.5)) == 1


def test_regression_check_grades_a_degenerate_curve_by_magnitude_within_a_stack(tmp_path):
    same_stack = json.loads(json.dumps(CURVES))
    same_stack["curves"]["ampere"]["NF4"]["stack"] = "0.45.5"
    # no anchor at 3B: the reference is the constant fit A = -1.03 %, band +-5.43
    assert _run_check(tmp_path, _ampere_nf4(-3.0, bnb="0.45.5"), curves=same_stack) == 0
    assert _run_check(tmp_path, _ampere_nf4(-10.5, bnb="0.45.5"), curves=same_stack) == 1


# Published Ada NF4 pooled + per-card parameters from quantenergy.tech/curves.json
# (anchor lists are trimmed subsets of the published anchors):
# RTX 4090 (crossover 2.668B, resid_std 3.16) and RTX 4090D (resid_std 3.69)
# disagree by ~20 pp at the same model size, inflating pooled resid_std to 11.48.
CURVES_PER_CARD = {
    "curves": {
        "ada": {
            "NF4": {"A": 54.2295, "S": 131.0936, "Nstar": 5.2846,
                    "resid_std": 11.4822, "stack": "0.45.5",
                    "anchors": [{"N": 3.0, "dE": 0.76, "gpu": "RTX 4090", "n": 1},
                                {"N": 3.0, "dE": 25.22, "gpu": "RTX 4090D", "n": 2},
                                {"N": 7.0, "dE": -28.46, "gpu": "RTX 4090", "n": 1}]},
            "INT8": {"A": 291.8945, "S": 274.5289, "Nstar": 1.4423,
                     "resid_std": 26.5949, "stack": "0.45.5", "anchors": []},
        },
    },
    "per_card": {
        "ada": {
            "RTX 4090": {
                "NF4": {"A": 46.3179, "S": 110.635, "Nstar": 3.7043,
                        "resid_std": 3.1585, "stack": "0.45.5",
                        "anchors": [{"N": 3.0, "dE": 0.76, "gpu": "RTX 4090", "n": 1},
                                    {"N": 7.0, "dE": -28.46, "gpu": "RTX 4090", "n": 1}]},
                "INT8": {"A": 291.8945, "S": 274.5289, "Nstar": 1.4423,
                         "resid_std": 26.5949, "stack": "0.45.5", "anchors": []},
            },
            "RTX 4090D": {
                "NF4": {"A": 106.0936, "S": 90.55, "Nstar": 0.381,
                        "resid_std": 3.6947, "stack": "0.45.5",
                        "anchors": [{"N": 3.0, "dE": 25.22, "gpu": "RTX 4090D", "n": 2}]},
            },
        },
    },
    "borrow": {},
}


def _ada_nf4(gpu, params_b, de, bnb="0.45.5"):
    r = _report(de=de, bnb=bnb)
    r["system_under_test"] = {"gpu": gpu, "gpu_arch": "ada"}
    r["workload"] = {"params_b": params_b, "precision": "NF4", "batch_size": 1}
    return r


def test_regression_check_uses_per_card_curve_in_crossover_region(tmp_path, capsys):
    # At 3.5B NF4 (between RTX 4090 crossover 2.668B and pooled Ada crossover 3.728B),
    # RTX 4090 per-card predicts -7.43% while pooled Ada predicts +2.00%:
    # -7.4% agrees (exit 2) instead of FLIPS (1), and +10.0% flips (exit 1).
    assert _run_check(
        tmp_path, _ada_nf4("NVIDIA GeForce RTX 4090", 3.5, -7.4, bnb="0.43.3"),
        curves=CURVES_PER_CARD) == 2
    out = capsys.readouterr().out
    assert "RTX 4090" in out and "curve says dE = -7.4 %" in out and "agrees" in out
    assert _run_check(
        tmp_path, _ada_nf4("NVIDIA GeForce RTX 4090", 3.5, 10.0, bnb="0.43.3"),
        curves=CURVES_PER_CARD) == 1

    # RTX 4090 D predicts +25.75% (+25.7% formatted) at 3.0B: +25.0% agrees, -5.0% flips.
    assert _run_check(
        tmp_path, _ada_nf4("NVIDIA GeForce RTX 4090 D", 3.0, 25.0, bnb="0.43.3"),
        curves=CURVES_PER_CARD) == 2
    out = capsys.readouterr().out
    assert "RTX 4090D" in out and "curve says dE = +25.7 %" in out and "agrees" in out
    assert _run_check(
        tmp_path, _ada_nf4("NVIDIA GeForce RTX 4090 D", 3.0, -5.0, bnb="0.43.3"),
        curves=CURVES_PER_CARD) == 1


def test_regression_check_skips_cross_stack_direction_when_anchor_and_fit_disagree(
        tmp_path, capsys):
    # RTX 4090 at 3.0B: smooth fit predicts -3.19%, while the published 3.0B anchor
    # is +0.76%. Cross-stack direction is unresolved for both +3.5% (the shipped
    # conformant-v1.1.json fixture) and -3.2%, so both exit 2 without claiming FLIPS.
    for de in (3.5, -3.2):
        assert _run_check(
            tmp_path, _ada_nf4("NVIDIA GeForce RTX 4090", 3.0, de, bnb="0.50.2"),
            curves=CURVES_PER_CARD) == 2
        out = capsys.readouterr().out
        assert "RTX 4090" in out and "anchors at this size" in out
        assert "cannot check direction" in out and "FLIPS" not in out

    # Anchors at the same size that straddle or hit zero also leave sign unresolved.
    for anchors in (
        [{"N": 3.0, "dE": 2.0, "gpu": "RTX 4090D", "n": 1},
         {"N": 3.0, "dE": -1.0, "gpu": "RTX 4090D", "n": 1}],
        [{"N": 3.0, "dE": 0.0, "gpu": "RTX 4090D", "n": 1}],
    ):
        mixed = json.loads(json.dumps(CURVES_PER_CARD))
        mixed["per_card"]["ada"]["RTX 4090D"]["NF4"]["anchors"] = anchors
        assert _run_check(
            tmp_path, _ada_nf4("NVIDIA GeForce RTX 4090 D", 3.0, -5.0, bnb="0.43.3"),
            curves=mixed) == 2
        assert "cannot check direction" in capsys.readouterr().out


def test_regression_check_grades_same_stack_against_per_card_anchor_and_band(
        tmp_path, capsys):
    # RTX 4090 at 3.0B: anchor +0.76%, band +-6.3 pp (2x resid_std);
    # +20.0% is +19.2 pp (6.1x resid_std).
    assert _run_check(
        tmp_path, _ada_nf4("NVIDIA GeForce RTX 4090", 3.0, 20.0),
        curves=CURVES_PER_CARD) == 1
    assert "OUTSIDE" in capsys.readouterr().out
    assert _run_check(
        tmp_path, _ada_nf4("NVIDIA GeForce RTX 4090", 3.0, 2.0),
        curves=CURVES_PER_CARD) == 0

    # RTX 4090 D at 3.0B: anchor +25.22%, band +-7.4 pp (2x resid_std);
    # +1.0% is -24.2 pp (6.6x resid_std).
    assert _run_check(
        tmp_path, _ada_nf4("NVIDIA GeForce RTX 4090 D", 3.0, 1.0),
        curves=CURVES_PER_CARD) == 1
    assert "OUTSIDE" in capsys.readouterr().out
    assert _run_check(
        tmp_path, _ada_nf4("NVIDIA GeForce RTX 4090 D", 3.0, 26.0),
        curves=CURVES_PER_CARD) == 0


def test_regression_check_card_matching_avoids_sku_variant_collisions(tmp_path):
    cards = CURVES_PER_CARD["per_card"]["ada"]
    assert chk.match_card(cards, "NVIDIA GeForce RTX 4090") == "RTX 4090"
    assert chk.match_card(cards, "NVIDIA GeForce RTX 4090 D") == "RTX 4090D"
    assert chk.match_card(cards, "NVIDIA GeForce RTX 4090D") == "RTX 4090D"
    assert chk.match_card(cards, "NVIDIA GeForce RTX 4090 24GB") == "RTX 4090"
    for non_match in ("NVIDIA GeForce RTX 4090 Laptop GPU",
                      "NVIDIA GeForce RTX 4090 Ti",
                      "NVIDIA GeForce RTX 4090 SUPER",
                      "NVIDIA GeForce RTX 4090 Max-Q", "NVIDIA L40S"):
        assert chk.match_card(cards, non_match) is None
    only_4090 = {"RTX 4090": cards["RTX 4090"]}
    assert chk.match_card(only_4090, "NVIDIA GeForce RTX 4090 D") is None
    assert chk.match_card(only_4090, "NVIDIA GeForce RTX 4090D") is None
    assert chk.match_card({"A800": {}}, "NVIDIA A800-SXM4-80GB") == "A800"
    assert chk.match_card({"A10": {}}, "NVIDIA A100-SXM4-80GB") is None

    # RTX 4090 D has no per-card INT8 fit: falls back to pooled class curve (card=None).
    _, card, _ = chk.select_curve(CURVES_PER_CARD, "ada", "INT8",
                                  "NVIDIA GeForce RTX 4090 D")
    assert card is None
    # Laptop 4090 falls back to pooled Ada curve (band +-23.0 pp).
    assert _run_check(
        tmp_path, _ada_nf4("NVIDIA GeForce RTX 4090 Laptop GPU", 3.0, 20.0),
        curves=CURVES_PER_CARD) == 0


def test_regression_check_skips_non_core_batch_engine_and_decoding(tmp_path, capsys):
    for mut, frag in (
        (lambda r: r["workload"].__setitem__("batch_size", 32), "batch_size"),
        (lambda r: r.__setitem__("engine", {"name": "llama.cpp", "version": "b4325"}), "engine"),
        (lambda r: r["workload"].__setitem__("decoding", "sampling"), "decoding"),
    ):
        rep = _report()
        mut(rep)
        assert _run_check(tmp_path, rep) == 2
        assert frag in capsys.readouterr().out

    core = _report()
    core["workload"].update({"batch_size": 1, "decoding": "greedy"})
    core["engine"] = {"name": "transformers", "version": "4.57.6"}
    assert _run_check(tmp_path, core) == 0


def test_regression_check_treats_zero_measured_delta_symmetrically_cross_stack(
        tmp_path, capsys):
    assert _run_check(tmp_path, _ampere_nf4(0.0)) == 2
    assert "measured dE is 0" in capsys.readouterr().out
    assert _run_check(tmp_path, _report(de=0.0, bnb="0.43.3")) == 2
    assert "measured dE is 0" in capsys.readouterr().out


# --- context_length -----------------------------------------------------------

def _fake_ids_tok(n_tokens):
    """Tokenizer stub: every text yields the same n_tokens id list."""
    def tok(_text, add_special_tokens=None, **_kw):
        return {"input_ids": list(range(1, n_tokens + 1))}
    return tok


def test_fit_prompt_tiles_a_short_prompt_up_to_context_length():
    ids = ecc._fit_prompt_to_context_length(_fake_ids_tok(7), "prompt", 20)
    assert len(ids) == 20
    assert ids[:7] == list(range(1, 8))       # first tile
    assert ids[7:14] == list(range(1, 8))     # second tile
    assert ids[14:] == list(range(1, 7))      # truncated third tile


def test_fit_prompt_truncates_a_long_prompt_to_context_length():
    ids = ecc._fit_prompt_to_context_length(_fake_ids_tok(100), "prompt", 32)
    assert ids == list(range(1, 33))


def test_fit_prompt_rejects_an_empty_tokenization():
    with pytest.raises(ValueError):
        ecc._fit_prompt_to_context_length(_fake_ids_tok(0), "prompt", 16)


def test_context_length_cli_flows_into_workload(tmp_path):
    report = run_cli(tmp_path, "--context_length", "512",
                     "--gpu_arch", "blackwell", "--params_b", "3")
    jsonschema.validate(report, SCHEMA)
    assert report["workload"]["context_length"] == 512


# --- clamped context_length propagation -------------------------------------

def test_a_clamped_measurement_records_the_effective_context_length():
    """When the model max clamps context_length, the report must say so."""
    params = ecc.load_params(_ns(gpu_arch="blackwell", params_b=3,
                                 context_length=8192))
    report = ecc.build_report(params, measured=_measured(context_length=4096),
                              ref=None)
    jsonschema.validate(report, SCHEMA)
    assert report["workload"]["context_length"] == 4096


def test_an_unclamped_measurement_keeps_the_requested_context_length():
    params = ecc.load_params(_ns(gpu_arch="blackwell", params_b=3,
                                 context_length=1024))
    report = ecc.build_report(params, measured=_measured(context_length=1024),
                              ref=None)
    jsonschema.validate(report, SCHEMA)
    assert report["workload"]["context_length"] == 1024


def test_a_measured_result_without_context_length_falls_back_to_params():
    """Older measurement dicts (no context_length key) keep the params value."""
    params = ecc.load_params(_ns(gpu_arch="blackwell", params_b=3,
                                 context_length=512))
    report = ecc.build_report(params, measured=_measured(), ref=None)
    jsonschema.validate(report, SCHEMA)
    assert report["workload"]["context_length"] == 512


# --- thermal block -----------------------------------------------------------

def test_thermal_block_is_present_in_dry_run_report(tmp_path):
    """Even the no-GPU path must emit a thermal block (basis=unavailable)."""
    report = run_cli(tmp_path, "--gpu_arch", "blackwell", "--params_b", "3")
    jsonschema.validate(report, SCHEMA)
    thermal = report.get("thermal")
    assert thermal is not None
    assert thermal["basis"] == "unavailable"
    assert thermal["mode"] == "cold"
    assert thermal["temperature_start_c"] is None
    assert thermal["temperature_end_c"] is None
    assert thermal["temperature_peak_c"] is None


def test_thermal_mode_cli_flows_into_report(tmp_path):
    """--thermal_mode steady must appear in the thermal block."""
    report = run_cli(tmp_path, "--thermal_mode", "steady",
                     "--gpu_arch", "blackwell", "--params_b", "3")
    jsonschema.validate(report, SCHEMA)
    assert report["thermal"]["mode"] == "steady"


def test_thermal_mode_default_is_cold(tmp_path):
    """Without --thermal_mode, the block must say 'cold'."""
    report = run_cli(tmp_path, "--gpu_arch", "blackwell", "--params_b", "3")
    assert report["thermal"]["mode"] == "cold"


def test_build_thermal_block_with_measured_data():
    """When measurement succeeds and returns thermal data, use it."""
    params = ecc.load_params(_ns(gpu_arch="ada", params_b=1.1, precision="NF4"))
    measured = _measured()
    measured["thermal"] = {
        "mode": "cold",
        "basis": "measured",
        "warmup_runs": 2,
        "cooldown_s": 3.5,
        "cooldown_converged": True,
        "temperature_start_c": 32,
        "temperature_steady_c": None,
        "temperature_end_c": 45,
        "temperature_peak_c": 48,
        "steady_state_reached": False,
        # what run() attaches from the session (resolve_arm_order/cooldown)
        "arm_order": "randomized",
        "note": "Arm order: randomized (seed 42): NF4 first, then the FP16 baseline.",
    }
    report = ecc.build_report(params, measured=measured, ref=None)
    jsonschema.validate(report, SCHEMA)
    thermal = report["thermal"]
    assert thermal["basis"] == "measured"
    assert thermal["temperature_start_c"] == 32
    assert thermal["temperature_end_c"] == 45
    assert thermal["temperature_peak_c"] == 48
    # 4.6.2: the session facts (randomized order, enforced cooldown outcome)
    # travel through the block instead of a hardcoded fixed-order disclosure.
    assert thermal["arm_order"] == "randomized"
    assert thermal["cooldown_s"] == 3.5
    assert thermal["cooldown_converged"] is True
    assert "seed 42" in thermal["note"]


def test_build_thermal_block_without_session_facts_discloses_fixed_order():
    """A direct build_report() call (no run() session) must not silently claim
    randomization: it gets the fixed-order deviation, disclosed as such."""
    params = ecc.load_params(_ns(gpu_arch="ada", params_b=1.1, precision="NF4"))
    measured = _measured()
    measured["thermal"] = {
        "mode": "cold", "basis": "measured", "warmup_runs": 2,
        "cooldown_s": 0, "temperature_start_c": 32,
        "temperature_steady_c": None, "temperature_end_c": 45,
        "temperature_peak_c": 48, "steady_state_reached": False,
    }
    report = ecc.build_report(params, measured=measured, ref=None)
    jsonschema.validate(report, SCHEMA)
    thermal = report["thermal"]
    assert thermal["arm_order"].startswith("fixed")
    assert "FP16 baseline" in thermal["arm_order"]
    assert thermal["note"].strip()


def test_build_thermal_block_unavailable_without_measurement():
    """Without measurement, thermal block must be basis=unavailable."""
    params = ecc.load_params(_ns(gpu_arch="ada", params_b=1.1, precision="NF4"))
    report = ecc.build_report(params, measured=None,
                              ref=ecc.reference_estimate(1.1, "ada", "NF4"))
    jsonschema.validate(report, SCHEMA)
    thermal = report["thermal"]
    assert thermal["basis"] == "unavailable"
    assert thermal["temperature_start_c"] is None
    assert thermal["temperature_end_c"] is None


# --- #29: protocol-conformant must be reachable from the container ------------

def test_measured_report_reaches_protocol_conformant(monkeypatch):
    """The contribute path points at the protocol-conformant verdict, so a
    report the CLI emits on a real GPU host must actually reach it under
    --profile v1.1-core. The environment-dependent parts (package versions,
    driver string) are simulated the way the GPU runtime image would report
    them; everything else runs the real build_report path."""
    sys.path.insert(0, str(REPO / "tools"))
    import validate  # noqa: E402  (tools/validate.py, same import as test_validate)

    pins = ecc.reference_pins()
    fake_versions = dict(pins)  # a host running the published pins
    monkeypatch.setattr(ecc, "_pkg_version", lambda name: fake_versions.get(name))
    fake_nvml = types.ModuleType("pynvml")
    fake_nvml.nvmlInit = lambda: None
    fake_nvml.nvmlSystemGetDriverVersion = lambda: b"550.54.14"
    fake_nvml.nvmlShutdown = lambda: None
    monkeypatch.setitem(sys.modules, "pynvml", fake_nvml)

    params = ecc.load_params(_ns(gpu_arch="ada", params_b=1.1, precision="NF4"))
    measured = _measured()
    measured["thermal"] = {
        # what run() emits on the measured path: randomized order from a
        # recorded seed + the enforced-cooldown outcome (4.6.2), plus the
        # honest steady-state values (4.6.4)
        "mode": "cold",
        "basis": "measured",
        "warmup_runs": 2,
        "cooldown_s": 41.0,
        "cooldown_converged": True,
        "temperature_start_c": 32,
        "temperature_steady_c": None,
        "temperature_end_c": 45,
        "temperature_peak_c": 48,
        "steady_state_reached": False,
        "arm_order": "randomized",
        "note": ("Arm order: randomized (seed 1234): NF4 first, then the FP16 "
                 "baseline. Protocol 4.6.2: an enforced cooldown to idle ran "
                 "before this arm (41.0 s, the card returned to its idle "
                 "reference)."),
    }
    report = ecc.build_report(params, measured=measured, ref=None,
                              fp16_measured=_measured(energy_per_token_mj=30.0))
    jsonschema.validate(report, SCHEMA)
    # the three #29 records are present on the CLI-generated report
    assert report["protocol_version"] == "ecocompute-protocol/1.2"
    assert report["workload"]["decoding"] == "greedy"
    assert report["measurement"]["window"] == "generation"
    assert report["measurement"]["window_class"] == "decode-only"
    assert "prefilled once per arm" in report["measurement"]["window_note"]
    assert report["thermal"]["arm_order"] == "randomized"
    assert report["thermal"]["cooldown_s"] > 0
    # ... and the full report clears every v1.1-core MUST
    verdict, viol, _ = validate.validate_report(report, SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol


def test_illustrative_example_is_conformant_except_for_its_source():
    """The illustrative example must show schema-valid plus exactly ONE
    violation: the honest 4.1.4 one (a synthetic example must not claim
    direct-nvml). Every other protocol fact is now recorded in it."""
    sys.path.insert(0, str(REPO / "tools"))
    import validate  # noqa: E402

    report = json.loads(
        (REPO / "examples" / "energy.measured.illustrative.json").read_text())
    verdict, viol, _ = validate.validate_report(report, SCHEMA, "v1.1-core")
    assert verdict == "schema-valid", (verdict, viol)
    assert len(viol) == 1, viol
    assert "direct-nvml" in viol[0], viol


def test_dry_run_records_the_workload_facts_but_not_an_arm_order(tmp_path):
    """The no-GPU path records the workload facts that are true of the
    protocol it estimates (greedy decoding, generation window) but does NOT
    record an arm order: no arms ran, and the validator flags exactly that.
    Its reference values come from the legacy generation-window curves, and
    the report says so in the machine-readable window_class and in the note."""
    report = run_cli(tmp_path, "--gpu_arch", "blackwell", "--params_b", "3")
    assert report["protocol_version"] == "ecocompute-protocol/1.2"
    assert report["workload"]["decoding"] == "greedy"
    assert report["measurement"]["window"] == "generation"
    assert report["measurement"]["window_class"] == "legacy-generation-window"
    assert "legacy" in report["measurement"]["window_note"].lower()
    assert "decode-only" in report["measurement"]["window_note"].lower()
    assert "arm_order" not in report["thermal"]


def test_reference_estimate_declares_the_legacy_generation_window_class():
    ref = ecc.reference_estimate(3.0, "ada", "NF4")
    assert ref["window_class"] == "legacy-generation-window"
    # the AMD path has no reference at all and must not invent a class
    assert ecc.reference_estimate(1.1, "amd-rocm", "NF4") is None


def test_build_thermal_block_amd_fallback():
    """AMD GPU path: thermal block must be basis=unavailable with null temps."""
    params = ecc.load_params(_ns(gpu_arch="amd-rocm", params_b=1.1, precision="NF4"))
    params["amd_gpu_name"] = "AMD Radeon RX 7900 XTX"
    ref = ecc.reference_estimate(1.1, "amd-rocm", "NF4")
    if ref is None:
        ref = {"energy_per_token_mj": None, "fp16_energy_per_token_mj": None,
               "vs_fp16_energy_pct": None, "basis": "unavailable"}
    report = ecc.build_report(params, measured=None, ref=ref,
                              amd_gpu="AMD Radeon RX 7900 XTX")
    jsonschema.validate(report, SCHEMA)
    assert report["measurement"]["window_class"] == "legacy-generation-window"
    thermal = report["thermal"]
    assert thermal["basis"] == "unavailable"
    assert thermal["temperature_start_c"] is None
    assert "AMD" in thermal.get("note", "")


# --- protocol 4.6.2: randomized arm order + enforced cooldown ----------------

def test_resolve_arm_order_randomized_is_seeded_and_reproducible():
    a = ecc.resolve_arm_order("NF4", "randomized", seed=1234)
    assert a == ecc.resolve_arm_order("NF4", "randomized", seed=1234)
    assert a[0] == "randomized"
    assert "seed 1234" in a[1]
    # across seeds both arms get to go first (the point of randomizing)
    orders = {ecc.resolve_arm_order("NF4", "randomized", seed=s)[2]
              for s in range(40)}
    assert orders == {True, False}


def test_resolve_arm_order_fixed_is_a_disclosed_deviation():
    order, sequence, fp16_first = ecc.resolve_arm_order("NF4", "fixed")
    assert order.startswith("fixed")
    assert fp16_first is False
    assert "deviation" in sequence


def test_resolve_arm_order_fp16_is_single_arm():
    order, sequence, fp16_first = ecc.resolve_arm_order("FP16", "randomized")
    assert order.startswith("fixed: single arm")
    assert "single arm" in sequence
    assert fp16_first is False


class _FakeClock:
    def __init__(self):
        self.t = 0.0

    def monotonic(self):
        return self.t

    def sleep(self, s):
        self.t += s


def _fake_nvml_for_cooldown(watts_mw, temps_c):
    """NVML stub: iterates the sequences, then keeps repeating the last value."""
    state = {"i": 0, "j": 0}

    def power(handle):
        i = min(state["i"], len(watts_mw) - 1)
        state["i"] += 1
        return watts_mw[i]

    def temp(handle, sensor):
        j = min(state["j"], len(temps_c) - 1)
        state["j"] += 1
        return temps_c[j]

    return types.SimpleNamespace(nvmlDeviceGetPowerUsage=power,
                                 nvmlDeviceGetTemperature=temp)


def test_cooldown_to_idle_records_convergence(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr(ecc.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(ecc.time, "sleep", clock.sleep)
    nv = _fake_nvml_for_cooldown([300000, 300000, 20000], [60, 60, 32])
    out = ecc.cooldown_to_idle(nv, object(), idle_watts=15.0, idle_temp_c=30,
                               max_wait_s=10, poll_s=1.0)
    assert out["converged"] is True
    assert out["waited_s"] == 2.0
    assert out["idle_watts"] == 15.0


def test_cooldown_to_idle_timeout_is_recorded_not_hidden(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr(ecc.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(ecc.time, "sleep", clock.sleep)
    nv = _fake_nvml_for_cooldown([300000], [60])
    out = ecc.cooldown_to_idle(nv, object(), idle_watts=15.0, idle_temp_c=30,
                               max_wait_s=6, poll_s=2.0)
    assert out["converged"] is False
    assert out["waited_s"] == 6.0


def test_cooldown_already_idle_is_converged_with_zero_wait(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr(ecc.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(ecc.time, "sleep", clock.sleep)
    nv = _fake_nvml_for_cooldown([12000], [30])
    out = ecc.cooldown_to_idle(nv, object(), idle_watts=15.0, idle_temp_c=30,
                               max_wait_s=10, poll_s=1.0)
    assert out["waited_s"] == 0.0
    assert out["converged"] is True


def test_cooldown_that_did_not_run_is_null_not_false():
    """No idle reference (probe failure) or a disabled cooldown is 'not run',
    not a timed-out wait: converged: false is reserved for a wait that ran
    and did not reach idle."""
    no_ref = ecc.cooldown_to_idle(types.SimpleNamespace(), object(), None, None)
    assert no_ref["waited_s"] == 0.0
    assert no_ref["converged"] is None
    disabled = ecc.cooldown_to_idle(types.SimpleNamespace(), object(), 15.0, 30,
                                    max_wait_s=0)
    assert disabled["waited_s"] == 0.0
    assert disabled["converged"] is None


def test_session_note_distinguishes_already_idle_from_no_wait_ran():
    seq = "randomized (seed 1): NF4 first, then the FP16 baseline"
    already = ecc.thermal_session_note(seq, {"waited_s": 0.0, "converged": True}, "cold")
    assert "already at its idle reference" in already
    assert "cooldown_s: 0, cooldown_converged: true" in already
    assert "no enforced inter-arm cooldown wait ran" not in already
    assert "deviation" not in already

    waited = ecc.thermal_session_note(seq, {"waited_s": 41.0, "converged": True}, "cold")
    assert "41.0 s, the card returned to its idle reference" in waited

    timed_out = ecc.thermal_session_note(seq, {"waited_s": 240.0, "converged": False}, "cold")
    assert "TIMED OUT" in timed_out

    not_run = ecc.thermal_session_note(
        seq, {"waited_s": 0.0, "converged": None,
              "no_wait_reason": "no idle reference could be sampled before the session"},
        "cold")
    assert "no enforced inter-arm cooldown wait ran" in not_run
    assert "cooldown_s: 0, cooldown_converged: null" in not_run
    assert "no idle reference could be sampled before the session" in not_run
    assert "disclosed deviation" in not_run


def test_idle_reference_is_min_power_and_median_temp(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr(ecc.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(ecc.time, "sleep", clock.sleep)
    nv = _fake_nvml_for_cooldown([40000, 18000, 30000], [33, 31, 35])
    watts, temp = ecc.measure_idle_reference(nv, object(), seconds=3, poll_s=1.0)
    assert watts == 18.0
    assert temp == 33


def test_measurement_session_randomizes_order_and_runs_enforced_cooldown(
        tmp_path, monkeypatch):
    """run() must actually DO 4.6.2, not just describe it: arms go in the
    seeded random order, every arm gets the idle reference for the enforced
    cooldown, and the session facts land in the report."""
    calls = []

    def fake_measure(model_name, precision, batch_size, tokens, iterations,
                     warmup, hz, quality=None, trace=False, context_length=2048,
                     thermal_mode="cold", cooldown_idle=None, cooldown_max_s=240):
        calls.append({"precision": precision, "cooldown_idle": cooldown_idle,
                      "cooldown_max_s": cooldown_max_s})
        return _measured(
            energy_per_token_mj=(30.0 if precision == "FP16" else 39.1),
            context_length=context_length,
            thermal={"mode": thermal_mode, "basis": "measured",
                     "warmup_runs": warmup, "cooldown_s": 4.0,
                     "cooldown_converged": True, "temperature_start_c": 32,
                     "temperature_steady_c": None, "temperature_end_c": 45,
                     "temperature_peak_c": 48, "steady_state_reached": False})

    monkeypatch.setattr(ecc, "probe_amd_gpu_name", lambda: None)
    monkeypatch.setattr(ecc, "gpu_available", lambda: True)
    monkeypatch.setattr(ecc, "resolve_quality", lambda p: None)
    monkeypatch.setattr(ecc, "session_idle_reference", lambda: (14.0, 31))
    monkeypatch.setattr(ecc, "measure_once", fake_measure)

    seed = 7
    ns = _ns(gpu_arch="ada", params_b=1.1, precision="NF4",
             output_dir=str(tmp_path), dry_run=False, arm_seed=seed,
             thermal_mode="cold")
    report = ecc.run(ns)

    _, sequence, fp16_first = ecc.resolve_arm_order("NF4", "randomized", seed=seed)
    expected = ["FP16", "NF4"] if fp16_first else ["NF4", "FP16"]
    assert [c["precision"] for c in calls] == expected
    for c in calls:
        assert c["cooldown_idle"] == (14.0, 31)
        assert c["cooldown_max_s"] == ecc.DEFAULT_COOLDOWN_MAX_S
    thermal = report["thermal"]
    assert thermal["arm_order"] == "randomized"
    assert thermal["cooldown_s"] == 4.0
    assert thermal["cooldown_converged"] is True
    assert "seed %d" % seed in thermal["note"]
    assert "enforced cooldown" in thermal["note"]
    assert report["results"]["basis"] == "measured"


def _wire_fake_session(monkeypatch, fake_measure):
    monkeypatch.setattr(ecc, "probe_amd_gpu_name", lambda: None)
    monkeypatch.setattr(ecc, "gpu_available", lambda: True)
    monkeypatch.setattr(ecc, "resolve_quality", lambda p: None)
    monkeypatch.setattr(ecc, "session_idle_reference", lambda: (14.0, 31))
    monkeypatch.setattr(ecc, "measure_once", fake_measure)


def _arm_thermal():
    return {"mode": "cold", "basis": "measured", "warmup_runs": 2,
            "cooldown_s": 4.0, "cooldown_converged": True,
            "temperature_start_c": 32, "temperature_steady_c": None,
            "temperature_end_c": 45, "temperature_peak_c": 48,
            "steady_state_reached": False}


def test_a_cooldown_that_could_not_run_stays_protocol_conformant(tmp_path, monkeypatch):
    """Probe failure (or --cooldown_max_s 0) means the enforced cooldown did
    not run: the report records cooldown_s: 0 / cooldown_converged: null and
    discloses why - never converged: false, which is reserved for a wait that
    timed out - so an otherwise clean measurement is not graded non-conformant."""
    sys.path.insert(0, str(REPO / "tools"))
    import validate  # noqa: E402  (tools/validate.py, same import as test_validate)

    # simulate the pinned GPU runtime so the only thing left to grade is the
    # cooldown record itself (same setup as test_measured_report_reaches_...).
    fake_versions = dict(ecc.reference_pins())
    monkeypatch.setattr(ecc, "_pkg_version", lambda name: fake_versions.get(name))
    fake_nvml = types.ModuleType("pynvml")
    fake_nvml.nvmlInit = lambda: None
    fake_nvml.nvmlSystemGetDriverVersion = lambda: b"550.54.14"
    fake_nvml.nvmlShutdown = lambda: None
    monkeypatch.setitem(sys.modules, "pynvml", fake_nvml)

    def fake_measure(model_name, precision, batch_size, tokens, iterations,
                     warmup, hz, **kw):
        th = _arm_thermal()
        th["cooldown_s"] = 0.0
        th["cooldown_converged"] = None
        return _measured(
            energy_per_token_mj=(30.0 if precision == "FP16" else 39.1),
            context_length=kw.get("context_length"), thermal=th)

    _wire_fake_session(monkeypatch, fake_measure)
    monkeypatch.setattr(ecc, "session_idle_reference", lambda: (None, None))
    probe = ecc.run(_ns(gpu_arch="ada", params_b=1.1, precision="NF4",
                        output_dir=str(tmp_path / "probe"), dry_run=False,
                        arm_seed=7, thermal_mode="cold"))
    jsonschema.validate(probe, SCHEMA)
    thermal = probe["thermal"]
    assert thermal["cooldown_s"] == 0.0
    assert thermal["cooldown_converged"] is None
    assert "no enforced inter-arm cooldown wait ran" in thermal["note"]
    assert "no idle reference could be sampled before the session" in thermal["note"]
    assert "seed 7" in thermal["note"]
    # the baseline arm's pair travels as null too, never as false
    assert probe["results"]["fp16_cooldown_s"] == 0.0
    assert probe["results"]["fp16_cooldown_converged"] is None
    verdict, viol, _ = validate.validate_report(probe, SCHEMA, "v1.1-core")
    assert verdict == "protocol-conformant", viol

    monkeypatch.setattr(ecc, "session_idle_reference", lambda: (14.0, 31))
    disabled = ecc.run(_ns(gpu_arch="ada", params_b=1.1, precision="NF4",
                           output_dir=str(tmp_path / "disabled"), dry_run=False,
                           arm_seed=7, thermal_mode="cold", cooldown_max_s=0))
    jsonschema.validate(disabled, SCHEMA)
    assert disabled["thermal"]["cooldown_converged"] is None
    assert "cooldown disabled (--cooldown_max_s 0)" in disabled["thermal"]["note"]


def test_a_failed_fp16_arm_keeps_the_measured_primary(tmp_path, monkeypatch):
    """A 7B FP16 baseline OOMs on 16 GB cards all the time. That must cost the
    baseline (honestly disclosed), not the successful primary measurement, and
    it must not be blamed on the quantization backend."""
    hints = []

    def fake_measure(model_name, precision, batch_size, tokens, iterations,
                     warmup, hz, **kw):
        if precision == "FP16":
            raise RuntimeError("CUDA out of memory: tried to allocate 12.8 GiB")
        return _measured(context_length=kw.get("context_length"),
                         thermal=_arm_thermal())

    _wire_fake_session(monkeypatch, fake_measure)
    monkeypatch.setattr(ecc, "_quantization_backend_hint",
                        lambda prec: hints.append(prec) or "HINT")
    ns = _ns(gpu_arch="ada", params_b=7, precision="NF4",
             output_dir=str(tmp_path), dry_run=False, arm_seed=3,
             thermal_mode="cold")
    report = ecc.run(ns)

    res = report["results"]
    assert res["basis"] == "measured"                 # the primary survived
    assert report["measurement_source"] == "direct-nvml"
    assert "vs_fp16_energy_pct" not in res
    assert "fp16_energy_per_token_mj" not in res
    assert "out of memory" in res["fp16_baseline_error"]
    assert report["thermal"]["basis"] == "measured"   # not a fallback report
    assert hints == []                                # backend hint stays out
    assert ecc.measurement_exit_code(report) == 3


def test_a_failed_primary_arm_is_the_only_one_that_blames_the_backend(
        tmp_path, monkeypatch):
    hints = []

    def fake_measure(model_name, precision, batch_size, tokens, iterations,
                     warmup, hz, **kw):
        raise RuntimeError("CUDA error: no kernel image is available")

    _wire_fake_session(monkeypatch, fake_measure)
    monkeypatch.setattr(ecc, "_quantization_backend_hint",
                        lambda prec: hints.append(prec) or "BACKEND-HINT")
    ns = _ns(gpu_arch="ada", params_b=7, precision="NF4",
             output_dir=str(tmp_path), dry_run=False, arm_seed=3,
             thermal_mode="cold")
    report = ecc.run(ns)

    res = report["results"]
    assert res["basis"] != "measured"                 # honest fallback
    assert "BACKEND-HINT" in res["note"]
    assert "fp16_baseline_error" not in res
    assert report["measurement_source"].startswith(
        "ecocompute-dataset (on-device measurement failed)")
    assert hints == ["NF4"]                           # primary's precision only
    assert ecc.measurement_exit_code(report) == 4


def test_measure_window_drops_are_not_overwritten_by_the_tracer(
        tmp_path, monkeypatch):
    """The generation-window sampler and the whole-run tracer fail
    independently; each sidecar must carry its own drop count."""
    samples = [(i / 10.0, 100.0 + i) for i in range(11)]

    def fake_measure(model_name, precision, batch_size, tokens, iterations,
                     warmup, hz, **kw):
        return _measured(thermal=_arm_thermal(), power_trace={
            "samples": samples,
            "phases": {"load_start_s": 0.0},
            "dropped_samples": 0,           # tracer: no dropouts
            "window_samples": samples,
            "window_dropped_samples": 7,    # window sampler: seven
        })

    _wire_fake_session(monkeypatch, fake_measure)
    ns = _ns(gpu_arch="ada", params_b=1.1, precision="NF4",
             output_dir=str(tmp_path), dry_run=False, power_trace=True,
             arm_seed=11, thermal_mode="cold")
    report = ecc.run(ns)
    jsonschema.validate(report, SCHEMA)

    files = report["power_trace"]["files"]
    whole = [f for f in files if f["role"] == "primary"
             and f["stream"] == "whole_run"]
    window = [f for f in files if f["role"] == "primary"
              and f["stream"] == "measure_window"]
    assert len(whole) == 1 and len(window) == 1
    assert whole[0]["dropped_samples"] == 0
    assert window[0]["dropped_samples"] == 7


def test_measurement_exit_codes_track_the_report_not_the_process():
    assert ecc.measurement_exit_code({"results": {"basis": "measured"}}) == 0
    assert ecc.measurement_exit_code(
        {"results": {"basis": "measured", "fp16_baseline_error": "OOM"}}) == 3
    assert ecc.measurement_exit_code(
        {"results": {"basis": "interpolated"}}) == 4
    assert ecc.measurement_exit_code(
        {"results": {"basis": "interpolated"}}, dry_run=True) == 0
    # a dry run never fails just because no card was touched
    assert ecc.measurement_exit_code({}, dry_run=True) == 0


def test_read_gpu_temperature_returns_none_on_failure():
    """If NVML temperature read fails, _read_gpu_temperature returns None."""
    fake_pynvml = types.ModuleType("pynvml")
    def _boom(handle, sensor):
        raise RuntimeError("NVML_TEMPERATURE_NOT_SUPPORTED")
    fake_pynvml.nvmlDeviceGetTemperature = _boom
    result = ecc._read_gpu_temperature(fake_pynvml, handle=object())
    assert result is None


def test_read_gpu_temperature_returns_value_on_success():
    """If NVML temperature read succeeds, _read_gpu_temperature returns the value."""
    fake_pynvml = types.ModuleType("pynvml")
    fake_pynvml.nvmlDeviceGetTemperature = lambda handle, sensor: 42
    result = ecc._read_gpu_temperature(fake_pynvml, handle=object())
    assert result == 42


# --- NVML active-device resolution (issue #52 follow-up) --------------------
# NVML index 0 is only the measured GPU when CUDA_VISIBLE_DEVICES is unset or
# starts with "0"; the helper must follow the first visible entry and refuse
# to guess when it cannot resolve one.

@pytest.fixture
def no_torch_uuid(monkeypatch):
    """Keep NVML-resolution tests deterministic on GPU test hosts too."""
    monkeypatch.setattr(ecc, "_torch_active_gpu_uuid", lambda: None)


def _fake_nvml(uuid_fails=False):
    fake = types.ModuleType("pynvml")
    calls = {"index": [], "uuid": []}

    def get_by_index(i):
        calls["index"].append(i)
        return "handle-%d" % i

    def get_by_uuid(u):
        calls["uuid"].append(u)
        if uuid_fails:
            raise RuntimeError("NVML_ERROR_INVALID_ARGUMENT")
        return "handle-uuid"

    fake.nvmlDeviceGetHandleByIndex = get_by_index
    fake.nvmlDeviceGetHandleByUUID = get_by_uuid
    return fake, calls


def test_nvml_active_handle_defaults_to_index_zero(monkeypatch, no_torch_uuid):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    fake, calls = _fake_nvml()
    assert ecc.nvml_active_handle(fake) == "handle-0"
    assert calls["index"] == [0]


def test_nvml_active_handle_follows_the_first_visible_entry(monkeypatch, no_torch_uuid):
    # "1, 2": torch runs on physical GPU 1; NVML must not sample GPU 0
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1, 2")
    fake, calls = _fake_nvml()
    assert ecc.nvml_active_handle(fake) == "handle-1"
    assert calls["index"] == [1]


def test_nvml_active_handle_resolves_gpu_and_mig_uuids(monkeypatch, no_torch_uuid):
    for uuid in ("GPU-1234abcd", "MIG-5678beef"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", uuid)
        fake, calls = _fake_nvml()
        assert ecc.nvml_active_handle(fake) == "handle-uuid"
        assert calls["uuid"] == [uuid]
        assert calls["index"] == []


def test_nvml_active_handle_supports_a_bytes_only_pynvml(monkeypatch, no_torch_uuid):
    # pynvml 11.x wraps UUIDs as c_char_p(bytes); newer builds take str
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-1234abcd")
    fake = types.ModuleType("pynvml")
    seen = []

    def get_by_uuid(u):
        seen.append(type(u))
        if isinstance(u, str):
            raise TypeError("bytes required")
        return "handle-bytes"

    fake.nvmlDeviceGetHandleByUUID = get_by_uuid
    assert ecc.nvml_active_handle(fake) == "handle-bytes"
    assert seen == [str, bytes]


def test_nvml_active_handle_refuses_to_fall_back_to_gpu0(monkeypatch, no_torch_uuid):
    # a set-but-unresolvable CUDA_VISIBLE_DEVICES must fail loudly: silently
    # reading GPU 0 would mislabel and mismeasure the run
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-1234abcd")
    fake, calls = _fake_nvml(uuid_fails=True)
    with pytest.raises(RuntimeError, match="refusing to sample"):
        ecc.nvml_active_handle(fake)
    assert calls["index"] == []


def test_probe_gpu_name_degrades_to_none_on_an_unresolvable_device(
        monkeypatch, no_torch_uuid):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-1234abcd")
    fake, _ = _fake_nvml(uuid_fails=True)
    fake.nvmlInit = lambda: None
    fake.nvmlShutdown = lambda: None
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    assert ecc.probe_gpu_name() is None


def test_nvml_active_handle_prefers_torchs_active_device_uuid(monkeypatch):
    # CUDA_DEVICE_ORDER=FASTEST_FIRST (or a container exposing one card) can
    # make torch's cuda:0 differ from the first visible index; its UUID wins.
    monkeypatch.setattr(ecc, "_torch_active_gpu_uuid", lambda: "GPU-from-torch")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4")
    fake, calls = _fake_nvml()
    assert ecc.nvml_active_handle(fake) == "handle-uuid"
    assert calls["uuid"] == ["GPU-from-torch"]
    assert calls["index"] == []


def test_nvml_active_handle_falls_back_to_visible_entry_when_torch_uuid_fails(monkeypatch):
    monkeypatch.setattr(ecc, "_torch_active_gpu_uuid", lambda: "GPU-from-torch")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4")
    fake, calls = _fake_nvml(uuid_fails=True)
    assert ecc.nvml_active_handle(fake) == "handle-4"
    assert calls["index"] == [4]


def test_nvml_active_handle_supports_bytes_only_pynvml_for_torch_uuid(monkeypatch):
    monkeypatch.setattr(ecc, "_torch_active_gpu_uuid", lambda: "GPU-1234abcd")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    fake = types.ModuleType("pynvml")
    seen = []

    def get_by_uuid(u):
        seen.append(type(u))
        if isinstance(u, str):
            raise TypeError("bytes required")
        return "handle-bytes"

    fake.nvmlDeviceGetHandleByUUID = get_by_uuid
    assert ecc.nvml_active_handle(fake) == "handle-bytes"
    assert seen == [str, bytes]


@pytest.mark.parametrize("raw,expected", [
    ("GPU-torch-uuid", "GPU-torch-uuid"),
    (b"GPU-torch-uuid", "GPU-torch-uuid"),
])
def test_torch_active_gpu_uuid_reads_the_device_uuid(monkeypatch, raw, expected):
    class Dev:
        uuid = raw

    class Cuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def get_device_properties(index):
            assert index == 0
            return Dev()

    fake = types.ModuleType("torch")
    fake.cuda = Cuda
    monkeypatch.setitem(sys.modules, "torch", fake)
    assert ecc._torch_active_gpu_uuid() == expected


def test_torch_active_gpu_uuid_is_none_without_cuda(monkeypatch):
    class Cuda:
        @staticmethod
        def is_available():
            return False

        @staticmethod
        def get_device_properties(index):
            raise AssertionError("must not query devices when CUDA is unavailable")

    fake = types.ModuleType("torch")
    fake.cuda = Cuda
    monkeypatch.setitem(sys.modules, "torch", fake)
    assert ecc._torch_active_gpu_uuid() is None


def test_tampered_or_truncated_sidecar_is_detectable(tmp_path):
    """Flip one byte -> digest mismatch at equal size (tamper); cut bytes off
    -> size mismatch on top (truncation). bytes+sha256 separate the two."""
    p = tmp_path / "power_trace_measure.csv"
    ecc.write_power_trace_csv(str(p), [(i / 10.0, 100.0 + i) for i in range(12)])
    good = ecc.verify_sidecar_block(str(p), full_window=True)
    raw = bytearray(p.read_bytes())
    raw[-2] = ord("9") if raw[-2] != ord("9") else ord("8")  # one watt digit
    p.write_bytes(bytes(raw))
    bad = ecc.verify_sidecar_block(str(p), full_window=True)
    assert bad["sha256"] != good["sha256"]
    assert bad["bytes"] == good["bytes"]
    # truncate at a line boundary (a mid-line cut is corruption, not
    # truncation; `bytes` catches it before any parsing)
    cut = bytes(raw[:raw[:-1].rindex(b"\n") + 1])
    p.write_bytes(cut)
    trunc = ecc.verify_sidecar_block(str(p), full_window=True)
    assert trunc["bytes"] == len(cut)
    assert trunc["sha256"] != good["sha256"]


def test_integral_rule_is_a_versioned_tag(tmp_path):
    """The rule is a machine-readable algorithm identifier; the prose lives
    in note. Two implementations must not each 'reasonably' invent their own
    reading of the integration."""
    p = tmp_path / "power_trace_measure.csv"
    ecc.write_power_trace_csv(str(p), [(0.0, 100.0), (0.5, 200.0)])
    block = ecc.verify_sidecar_block(str(p), full_window=True)
    assert block["integral"]["rule"] == "trapezoid-csv-v1"
    note = block["integral"]["note"]
    assert "trapezoid" in note and "no endpoint interpolation" in note


def test_schema_rejects_malformed_l0_fields():
    """sha256 pattern, integral.value floor, unit const and the rule enum are
    enforced structurally: 'x' as a digest or -1 J must not validate. (Index
    ordering and presence rules are cross-field: validator 4.7, not schema.)"""
    import pytest
    params = ecc.load_params(_ns(gpu_arch="ada", params_b=1.1, precision="NF4"))
    report = ecc.build_report(params, measured=_measured(), ref=None)

    def report_with(entry):
        r = json.loads(json.dumps(report))
        r["power_trace"] = ecc.build_power_trace_block([entry], 10)
        return r

    good = {"role": "primary", "precision": "NF4", "file": "power_trace_measure.csv",
            "stream": "measure_window", "samples": 3, "dropped_samples": 0,
            "sha256": "a" * 64, "bytes": 12,
            "sample_window": {"first_sample": 0, "last_sample": 2},
            "integral": {"rule": "trapezoid-csv-v1", "value": 123.4,
                         "unit": "joules", "note": "n"}}
    jsonschema.validate(report_with(good), SCHEMA)
    for bad_entry in [
        {**good, "sha256": "x"},
        {**good, "bytes": 0},
        {**good, "integral": {**good["integral"], "value": -1.0}},
        {**good, "integral": {**good["integral"], "unit": "W"}},
        {**good, "integral": {**good["integral"], "rule": "trapezoid, mostly"}},
    ]:
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(report_with(bad_entry), SCHEMA)


# --- built-in schema checker: parity with jsonschema on every keyword -------

def test_builtin_checker_covers_pattern_minlength_and_the_v13_allof():
    fixture = json.loads(
        (REPO / "tests" / "fixtures" / "conformant-v1.1.json").read_text())
    assert ecc._check_against_schema(fixture, SCHEMA) == []

    bad = json.loads(json.dumps(fixture))
    bad["power_trace"]["files"][0]["sha256"] = "A" * 64   # pattern is lowercase hex
    errs = ecc._check_against_schema(bad, SCHEMA)
    assert any("pattern" in e for e in errs), errs
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, SCHEMA)

    bad2 = json.loads(json.dumps(fixture))
    bad2["provenance"] = {"code_commit": ""}
    errs = ecc._check_against_schema(bad2, SCHEMA)
    assert any("minLength" in e for e in errs), errs
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad2, SCHEMA)

    # allOf/if/then: a 1.3 report without the software block is schema-invalid
    bad3 = json.loads(json.dumps(fixture))
    del bad3["software"]
    errs = ecc._check_against_schema(bad3, SCHEMA)
    assert any("software" in e for e in errs), errs
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad3, SCHEMA)

    # JSON Schema equality: true is not 1, 1 equals 1.0
    assert ecc._builtin_json_equal(True, 1) is False
    assert ecc._builtin_json_equal(1, 1.0) is True

    # an assertion keyword the fallback does not implement is an error
    errs = ecc._check_against_schema({}, {"oneOf": [{"type": "object"}]})
    assert any("does not support schema keyword" in e for e in errs), errs


def test_builtin_checker_supports_every_keyword_the_schema_uses():
    def walk(schema, seen):
        if not isinstance(schema, dict):
            return
        for key, value in schema.items():
            seen.add(key)
            if key == "properties" and isinstance(value, dict):
                for sub in value.values():
                    walk(sub, seen)
            elif key in ("items", "additionalProperties") and isinstance(value, dict):
                walk(value, seen)
            elif key == "allOf" and isinstance(value, list):
                for sub in value:
                    walk(sub, seen)
            elif key in ("if", "then", "else") and isinstance(value, dict):
                walk(value, seen)
    seen = set()
    walk(SCHEMA, seen)
    keywords = seen - {"properties"}
    # every key that is a schema keyword in this schema must be known; the
    # only bare words seen outside keyword position are property names, which
    # this walk never adds because it only recurses into keyword values.
    unsupported = keywords - ecc._BUILTIN_ASSERTION_KEYWORDS - ecc._BUILTIN_ANNOTATION_KEYWORDS
    # 'properties' values contain property names collected via the parent's
    # set(seen) only at keyword level, so nothing extra should remain
    assert not unsupported, unsupported
    assert "pattern" in keywords and "allOf" in keywords and "if" in keywords


def test_entrypoint_validate_report_builtin_without_jsonschema(monkeypatch):
    report = json.loads((REPO / "examples" / "energy.no-gpu.json").read_text())
    monkeypatch.setitem(sys.modules, "jsonschema", None)
    ok, validator, detail = ecc.validate_report(report)
    assert ok is True and validator == "builtin", (validator, detail)
    bad = json.loads(json.dumps(report))
    bad["scenario"] = "Server"
    ok, validator, detail = ecc.validate_report(bad)
    assert ok is False and validator == "builtin"
    assert "enum" in detail or "not in" in detail, detail


def test_entrypoint_validate_subcommand_runs_without_site_packages():
    """`python -S entrypoint.py validate` is the in-image self-check shape:
    no jsonschema on sys.path, validator imported from tools/."""
    import os
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run(
        [sys.executable, "-S", str(ENTRY), "validate",
         str(REPO / "tests" / "fixtures" / "conformant-v1.1.json")],
        capture_output=True, text=True, cwd=REPO, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "protocol-conformant" in r.stdout


def test_exit_5_is_reachable_when_the_written_report_is_schema_invalid(monkeypatch):
    valid = json.loads((REPO / "examples" / "energy.no-gpu.json").read_text())
    monkeypatch.setattr(ecc, "run", lambda args: valid)
    monkeypatch.setattr(sys, "argv", ["entrypoint.py", "energy_estimate", "--dry_run"])
    with pytest.raises(SystemExit) as exc:
        ecc.main()
    assert exc.value.code == 0

    monkeypatch.setattr(ecc, "run", lambda args: {"schema_version": "ecocompute-energy/1.3"})
    monkeypatch.setattr(sys, "argv", ["entrypoint.py", "energy_estimate", "--dry_run"])
    with pytest.raises(SystemExit) as exc:
        ecc.main()
    assert exc.value.code == 5


# --- r12: per-card reference fits + schema 1.4 version gate ------------------

def _expected_delta(params_b, dc):
    if dc.get("Nstar") is None:
        return float(dc["A"])
    x = params_b / dc["Nstar"]
    return float(dc["A"]) - float(dc["S"]) * (x / (1.0 + x))


def test_reference_estimate_uses_the_per_card_fit_when_the_card_is_known():
    for card, arch, precision, params_b in (
            ("RTX 4090", "ada", "NF4", 3.0),
            ("RTX 4090", "ada", "INT8", 1.1),
            ("RTX 4090D", "ada", "NF4", 1.1),
            ("NVIDIA GeForce RTX 4090", "ada", "NF4", 3.0),
            ("NVIDIA GeForce RTX 4090 D", "ada", "NF4", 1.1)):
        ref = ecc.reference_estimate(params_b, arch, precision, card=card)
        key = ("RTX 4090D" if "4090d" in card.lower().replace(" ", "")
               else "RTX 4090")
        dc = ecc.REFERENCE["per_card"][arch][key][precision]
        fp16_mj, _ = ecc._interp_loglog(
            ecc.REFERENCE["fp16_energy"][arch]["anchors"], params_b)
        delta = _expected_delta(params_b, dc)
        assert ref["vs_fp16_energy_pct"] == pytest.approx(round(delta, 1))
        assert ref["energy_per_token_mj"] == pytest.approx(
            round(fp16_mj * (1.0 + delta / 100.0), 2))
        assert ref["fp16_energy_per_token_mj"] == pytest.approx(round(fp16_mj, 2))


def test_per_card_and_class_reference_disagree_where_the_card_does():
    cls = ecc.reference_estimate(3.0, "ada", "NF4")
    r4090 = ecc.reference_estimate(3.0, "ada", "NF4", card="RTX 4090")
    r4090d = ecc.reference_estimate(3.0, "ada", "NF4", card="RTX 4090D")
    assert r4090d["vs_fp16_energy_pct"] > cls["vs_fp16_energy_pct"] > r4090["vs_fp16_energy_pct"]


def test_unknown_card_or_missing_precision_falls_back_to_the_class_curve():
    cls_nf4 = ecc.reference_estimate(3.0, "ada", "NF4")
    assert ecc.reference_estimate(3.0, "ada", "NF4", card="RTX 5090") == cls_nf4
    assert ecc.reference_estimate(3.0, "ada", "NF4", card=None) == cls_nf4
    assert ecc.reference_estimate(3.0, "ada", "NF4", card="") == cls_nf4
    # FP16 absolute energy has no per-card fit: unchanged by the card
    assert (ecc.reference_estimate(3.0, "ada", "FP16", card="RTX 4090")
            == ecc.reference_estimate(3.0, "ada", "FP16"))
    # RTX 4090D has no INT8 fit: falls back to the pooled INT8 curve
    assert (ecc.reference_estimate(1.1, "ada", "INT8", card="RTX 4090D")
            == ecc.reference_estimate(1.1, "ada", "INT8"))
    # no per-card block for other architectures
    assert (ecc.reference_estimate(3.0, "blackwell", "NF4", card="RTX 5090")
            == ecc.reference_estimate(3.0, "blackwell", "NF4"))


def test_per_card_range_grades_interpolation_vs_extrapolation():
    # 7B is inside the class range (n_max 7.0) but beyond RTX 4090D's 3.0B
    ref = ecc.reference_estimate(7.0, "ada", "NF4", card="RTX 4090D")
    assert ref["basis"] == "extrapolated"
    ref = ecc.reference_estimate(1.1, "ada", "NF4", card="RTX 4090D")
    assert ref["basis"] == "interpolated"
    ref = ecc.reference_estimate(7.0, "ada", "NF4", card="RTX 4090")
    assert ref["basis"] == "interpolated"
    assert ecc.match_card("ada", "NVIDIA GeForce RTX 4090") == "RTX 4090"
    assert ecc.match_card("ada", "NVIDIA GeForce RTX 4090 D") == "RTX 4090D"
    assert ecc.match_card("ada", "NVIDIA Tesla T4") is None
    assert ecc.match_card("ada", None) is None
    assert ecc.match_card("blackwell", "NVIDIA GeForce RTX 5090") is None


def test_no_gpu_fallback_uses_the_detected_card_fit(tmp_path, monkeypatch):
    monkeypatch.setattr(ecc, "probe_amd_gpu_name", lambda: None)
    monkeypatch.setattr(ecc, "probe_gpu_name",
                        lambda: "NVIDIA GeForce RTX 4090 D")
    ecc.run(_ns(gpu_arch="ada", params_b=3.0, precision="NF4",
                output_dir=str(tmp_path), dry_run=False))
    report = json.loads((tmp_path / "energy.json").read_text())
    res = report["results"]
    assert res["basis"] == "interpolated"
    assert res["vs_fp16_energy_pct"] == 25.7
    assert res["energy_per_token_mj"] == 4235.68


def test_schema_version_is_1_4_and_1_3_reports_stay_valid():
    assert ecc.SCHEMA_VERSION == "ecocompute-energy/1.4"
    r = json.loads((REPO / "tests" / "fixtures" / "conformant-v1.1.json")
                   .read_text())
    assert r["schema_version"] == "ecocompute-energy/1.4"
    jsonschema.validate(r, SCHEMA)
    r["schema_version"] = "ecocompute-energy/1.3"
    jsonschema.validate(r, SCHEMA)
    assert ecc._check_against_schema(r, SCHEMA) == []


# --- decode-only measurement helpers (H1) ----------------------------------

def test_load_params_defaults_to_auto_arch_without_a_parameters_file():
    """Direct entrypoint calls must not bake in an NVIDIA class default: the
    architecture is resolved from NVML by resolve_arch() unless explicitly set."""
    p = ecc.load_params(_ns())
    assert p["gpu_arch"] == "auto"
    p = ecc.load_params(_ns(gpu_arch="ampere"))
    assert p["gpu_arch"] == "ampere"


def test_run_without_gpu_arch_resolves_auto_instead_of_blackwell(tmp_path, monkeypatch):
    calls = []

    def fake_probe():
        calls.append(True)
        return "NVIDIA A100-SXM4-40GB"

    monkeypatch.setattr(ecc, "probe_gpu_name", fake_probe)
    monkeypatch.setattr(ecc, "probe_amd_gpu_name", lambda: None)
    monkeypatch.setattr(ecc, "gpu_available", lambda: False)
    ecc.run(_ns(params_b=3.0, precision="NF4", output_dir=str(tmp_path), dry_run=False))
    report = json.loads((tmp_path / "energy.json").read_text())
    assert calls, "resolve_arch() must consult NVML when gpu_arch defaults to auto"
    assert report["system_under_test"]["gpu_arch"] == "ampere"


class _FakeTensor:
    def __init__(self, shape, value=None):
        self.shape = tuple(shape)
        self.value = value
        self.device = "cuda:0"


class _FakeToken:
    def __init__(self, value):
        self.value = value
        self.device = "cuda:0"


class _FakeLogits:
    def __init__(self, token):
        self._token = token

    def __getitem__(self, key):
        return self

    def argmax(self, dim=-1, keepdim=True):
        return _FakeToken((self._token.value + 1) % 11)


class _FakeCache:
    def __init__(self, length):
        self.length = length
        self.crop_lengths = []

    def crop(self, length):
        self.crop_lengths.append(length)
        self.length = length


class _FakeOut:
    def __init__(self, cache, logits):
        self.past_key_values = cache
        self.logits = logits


class _FakeDecodeModel:
    def __init__(self, cache):
        self.cache = cache
        self.calls = []

    def __call__(self, **kw):
        cache = kw["past_key_values"]
        token = kw["input_ids"]
        mask = kw["attention_mask"]
        pos = kw["position_ids"]
        assert cache is self.cache
        assert mask.shape[1] == cache.length + 1
        assert pos.value == cache.length, (pos.value, cache.length)
        self.calls.append((pos.value, mask.shape[1], token.value))
        cache.length += 1
        return _FakeOut(cache, _FakeLogits(token))


class _FakeTorch:
    long = "long"

    @staticmethod
    def full(shape, value, dtype=None, device=None):
        return _FakeTensor(shape, value)

    @staticmethod
    def ones(shape, dtype=None, device=None):
        return _FakeTensor(shape)


def test_decode_cached_decodes_exactly_tokens_with_seed_as_first_and_rewinds_cache():
    prompt_len, tokens, batch = 5, 3, 1
    cache = _FakeCache(prompt_len)
    model = _FakeDecodeModel(cache)
    seed = _FakeToken(0)

    cache, last, produced = ecc._decode_cached(
        model, cache, seed, prompt_len, tokens, batch, _FakeTorch())
    assert produced == 3
    assert last.value == 2
    assert cache.length == prompt_len + tokens - 1
    assert model.calls == [
        (5, 6, 0),
        (6, 7, 1),
    ]

    # A second iteration rewinds to the cached prompt prefix and replays the
    # same positions instead of continuing from the previous tokens.
    model.calls.clear()
    cache, last, produced = ecc._decode_cached(
        model, cache, seed, prompt_len, tokens, batch, _FakeTorch())
    assert produced == 3 and last.value == 2
    assert cache.crop_lengths == [prompt_len, prompt_len]
    assert model.calls == [(5, 6, 0), (6, 7, 1)]


def test_decode_cached_single_token_is_just_the_prefill_seed():
    cache = _FakeCache(5)
    model = _FakeDecodeModel(cache)
    cache, last, produced = ecc._decode_cached(
        model, cache, _FakeToken(7), 5, 1, 3, _FakeTorch())
    assert produced == 3
    assert last.value == 7
    assert model.calls == []
    assert cache.length == 5


def test_decode_cached_counts_tokens_across_batch_and_zero_steps():
    cache = _FakeCache(4)
    model = _FakeDecodeModel(cache)
    cache, last, produced = ecc._decode_cached(
        model, cache, _FakeToken(9), 4, 2, 4, _FakeTorch())
    assert produced == 8
    assert len(model.calls) == 1
    assert last.value == (9 + 1) % 11
    calls_before = len(model.calls)
    cache, last, produced = ecc._decode_cached(
        model, cache, _FakeToken(9), 4, 0, 4, _FakeTorch())
    assert produced == 0 and len(model.calls) == calls_before
    assert cache.length == 4


def test_prefill_for_decode_returns_cache_and_greedy_seed():
    cache = _FakeCache(0)

    class _PrefillModel:
        def __call__(self, **kw):
            assert kw["use_cache"] is True
            cache.length = kw["input_ids"].shape[1]
            return _FakeOut(cache, _FakeLogits(_FakeToken(4)))

    input_ids = _FakeTensor((1, 6))
    out_cache, seed = ecc._prefill_for_decode(_PrefillModel(), input_ids, _FakeTensor((1, 6)))
    assert out_cache.length == 6
    assert seed.value == 5


def test_crop_past_key_values_supports_new_and_legacy_caches():
    cache = _FakeCache(9)
    same = ecc._crop_past_key_values(cache, 5)
    assert same is cache and cache.crop_lengths == [5] and cache.length == 5

    class _LegacyTensor:
        ndim = 4

        def __init__(self, length):
            self.length = length

        def __getitem__(self, idx):
            return _LegacyTensor(idx[2].stop)

    legacy = (("k", "v"), (_LegacyTensor(9), _LegacyTensor(9)))
    cropped = ecc._crop_past_key_values(legacy, 4)
    assert cropped[0] == ("k", "v")
    assert cropped[1][0].length == 4 and cropped[1][1].length == 4


def test_crop_past_key_values_rejects_unsupported_cache_type():
    import pytest

    with pytest.raises(TypeError, match="unsupported KV cache type"):
        ecc._crop_past_key_values({"length": 9}, 4)
