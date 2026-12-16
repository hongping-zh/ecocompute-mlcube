"""Tests for tools/doctor.py and tools/demo.py.

The doctor's hardware-dependent path is exercised only through its pure
advice functions (thresholds, MIG mapping) plus the guarantee that
main() never tracebacks and always exits 0/1 on any machine - the
doctor's contract is "one failure degrades to a message".

The demo is fully deterministic (CPU, fixtures only): both shipped
cases must behave as documented, and the demo must actually be able to
FAIL - pointing the intact-case expectation at the tampered fixture
must be reported as misbehaviour, not waved through.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import demo  # noqa: E402
import doctor  # noqa: E402

EXAMPLES = REPO / "examples"


# ---------------------------------------------------------------- doctor --

def test_vram_advice_thresholds():
    below, between, above = 900, 2000, 8000
    assert doctor.vram_advice(below)[0] == doctor.STATUS_FAIL
    assert "not enough" in doctor.vram_advice(below)[1]
    assert doctor.vram_advice(between)[0] == doctor.STATUS_WARN
    assert "FP16 baseline arm" in doctor.vram_advice(between)[1]
    assert doctor.vram_advice(above)[0] == doctor.STATUS_PASS


def test_mig_advice():
    status, text = doctor.mig_advice("enabled")
    assert status == doctor.STATUS_WARN
    assert "MIG is ENABLED" in text and "NOT comparable" in text
    assert doctor.mig_advice("disabled")[0] == doctor.STATUS_PASS
    assert doctor.mig_advice("unknown")[0] == doctor.STATUS_WARN


def test_check_python_returns_status_pair():
    status, text = doctor.check_python()
    assert status in (doctor.STATUS_PASS, doctor.STATUS_WARN)
    assert text.startswith("python ")


def test_doctor_main_never_tracebacks_and_exits_01(capsys):
    """The doctor runs on machines with no GPU, no pynvml, no docker -
    every path must end in a printed summary and exit code 0 or 1
    (2 is reserved for the doctor itself being broken)."""
    code = doctor.main()
    out = capsys.readouterr().out
    assert code in (0, 1)
    assert "doctor summary" in out
    assert "Traceback" not in out


def test_gpu_import_error_is_a_message_not_a_list(monkeypatch):
    """check_gpu's contract is (status, payload): payload is a device list or
    an error string, never an empty list - main() unpacks it as a message."""
    monkeypatch.setitem(sys.modules, "pynvml", None)
    status, payload = doctor.check_gpu()
    assert status == doctor.STATUS_FAIL
    assert isinstance(payload, str) and "pynvml" in payload


def test_gpu_zero_devices_reports_a_message_and_exits_1(monkeypatch, capsys):
    """NVML initialising over zero devices used to return a 3-tuple that the
    caller unpacked as 2 -> ValueError -> 'doctor itself failed' (exit 2).
    It must be a FAIL line plus the NOT READY summary (exit 1)."""
    import types
    fake = types.ModuleType("pynvml")
    fake.NVMLError = type("NVMLError", (Exception,), {})
    fake.nvmlInit = lambda: None
    fake.nvmlDeviceGetCount = lambda: 0
    monkeypatch.setitem(sys.modules, "pynvml", fake)

    status, payload = doctor.check_gpu()
    assert status == doctor.STATUS_FAIL
    assert isinstance(payload, str) and "zero devices" in payload

    code = doctor.main()
    out = capsys.readouterr().out
    assert code == 1
    assert "zero devices" in out
    assert "doctor summary: NOT READY" in out
    assert "doctor itself failed" not in out


def test_gpu_empty_payload_does_not_index_an_empty_list(monkeypatch, capsys):
    monkeypatch.setattr(doctor, "check_pynvml",
                        lambda: (doctor.STATUS_PASS, "pynvml importable"))
    monkeypatch.setattr(doctor, "check_gpu",
                        lambda: (doctor.STATUS_FAIL, []))
    code = doctor.main()
    out = capsys.readouterr().out
    assert code == 1
    assert "NOT READY" in out
    assert "doctor itself failed" not in out


# ------------------------------------------------------------------ demo --

def test_demo_both_cases_behave():
    assert demo.main() == 0


def test_demo_detects_misbehaviour_not_just_pass():
    """Point the intact-side expectation at the tampered fixture: the
    demo must report it as a misbehaviour. Guards against a demo that
    passes everything unconditionally."""
    behaved, lines = demo.run_case(EXAMPLES / "rejected-tampered-trace",
                                   expect_tamper_detected=False)
    assert behaved is False
    assert any("false positive" in line for line in lines)

    behaved, lines = demo.run_case(EXAMPLES / "accepted-trace",
                                   expect_tamper_detected=True)
    assert behaved is False
    assert any("regression" in line for line in lines)
