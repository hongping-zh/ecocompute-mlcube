#!/usr/bin/env python3
"""EcoCompute doctor - one command, plain-language diagnosis of the
measurement prerequisites.

Checks, each independent (one failure degrades to a message, never a
traceback): python version, NVML bindings, GPU visibility, driver,
per-device state (name, memory, power limit, SM/memory clocks, MIG
mode), free VRAM against the smallest reference model, Docker, and the
HuggingFace model cache.

The doctor runs on the HOST (or inside a rented container - the same
checks apply). It reports facts; it does not attempt fixes. GPU values
shown here are diagnostic only - recording them in energy.json is a
schema question deferred to the next schema revision.

Exit codes:
  0  every prerequisite passed (warnings allowed - a warning means a
     measurement CAN run but its comparability has a caveat)
  1  at least one prerequisite failed (a measurement cannot run)
  2  the doctor itself could not run (python environment broken)

Usage:
  python tools/doctor.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import warnings

# The pynvml package prints a deprecation future-warning aimed at
# maintainers on import; users do not need it in a diagnostic tool.
warnings.filterwarnings("ignore", message=".*pynvml.*deprecated.*")

STATUS_PASS = "PASS"
STATUS_WARN = "WARN"
STATUS_FAIL = "FAIL"

# TinyLlama-1.1B on-GPU footprint, MiB, measured with headroom (the
# smallest model the quickstart uses). NF4 ~ 1.1 GiB weights + runtime
# headroom; FP16 ~ 2.2 GiB weights + headroom. These are advice
# thresholds, not guarantees - OOM depends on context length too.
NF4_FLOOR_MIB = 1600
FP16_FLOOR_MIB = 3000


def check_python() -> tuple[str, str]:
    v = sys.version_info
    version = f"{v.major}.{v.minor}.{v.micro}"
    if v >= (3, 10):
        return STATUS_PASS, f"python {version}"
    return STATUS_WARN, (
        f"python {version} - the reference stack needs Python 3.10+ "
        "(torch/bitsandbytes wheels are not published for older versions)")


def check_pynvml() -> tuple[str, str]:
    try:
        import pynvml  # noqa: F401
    except ImportError:
        return STATUS_FAIL, (
            "NVML python bindings not installed. The prebuilt container "
            "ships them; a native run needs: pip install nvidia-ml-py "
            "(the pynvml package name also works, both provide 'import pynvml')")
    return STATUS_PASS, "pynvml importable"


def check_gpu() -> tuple[str, list[dict] | str]:
    """NVML init + per-device snapshot.

    Returns (status, payload): payload is a list of per-device dicts on
    success, or an error string on failure - never both.
    """
    try:
        import pynvml
        pynvml.nvmlInit()
    except ImportError:
        return STATUS_FAIL, (
            "pynvml is not installed - cannot query NVML "
            "(pip install nvidia-ml-py)")
    except pynvml.NVMLError as e:
        hint = (
            "WSL2: check /usr/lib/wsl/lib/nvidia-smi runs on the host; "
            "cloud VM: the GPU may not be passed through (lspci | grep -i nvidia); "
            "driver/NVML mismatch after an upgrade usually fixes itself on reboot")
        return STATUS_FAIL, f"NVML init failed ({e}). {hint}"
    except Exception as e:  # unanticipated NVML states
        return STATUS_FAIL, f"NVML init failed in an unexpected way ({e})"

    count = pynvml.nvmlDeviceGetCount()
    if count == 0:
        return STATUS_FAIL, (
            "NVML initialised but reports zero devices - no NVIDIA GPU is "
            "visible to this process")

    devices = []
    for i in range(count):
        h = pynvml.nvmlDeviceGetHandleByIndex(i)
        d = {"index": i}
        d["name"] = pynvml.nvmlDeviceGetName(h)
        if isinstance(d["name"], bytes):  # older pynvml returns bytes
            d["name"] = d["name"].decode()
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        d["mem_total_mib"] = mem.total // (1024 * 1024)
        d["mem_free_mib"] = mem.free // (1024 * 1024)
        d["driver"] = pynvml.nvmlSystemGetDriverVersion()
        if isinstance(d["driver"], bytes):
            d["driver"] = d["driver"].decode()
        try:
            d["power_limit_w"] = round(
                pynvml.nvmlDeviceGetPowerManagementLimit(h) / 1000.0, 1)
        except pynvml.NVMLError:
            d["power_limit_w"] = None
        try:
            d["sm_clock_mhz"] = pynvml.nvmlDeviceGetClockInfo(
                h, pynvml.NVML_CLOCK_SM)
            d["mem_clock_mhz"] = pynvml.nvmlDeviceGetClockInfo(
                h, pynvml.NVML_CLOCK_MEM)
        except pynvml.NVMLError:
            d["sm_clock_mhz"] = d["mem_clock_mhz"] = None
        d["mig"] = mig_status(h, pynvml)
        devices.append(d)
    return STATUS_PASS, devices


def mig_status(handle, pynvml) -> str:
    """Map NVML MIG mode to a plain word. Unknown stays unknown - the
    doctor reports facts, it does not guess."""
    try:
        mode, _pending = pynvml.nvmlDeviceGetMigMode(handle)
        return {0: "disabled", 1: "enabled"}.get(mode, "unknown")
    except pynvml.NVMLError:
        return "unknown"


def vram_advice(free_mib: int) -> tuple[str, str]:
    """Pure threshold logic, kept separate from NVML for testing."""
    if free_mib >= FP16_FLOOR_MIB:
        return STATUS_PASS, (
            f"{free_mib} MiB free - enough for TinyLlama-1.1B in FP16 and NF4")
    if free_mib >= NF4_FLOOR_MIB:
        return STATUS_WARN, (
            f"{free_mib} MiB free - enough for NF4, likely too little for the "
            f"FP16 baseline arm (~{FP16_FLOOR_MIB} MiB with runtime headroom); "
            "the paired-session comparison needs both arms to fit")
    return STATUS_FAIL, (
        f"{free_mib} MiB free - not enough for TinyLlama-1.1B even in NF4 "
        f"(~{NF4_FLOOR_MIB} MiB with runtime headroom). Free VRAM (close "
        "other processes) or pick this GPU only after one frees up")


def mig_advice(mode: str) -> tuple[str, str]:
    if mode == "enabled":
        return STATUS_WARN, (
            "MIG is ENABLED - NVML power/energy samples are per MIG instance, "
            "NOT comparable with whole-GPU runs, and the report has no field "
            "to carry the instance identity yet (next schema revision). "
            "Disable it for a comparable run: nvidia-smi -mig 0 (needs root, "
            "per-GPU), or keep it and treat the numbers as instance-level")
    if mode == "unknown":
        return STATUS_WARN, "MIG mode could not be read (older driver?)"
    return STATUS_PASS, "MIG disabled"


def check_docker() -> tuple[str, str]:
    if shutil.which("docker") is None:
        return STATUS_WARN, (
            "docker not found - quickstart will pick the native path "
            "(everything installed on this machine); see QUICKSTART.md")
    try:
        out = subprocess.run(["docker", "--version"], capture_output=True,
                             text=True, timeout=20)
        version = out.stdout.strip() or "installed"
    except (OSError, subprocess.SubprocessError):
        return STATUS_WARN, "docker found but not executable (daemon down?)"
    return STATUS_PASS, version


def check_model_cache() -> tuple[str, str]:
    from pathlib import Path
    hf = Path.home() / ".cache" / "huggingface" / "hub"
    marker = "models--TinyLlama--TinyLlama-1.1B-Chat-v1.0"
    if (hf / marker).exists():
        return STATUS_PASS, "TinyLlama-1.1B already in the HF cache"
    return STATUS_WARN, (
        "TinyLlama-1.1B not in the HF cache - the first run downloads "
        "~2.2 GiB (set HF_HOME to put it on a big disk)")


def _print(status: str, text: str) -> None:
    mark = {"PASS": "ok  ", "WARN": "warn", "FAIL": "FAIL"}[status]
    print(f"  [{mark}] {text}")


def main() -> int:
    print("== EcoCompute doctor ==")
    print("Prerequisites for a measurement run, in plain language.\n")

    status, text = check_python()
    _print(status, text)

    status, text = check_pynvml()
    _print(status, text)
    if status == STATUS_FAIL:
        print("\ndoctor summary: NOT READY - fix the NVML bindings first "
              "(message above); inside the prebuilt container this cannot "
              "happen, run the quickstart instead")
        return 1

    gpu_status, payload = check_gpu()
    if isinstance(payload, str) or not payload:
        _print(gpu_status,
               payload if isinstance(payload, str) else "NVML reported no devices")
        print("\ndoctor summary: NOT READY - no usable GPU (message above)")
        return 1
    _print(gpu_status,
           f"NVML sees {len(payload)} device(s), driver {payload[0]['driver']}")

    for d in payload:
        print(f"  GPU {d['index']}: {d['name']}")
        _print(*vram_advice(d["mem_free_mib"]))
        if d["power_limit_w"] is not None:
            print(f"         power limit {d['power_limit_w']} W, "
                  f"SM {d['sm_clock_mhz']} MHz / mem {d['mem_clock_mhz']} MHz")
        _print(*mig_advice(d["mig"]))

    status, text = check_docker()
    _print(status, text)
    status, text = check_model_cache()
    _print(status, text)

    print("\ndoctor summary: READY (a WARN line means the measurement can "
          "run, but its comparability has a caveat - read the messages above)")
    print("next: a real measurement - see QUICKSTART.md; the CPU demo of the")
    print("verification story: python tools/demo.py  (PyPI install: ecocompute demo)")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:  # last resort: the doctor must never traceback
        print(f"doctor itself failed unexpectedly: {e}", file=sys.stderr)
        sys.exit(2)
