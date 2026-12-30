#!/usr/bin/env python3
"""EcoCompute energy-methodology MLCube entrypoint.

Implements a single MLCube task, ``run``, that measures the *energy* of one LLM
inference configuration (GPU x model x precision x batch) with direct on-device
NVML power sampling, and writes an ``energy.json`` report whose fields align with
MLCommons-style inference energy reporting.

This is a *supplemental energy methodology container* (a reference /
methodology implementation), not a certified benchmark run: there is no accuracy
target and no LoadGen. Results produced here are not certified benchmark results.

Note: MLCOMMONS, MLPERF, and MLCUBE are trademarks of MLCommons Association. This
project references them nominatively to describe methodology and container format;
formal trademark-license mark usage will be added once the license is in effect.

Usage (via MLCube):
    mlcube run --task=run

Usage (direct, for development):
    python3 entrypoint.py run --parameters_file workspace/parameters/energy_params.yaml \
                              --output_dir workspace/outputs
    python3 entrypoint.py run --model_name TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
                              --precision NF4 --batch_size 1 --gpu_arch auto \
                              --output_dir workspace/outputs
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import random
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

SCHEMA_VERSION = "ecocompute-energy/1.4"
PROTOCOL_VERSION = "ecocompute-protocol/1.2"
# 1.1 added the optional `quality` block; 1.2 (protocol 1.1) added `thermal`;
# 1.3 adds the optional `power_trace` block: raw NVML sidecar samples covering
# the whole run, so the measurement window can be re-cut post hoc.
# 1.4 (r12, 2026-12-16) is the version gate for the tightened semantics: the
# schema types `sample_rate_hz` as a fractional number (achieved rate) and
# the validator grades full-L0 per-arm targets, dataset sidecar digests,
# power/throughput consistency, thermal-peak sanity, engine.model_format and
# the quality block; 1.3 reports remain valid.
# 1.3-r7 (L0 verifiability, 2026-11): each sidecar file gains sha256 + bytes;
# the dedicated generation-window sampler dumps its own stream=measure_window
# CSV whose integral re-derives total_energy_joules bit-for-bit (timestamps
# are quantized to %.3f at capture, so on-disk and in-memory floats match);
# files[].sample_window (renamed from `window` to avoid the three-way name
# collision with power_trace.window and measurement.window) pins the window
# indices; integral.rule is the versioned tag trapezoid-csv-v1. Reports carry
# power_trace.l0_revision: "1.3-r7" as the decidable production stamp.

# Website hooks (opt-in via --prefetch / --share). Both are best-effort and never
# block or alter the measurement; --share encodes the result point into the URL
# itself (no upload, no server storage, no DB) so it matches the site's
# "100% in-browser, nothing uploaded" contract.
DEFAULT_API_BASE = "https://ecocompute-estimator.zhanghongping1982.workers.dev"
DEFAULT_SITE = "https://quantenergy.tech"

# Where native ROCm telemetry is tracked; the AMD fallback note and stderr hint
# point here so users who hit the wall have a next step (and so AMD owners can
# help prioritise by leaving their card model + ROCm version).
ROCM_TELEMETRY_ISSUE = "https://github.com/hongping-zh/ecocompute-mlcube/issues/27"

# ------------------------------------------------------------------ reference --
# Compact mirror of the published EcoCompute curves and anchors
# (https://quantenergy.tech/curves.json; Ada pooled across RTX 4090 + 4090D
# since the July 2026 refit - ada/NF4 fitted crossover 3.728B).
# Used ONLY for the no-GPU dry-run path so the container is testable off-hardware;
# every value it emits is flagged measurement_source="ecocompute-dataset (no local GPU)"
# and is never presented as a fresh measurement.
REFERENCE = {
    # measured FP16 absolute decode energy, J / 1k tokens ( == mJ / token )
    "fp16_energy": {
        "ada":       {"n_min": 0.5, "n_max": 7.0, "anchors": [[0.5, 1525.33], [1.1, 1585.71], [1.5, 2213.4], [3.0, 3368.4], [7.0, 5467.88]]},
        "blackwell": {"n_min": 1.1, "n_max": 7.0, "anchors": [[1.1, 1659.0], [1.5, 2411.09], [3.0, 3382.64], [7.0, 5508.56]]},
        "turing":    {"n_min": 1.1, "n_max": 7.0, "anchors": [[1.1, 4251.21], [1.5, 5731.8], [3.0, 11267.69], [7.0, 21722.65]]},
        "ampere":    {"n_min": 7.0, "n_max": 14.0, "anchors": [[7.0, 4402.43], [9.0, 5445.12], [14.0, 7359.98]]},
    },
    # NF4/INT8 delta-vs-FP16 curve params: dE%(N) = A - S * (x/(1+x)), x = N / Nstar
    # Nstar is null when S=0 (degenerate fit): dE is then the constant A — the
    # published curves.json drops the inert Nstar instead of pinning a number.
    "delta": {
        "ada":       {"NF4": {"A": 54.2295, "S": 131.0936, "Nstar": 5.2846, "n_min": 0.5, "n_max": 7.0},
                      "INT8": {"A": 291.8945, "S": 274.5289, "Nstar": 1.4423, "n_min": 0.5, "n_max": 7.0}},
        "blackwell": {"NF4": {"A": 45.8272, "S": 104.4224, "Nstar": 6.0749, "n_min": 1.1, "n_max": 7.0}},
        "turing":    {"NF4": {"A": 7.925, "S": 79.5646, "Nstar": 19.2186, "n_min": 1.1, "n_max": 7.0}},
        "ampere":    {"NF4": {"A": -1.0293, "S": 0.0, "Nstar": None, "n_min": 7.0, "n_max": 14.0},
                      "INT8": {"A": 180.8252, "S": 127.9389, "Nstar": 10.082, "n_min": 7.0, "n_max": 14.0}},
    },
    "gpu_label": {"ada": "RTX 4090/4090D", "blackwell": "RTX 5090", "turing": "T4", "ampere": "A800"},
    # Per-card delta fits (same functional form as "delta"), trimmed from the
    # published curves.json per_card block. Only cards whose fit differs from
    # the pooled class average appear here: Ada pools RTX 4090 and RTX 4090D,
    # and they disagree by ~20 points at the same size. FP16 absolute energy
    # has no per-card fit in the published data and stays class-level.
    "per_card": {
        "ada": {
            "RTX 4090": {
                "NF4":  {"A": 46.3179, "S": 110.635, "Nstar": 3.7043, "n_min": 0.5, "n_max": 7.0},
                "INT8": {"A": 291.8945, "S": 274.5289, "Nstar": 1.4423, "n_min": 0.5, "n_max": 7.0},
            },
            "RTX 4090D": {
                "NF4": {"A": 106.0936, "S": 90.55, "Nstar": 0.381, "n_min": 0.5, "n_max": 3.0},
            },
        },
    },
}

ARCH_ALIASES = {
    "t4": "turing", "turing": "turing",
    "4090": "ada", "4090d": "ada", "ada": "ada",
    "5090": "blackwell", "blackwell": "blackwell",
    "a100": "ampere", "a800": "ampere", "ampere": "ampere",
}

# NVML product name -> architecture class, so `gpu_arch: auto` needs no flag from
# the user. First match wins, so specific cards precede the generic families
# (A100 before "RTX A6000", L40S before the RTX 40-series pattern). An unknown
# card yields None: the report then carries the raw NVML name and no fitted
# curve is claimed for it, which is the honest outcome.
ARCH_PATTERNS = [
    (r"\b(b100|b200|gb\d{3}|rtx\s*50\d0)\b",                      "blackwell"),
    (r"\b(h100|h200|h800|gh200)\b",                                "hopper"),
    (r"\b(l4|l40s?|ada)\b|\brtx\s*(40\d0|(?:2000|4000|5000|6000)\s*ada)\b", "ada"),
    (r"\b(a100|a800|a10g?|a16|a2|a30|a40)\b|\brtx\s*(a\d{4}|30\d0)\b",      "ampere"),
    (r"\b(t4|t400|t600|t1000)\b|\b(quadro|titan)\s*rtx\b|\brtx\s*20\d0\b",  "turing"),
    (r"\bv100s?\b|\btitan\s*v\b",                                  "volta"),
]


def norm_arch(s):
    if not s:
        return None
    s = str(s).lower().replace("rtx", "").strip()
    for k, v in ARCH_ALIASES.items():
        if k in s:
            return v
    return s if s in REFERENCE["fp16_energy"] else None


def detect_arch(gpu_name):
    """Architecture class implied by an NVML product name, or None if unrecognised."""
    if not gpu_name:
        return None
    s = re.sub(r"[-_]+", " ", str(gpu_name).lower())
    s = re.sub(r"\b(nvidia|geforce|tesla)\b", " ", s)
    for pattern, arch in ARCH_PATTERNS:
        if re.search(pattern, s):
            return arch
    return None


def probe_gpu_name():
    """NVML product name of device 0, or None when NVML/driver is unavailable."""
    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            return _nvml_gpu_name(pynvml, nvml_active_handle(pynvml))
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
    except Exception:
        return None


def probe_amd_gpu_name():
    """AMD GPU name on a ROCm host, or None when the host can measure after all.

    ROCm builds of PyTorch map torch.cuda onto HIP, so torch.cuda.is_available()
    is True there even though there is usually no NVIDIA driver for NVML to talk
    to. Detect that case explicitly so the run can skip the doomed NVML attempt
    and say why, instead of failing with an opaque NVML error.

    One environment defeats the torch.version.hip signal: a ROCm build of
    PyTorch installed on NVIDIA hardware (the hip-nvcc case), where NVML works
    fine and the card is measurable. So before declaring an AMD host, try NVML:
    when it initialises and its device-0 name matches torch's device-0 name,
    the workload and the power sensor see the same NVIDIA card, and the normal
    measurement path is safe. Names that differ (a mixed-vendor host, where
    NVML could be reading a different card than the one torch runs on) keep the
    conservative AMD fallback - measuring the wrong card is worse than
    measuring nothing.
    """
    try:
        import torch
        if getattr(torch.version, "hip", None) and torch.cuda.is_available():
            torch_name = torch.cuda.get_device_name(0)
            if torch_name and torch_name == probe_gpu_name():
                # ROCm-built torch on an NVIDIA card that NVML also sees:
                # same device on both sides - measurable, not an AMD host.
                return None
            return torch_name
    except Exception:
        pass
    return None


def reference_pins():
    """The published pins (requirements.txt), as {package: version}."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "requirements.txt")
    pins = {}
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.split("#", 1)[0].strip()
                if "==" in line:
                    name, version = line.split("==", 1)
                    pins[name.strip().lower()] = version.strip()
    except OSError:
        pass
    return pins


def _pkg_version(name):
    try:
        import importlib.metadata as md
        return md.version(name)
    except Exception:
        return None


def collect_software(compare_pins=True):
    """Versions the measurement actually ran on, and how they differ from the pins.

    Quantization kernels change between bitsandbytes/transformers releases, so a
    report is only comparable with another one if these match. Recording them
    makes that checkable by the reader instead of trusted from the installer.

    ``compare_pins`` is off for dataset-derived reports: nothing was executed
    there, so a pin diff would describe an environment that ran no kernels.
    """
    versions = {name: _pkg_version(name) for name in
                ("torch", "transformers", "bitsandbytes", "accelerate",
                 "nvidia-ml-py", "sentencepiece")}
    software = {
        "python": platform.python_version(),
        "packages": {k: v for k, v in versions.items() if v},
    }
    try:
        import torch
        software["torch_cuda"] = torch.version.cuda
    except Exception:
        pass
    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            driver = pynvml.nvmlSystemGetDriverVersion()
            software["nvidia_driver"] = driver.decode() if isinstance(driver, bytes) else str(driver)
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
    except Exception:
        pass

    if not compare_pins:
        return software

    pins = reference_pins()
    # torch is deliberately not pinned outside the image: it has to match the
    # host driver/CUDA. Everything else should equal the published pins.
    compared = {name: pins[name] for name in versions if name in pins and name != "torch"}
    differs = sorted(
        "%s %s != %s" % (name, versions.get(name) or "missing", pinned)
        for name, pinned in compared.items()
        if versions.get(name) != pinned
    )
    if compared:
        software["reference_pins"] = compared
        software["matches_reference_pins"] = not differs
        if differs:
            software["differs_from_reference_pins"] = differs
            software["comparability_note"] = (
                "This run did not use the published pins; bitsandbytes/transformers "
                "quantization kernels change between releases, so vs_fp16_energy_pct "
                "may not be directly comparable with reports produced by the image."
            )
    return software


def _interp_loglog(anchors, N):
    import math
    for n, e in anchors:
        if abs(n - N) < 1e-9:
            return e, True
    a = sorted(anchors)
    lo = hi = None
    for n, e in a:
        if n < N:
            lo = (n, e)
        if n > N and hi is None:
            hi = (n, e)
    if lo and hi:
        p0, p1 = lo, hi
    elif not lo:
        p0, p1 = a[0], a[1]
    else:
        p0, p1 = a[-2], a[-1]
    slope = (math.log(p1[1]) - math.log(p0[1])) / (math.log(p1[0]) - math.log(p0[0]))
    return math.exp(math.log(p0[1]) + slope * (math.log(N) - math.log(p0[0]))), False


def _norm_card_name(name):
    """Normalise a GPU product name / canonical card key for matching."""
    s = re.sub(r"\b(nvidia|geforce|tesla)\b", " ", str(name or "").lower())
    return re.sub(r"[^a-z0-9]+", "", s)


def match_card(arch, gpu_name):
    """Canonical per-card key for an NVML product name, or None.

    Only cards with a per-card fit in REFERENCE["per_card"][arch] can match.
    Longer canonical keys are tried first so "RTX 4090D" (NVML: "NVIDIA
    GeForce RTX 4090 D") is never swallowed by "RTX 4090"."""
    cards = (REFERENCE.get("per_card") or {}).get(arch) or {}
    target = _norm_card_name(gpu_name)
    if not cards or not target:
        return None
    for card in sorted(cards, key=lambda c: len(_norm_card_name(c)),
                       reverse=True):
        key = _norm_card_name(card)
        if key and key in target:
            return card
    return None


def reference_estimate(params_b, arch, precision, card=None):
    """No-GPU fallback: derive energy_per_token + vs_fp16 from the measured dataset.

    card selects a per-card delta fit from REFERENCE["per_card"] (e.g.
    "RTX 4090" or "RTX 4090D" in the ada class) instead of the pooled class
    curve; its measured range grades interpolation vs extrapolation. FP16
    absolute energy has no per-card fit and stays class-level. An unknown
    card (or one without a fit for this precision) falls back to the class
    curve, so callers without a card see unchanged results."""
    fe = REFERENCE["fp16_energy"].get(arch)
    if not fe:
        return None
    fp16_mj, _ = _interp_loglog(fe["anchors"], params_b)
    in_range = fe["n_min"] <= params_b <= fe["n_max"]
    if precision == "FP16":
        delta = 0.0
    else:
        dc = None
        if card:
            cards = (REFERENCE.get("per_card") or {}).get(arch) or {}
            card_key = card if card in cards else match_card(arch, card)
            if card_key:
                dc = cards[card_key].get(precision)
        if dc is None:
            dc = REFERENCE["delta"].get(arch, {}).get(precision)
        if not dc:
            return None
        if dc.get("Nstar") is None:  # degenerate fit (S=0): constant dE in N
            delta = dc["A"]
        else:
            x = params_b / dc["Nstar"]
            delta = dc["A"] - dc["S"] * (x / (1.0 + x))
        in_range = in_range and (dc["n_min"] <= params_b <= dc["n_max"])
    quant_mj = fp16_mj * (1.0 + delta / 100.0)
    # No-GPU path: the delta comes from the fitted curve (not a fresh measurement),
    # so never label it "measured" — interpolated inside the measured range, else extrapolated.
    basis = "interpolated" if in_range else "extrapolated"
    return {
        "energy_per_token_mj": round(quant_mj, 2),
        "fp16_energy_per_token_mj": round(fp16_mj, 2),
        "vs_fp16_energy_pct": round(delta, 1),
        "basis": basis,
        # The published reference curves are fitted to legacy generation-window
        # anchors (per-iteration prompt prefill inside the window); say so in
        # the machine-readable field rather than only in prose.
        "window_class": "legacy-generation-window",
    }


# --------------------------------------------------------------- measurement --
class PowerSampler(threading.Thread):
    """Samples GPU power via NVML at a fixed rate; integrates energy (trapezoid).

    Robust across architectures (Turing/Ampere/Ada/Hopper/Blackwell): a single
    failed sample never kills the thread. ``give_up_after`` consecutive failures
    mark the sampler unusable instead of integrating across the outage: a card
    that stops answering mid-window would otherwise yield a truncated integral
    that silently underestimates the run's energy. Pass ``give_up_after=0`` for
    a context-only tracer that keeps retrying through an outage.
    """

    def __init__(self, handle, hz=10, give_up_after=5, temp_reader=None):
        super().__init__(daemon=True)
        self._pynvml = sys.modules["pynvml"]
        self.handle = handle
        self.period = 1.0 / hz
        self.t0 = time.monotonic()        # trace clock origin: monotonic, so NTP/manual wall-clock steps cannot skew durations
        self.samples = []          # (t_seconds, watts)
        self.temps = []            # (t_seconds, degC); empty when no temp_reader
        self.temp_reader = temp_reader
        self.dropped = 0           # count of failed reads
        self.give_up_after = give_up_after
        self.error = None          # set if power telemetry is unusable
        # NB: named _stop_evt, not _stop, to avoid shadowing Thread._stop().
        self._stop_evt = threading.Event()

    def elapsed(self):
        """Seconds on this sampler's trace clock (for phase markers)."""
        return round(time.monotonic() - self.t0, 3)

    def run(self):
        consecutive = 0
        # Deadline-based pacing. Sleeping AFTER the read charges every tick the
        # read's own duration, so a loop "configured for 10 Hz" actually
        # delivered 8.6-8.9 Hz on a real A800 host (issue #52 bundle) - below
        # protocol 4.1.2's ACHIEVED floor. Sleeping to an absolute deadline
        # absorbs read time and per-tick scheduler overshoot instead of
        # accumulating them.
        next_due = time.monotonic()
        while not self._stop_evt.is_set():
            try:
                mw = self._pynvml.nvmlDeviceGetPowerUsage(self.handle)  # milliwatts
                # t is rounded to the same 3 decimals the sidecar CSV writes
                # (%.3f), so the in-memory integration and any re-derivation
                # from the CSV bytes see identical floats (L0 bit-for-bit).
                # Watts are already milliwatt-quantized (<= 3 decimals).
                t = round(time.monotonic() - self.t0, 3)
                self.samples.append((t, mw / 1000.0))
                # Peak temperature is a sampled fact, not max(start, end): a
                # window that heats and cools inside itself would otherwise
                # report a peak the sensor never observed.
                if self.temp_reader is not None:
                    try:
                        c = self.temp_reader()
                        if c is not None:
                            self.temps.append((t, c))
                    except Exception:
                        pass
                consecutive = 0
            except Exception as e:  # NVMLError / unsupported field on this card
                self.dropped += 1
                consecutive += 1
                if self.give_up_after and consecutive >= self.give_up_after:
                    if self.samples:
                        self.error = (
                            "NVML power telemetry failed mid-measurement: "
                            "%d consecutive reads failed after %d samples "
                            "(%d dropped in total). Integrating the truncated "
                            "sample stream would underestimate the window's "
                            "energy, so this run is not a measurement. "
                            "Last NVML error: %s"
                            % (consecutive, len(self.samples), self.dropped, e))
                    else:
                        self.error = f"NVML power telemetry unavailable: {e}"
                    break
            next_due += self.period
            delay = next_due - time.monotonic()
            if delay > 0:
                if self._stop_evt.wait(delay):
                    break
            elif -delay >= self.period:
                # Fell a whole tick behind (GIL/scheduler stall): resync to the
                # clock rather than burst-catch-up. Bursting would emit gaps
                # shorter than the period and misstate the achieved rate the
                # report is required to record (4.1.2).
                next_due = time.monotonic()

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=2.0)

    def energy_joules(self):
        j = 0.0
        for (t1, w1), (t2, w2) in zip(self.samples, self.samples[1:]):
            j += (w1 + w2) / 2.0 * (t2 - t1)
        return j

    def avg_watts(self):
        return sum(w for _, w in self.samples) / len(self.samples) if self.samples else 0.0


def _achieved_sample_rate_hz(samples):
    """(n-1)/span over a sampler's own timestamps — the ACHIEVED rate, which
    protocol 4.1.2 requires the report to record (not the requested one).
    Timestamps are the %.3f-quantized values the sidecar CSV carries, so a
    validator re-deriving the rate from the file gets the same number."""
    if len(samples) < 2:
        return None
    span = samples[-1][0] - samples[0][0]
    if span <= 0:
        return None
    return round((len(samples) - 1) / span, 3)


# --- ROCm telemetry (issue #27) ---------------------------------------------
# AMD counterpart of the NVML PowerSampler above, reading power and
# temperature through the rocm-smi CLI. This is a mock-tested first cut: it
# is deliberately NOT wired into the measurement flow yet (probe_amd_gpu_name
# keeps its honest-fallback behaviour) until a real AMD host validates it.
# The subprocess invocation sits behind _rocm_smi_json so tests can fake it,
# and so an amd-smi backend (AMD's official successor to rocm-smi) can slot
# in later without touching the parsing or integration math.


class RocmSmiError(RuntimeError):
    """rocm-smi output could not be parsed or a required field was missing."""


def _rocm_smi_json(*args, timeout=5.0):
    """Run rocm-smi with --json and return the parsed payload (the seam)."""
    out = subprocess.run(
        ["rocm-smi", *args, "--json"],
        capture_output=True, text=True, check=True, timeout=timeout,
    )
    return json.loads(out.stdout)


# Field names shift between ROCm generations; match leniently, in preference
# order (all lowercase, matched as substrings of the lowercased field name).
_ROCM_POWER_KEYS = (
    "average graphics package power",          # ROCm 5.x
    "current socket graphics package power",   # ROCm 6.x
)
_ROCM_TEMP_KEYS = (
    "temperature (sensor edge)",       # edge first, like NVML_TEMPERATURE_GPU
    "temperature (sensor junction)",
    "temperature (sensor memory)",
)


def _rocm_card_fields(payload, card):
    fields = payload.get(card)
    if not isinstance(fields, dict):
        raise RocmSmiError(f"rocm-smi output has no {card!r} section")
    return {str(k).lower(): v for k, v in fields.items()}


def _rocm_field(fields, wanted_keys, what):
    for wanted in wanted_keys:
        for name, value in fields.items():
            if wanted in name:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    raise RocmSmiError(
                        f"rocm-smi {what} field {name!r} is not numeric: {value!r}"
                    ) from None
    raise RocmSmiError(f"no {what} field in rocm-smi output")


def parse_rocm_smi_power_watts(payload, card="card0"):
    """Package power in watts from a `rocm-smi --showpower --json` payload.

    rocm-smi reports watts directly, unlike NVML's milliwatts: the value is
    returned unconverted so downstream math stays in the same unit as the
    NVML path after its own /1000 conversion.
    """
    return _rocm_field(_rocm_card_fields(payload, card), _ROCM_POWER_KEYS, "power")


def parse_rocm_smi_temperature_c(payload, card="card0"):
    """GPU temperature in C from a `rocm-smi --showtemp --json` payload."""
    return _rocm_field(_rocm_card_fields(payload, card), _ROCM_TEMP_KEYS, "temperature")


class ROCmPowerSampler(threading.Thread):
    """Samples AMD GPU power via the rocm-smi CLI; same contract as PowerSampler.

    Two deliberate differences from the NVML sampler:
    - default rate is 2 Hz, not 10 Hz: each sample is a subprocess spawn, not
      an in-process NVML call, so 10 Hz would spend most of the wall clock in
      process startup on slower hosts.
    - rocm-smi reports watts (NVML reports milliwatts), so no unit conversion
      happens here; samples are (t_seconds, watts) exactly as in PowerSampler.
    """

    def __init__(self, card="card0", hz=2):
        super().__init__(daemon=True)
        self.card = card
        self.period = 1.0 / hz
        self.t0 = time.monotonic()        # trace clock origin: monotonic, so NTP/manual wall-clock steps cannot skew durations
        self.samples = []          # (t_seconds, watts)
        self.dropped = 0           # count of failed reads
        self.error = None          # set if power telemetry is unusable
        # NB: named _stop_evt, not _stop, to avoid shadowing Thread._stop().
        self._stop_evt = threading.Event()

    def elapsed(self):
        """Seconds on this sampler's trace clock (for phase markers)."""
        return round(time.monotonic() - self.t0, 3)

    def run(self):
        consecutive = 0
        while not self._stop_evt.is_set():
            try:
                watts = parse_rocm_smi_power_watts(
                    _rocm_smi_json("--showpower"), self.card)
                self.samples.append((time.monotonic() - self.t0, watts))
                consecutive = 0
            except Exception as e:  # missing binary, bad JSON, unknown field
                self.dropped += 1
                consecutive += 1
                # Bail out early if telemetry simply cannot be read at all.
                if consecutive >= 5 and not self.samples:
                    self.error = f"ROCm power telemetry unavailable: {e}"
                    break
            time.sleep(self.period)

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=2.0)

    def energy_joules(self):
        j = 0.0
        for (t1, w1), (t2, w2) in zip(self.samples, self.samples[1:]):
            j += (w1 + w2) / 2.0 * (t2 - t1)
        return j

    def avg_watts(self):
        return sum(w for _, w in self.samples) / len(self.samples) if self.samples else 0.0


def read_rocm_temperature(card="card0"):
    """AMD GPU temperature in C via rocm-smi, or None if unavailable.

    Mirrors _read_gpu_temperature()'s contract so it can slot into the
    thermal block at the same level once the AMD path is wired in.
    """
    try:
        return parse_rocm_smi_temperature_c(_rocm_smi_json("--showtemp"), card)
    except Exception:
        return None


def _ensure_repo_on_path():
    repo_dir = str(Path(__file__).resolve().parent)
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)


def _load_adapter(name):
    _ensure_repo_on_path()
    from adapters import load_adapter
    return load_adapter(name)


def _transformers_helpers():
    _ensure_repo_on_path()
    from adapters import transformers_adapter
    return transformers_adapter


def _quant_config(precision):
    return _transformers_helpers().build_quant_config(precision)


def _quantization_backend_hint(precision):
    """Name the likely cause when a quantized run dies inside bitsandbytes.

    The library reports a missing kernel as an opaque import failure, which reads
    like a broken GPU. It is usually a torch built for a CUDA line the installed
    bitsandbytes has no kernels for.
    """
    if precision == "FP16":
        return None
    try:
        import torch
        import bitsandbytes as bnb
        x = torch.randn(8, 8, device="cuda", dtype=torch.float16)
        bnb.functional.quantize_4bit(x)
        return None
    except Exception:
        cuda = None
        bnb_version = _pkg_version("bitsandbytes")
        try:
            import torch
            cuda = torch.version.cuda
        except Exception:
            pass
        return ("bitsandbytes %s cannot run a %s kernel against torch's CUDA %s "
                "build; install a matching pair (the image uses CUDA 13.0) and re-run"
                % (bnb_version or "?", precision, cuda or "?"))


class PowerUnsupportedError(RuntimeError):
    """Raised when the GPU/driver cannot report power via NVML (e.g. some older cards)."""


# --------------------------------------------------------------- quality probe --
# Energy alone cannot say whether a quantization was worth taking: a format that
# halves the joules and wrecks the model is not a win. The cheapest honest quality
# axis is perplexity on a fixed text, scored by the *same loaded model* right after
# the energy run — outside the power-sampling window, so it cannot contaminate the
# measurement. Only the FP16-relative delta is meaningful; see quality/README.md.
DEFAULT_QUALITY_TEXT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "quality", "eval_text.txt")
DEFAULT_QUALITY_SEQ_LEN = 1024


def load_quality_text(path=None):
    """Read the evaluation text and fingerprint it, so two runs can only be
    compared when they scored the same bytes."""
    import hashlib
    path = path or DEFAULT_QUALITY_TEXT
    with open(path, "rb") as f:
        raw = f.read()
    return {
        "text": raw.decode("utf-8"),
        "corpus": {
            "name": os.path.basename(path),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        },
    }


def perplexity(model, tok, text, torch, seq_len=DEFAULT_QUALITY_SEQ_LEN):
    """Token-level perplexity over non-overlapping windows (teacher forcing).

    Sums the negative log-likelihood of every predicted token and exponentiates
    the mean, rather than averaging per-window losses, so windows of different
    length are weighted correctly.
    """
    import math
    limit = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    if isinstance(limit, int) and limit > 0:
        seq_len = min(seq_len, limit)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    device = next(model.parameters()).device
    nll_sum, n_pred, windows = 0.0, 0, 0
    with torch.no_grad():
        for start in range(0, ids.numel(), seq_len):
            window = ids[start:start + seq_len]
            if window.numel() < 2:
                break
            batch = window.unsqueeze(0).to(device)
            loss = model(batch, labels=batch).loss  # mean over window.numel()-1 tokens
            predicted = window.numel() - 1
            nll_sum += float(loss) * predicted
            n_pred += predicted
            windows += 1
    if not n_pred:
        raise ValueError("evaluation text is too short to score")
    mean_nll = nll_sum / n_pred
    return {
        "perplexity": round(math.exp(mean_nll), 4),
        "mean_nll": round(mean_nll, 6),
        "tokens_evaluated": n_pred,
        "windows": windows,
        "seq_len": seq_len,
    }


def _nvml_gpu_name(pynvml, handle):
    name = pynvml.nvmlDeviceGetName(handle)
    if isinstance(name, bytes):
        name = name.decode(errors="replace")
    return name


def _torch_active_gpu_uuid():
    """UUID of torch's logical cuda:0 device, or None when unavailable.

    torch applies CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER itself, so this is
    the device whose inference the energy claim covers. Guarded for CPU-only
    installs and builds whose device properties carry no NVIDIA UUID, where
    the caller falls back to the environment.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        prop = torch.cuda.get_device_properties(0)
    except Exception:
        return None
    value = getattr(prop, "uuid", None)
    if isinstance(value, bytes):
        value = value.decode("ascii", "replace")
    elif value is not None:
        value = str(value)
    return (value or "").strip() or None


def _nvml_handle_by_uuid(pynvml, value):
    """Resolve one UUID string through NVML (str, then bytes for old pynvml)."""
    for arg in (value, value.encode()):
        try:
            return pynvml.nvmlDeviceGetHandleByUUID(arg)
        except Exception:
            continue
    return None


def nvml_active_handle(pynvml):
    """NVML handle of the GPU torch will actually use.

    Sampling NVML index 0 reads a different physical card on a multi-GPU host
    whenever torch runs elsewhere - wrong name, wrong power, wrong energy
    (issue #52). torch's own logical cuda:0 device UUID is the direct answer:
    it already reflects CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER (e.g.
    FASTEST_FIRST on a mixed-GPU host) and containers that expose one card.
    If that UUID is unavailable or NVML cannot resolve it, fall back to the
    first CUDA_VISIBLE_DEVICES entry: numeric entries are physical indices,
    GPU/MIG UUID entries resolve via ``nvmlDeviceGetHandleByUUID`` (str or
    bytes, depending on the pynvml build); an unset variable keeps index 0; a
    set-but-unresolvable value raises instead of silently sampling the wrong
    GPU.
    """
    torch_uuid = _torch_active_gpu_uuid()
    if torch_uuid:
        handle = _nvml_handle_by_uuid(pynvml, torch_uuid)
        if handle is not None:
            return handle
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    first = (cvd.split(",")[0].strip() if cvd is not None else "")
    if not first:
        return pynvml.nvmlDeviceGetHandleByIndex(0)
    if first.isdigit():
        return pynvml.nvmlDeviceGetHandleByIndex(int(first))
    handle = _nvml_handle_by_uuid(pynvml, first)
    if handle is not None:
        return handle
    raise RuntimeError(
        "CUDA_VISIBLE_DEVICES starts with %r, which NVML cannot resolve to "
        "a device handle; refusing to sample NVML index 0, which is not the "
        "GPU torch will use" % first)


def _assert_power_readable(pynvml, handle):
    """Fail fast (before loading the model) if this card can't report power."""
    try:
        pynvml.nvmlDeviceGetPowerUsage(handle)
    except Exception as e:  # NVMLError_NotSupported on some Turing/consumer/vGPU cards
        raise PowerUnsupportedError(
            f"this GPU/driver does not expose NVML power telemetry ({e}); "
            "cannot produce a measured energy figure"
        ) from e


def _read_gpu_temperature(pynvml, handle):
    """Read GPU temperature in °C via NVML, or None if unavailable."""
    try:
        return pynvml.nvmlDeviceGetTemperature(handle, 0)  # 0 = NVML_TEMPERATURE_GPU
    except Exception:
        return None


# ------------------------------------------------- protocol 4.6 thermal session --
# 4.6.2 is a pair of MUSTs: "Arms MUST be separated by an enforced cooldown; the
# arm order MUST be randomised or counterbalanced." The reference implementation
# now does both by default, so a default report satisfies the clause instead of
# leaning on the fixed-order deviation it used to ship.
DEFAULT_COOLDOWN_MAX_S = 240

# Protocol 4.1.2 grades the ACHIEVED sampling rate (>= 10 Hz). Even with
# deadline pacing, host scheduling jitter costs several percent of ticks (the
# issue #52 A800 bundle lost ~7 % to multi-hundred-ms stalls), so the sampler
# paces above the requested floor and the report declares what it achieved.
SAMPLE_PACE_HEADROOM = 1.5
COOLDOWN_POLL_S = 2.0
COOLDOWN_WATT_MARGIN = 6.0
COOLDOWN_TEMP_MARGIN = 5.0
IDLE_SAMPLE_S = 8.0


def measure_idle_reference(pynvml, handle, seconds=IDLE_SAMPLE_S, poll_s=1.0):
    """(idle_watts, idle_temp_c): the card's idle reference before any arm runs.

    The minimum power over the sample window is the most stable estimate of
    "nothing is running"; the median temperature avoids one spurious reading.
    Either value may be None (a card without a temperature sensor).
    """
    watts, temps = [], []
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        try:
            watts.append(pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0)
        except Exception:
            pass
        t = _read_gpu_temperature(pynvml, handle)
        if t is not None:
            temps.append(t)
        time.sleep(poll_s)
    return (min(watts) if watts else None,
            sorted(temps)[len(temps) // 2] if temps else None)


def cooldown_to_idle(pynvml, handle, idle_watts, idle_temp_c,
                     max_wait_s=DEFAULT_COOLDOWN_MAX_S, poll_s=COOLDOWN_POLL_S,
                     watt_margin=COOLDOWN_WATT_MARGIN, temp_margin=COOLDOWN_TEMP_MARGIN):
    """Enforced inter-arm cooldown (protocol 4.6.2): wait until the card is back
    near the idle reference and record whether it actually got there.

    A fixed sleep is not an enforced cooldown — convergence is recorded, so a
    wait that times out shows up in the report (cooldown_converged: false)
    instead of hiding in a footnote. When no wait can run (cooldown disabled,
    or no idle reference to converge to) the outcome is unknown, not a timeout:
    converged is None and the report records cooldown_s: 0 with that null.
    """
    t0 = time.monotonic()
    watts = temp = None
    if max_wait_s <= 0 or idle_watts is None:
        why = ("cooldown disabled (max_wait_s %s <= 0)" % max_wait_s
               if max_wait_s <= 0 else "no idle reference to converge to")
        print("[ecocompute-mlcube] cooldown to idle: not run (%s); recording "
              "cooldown_s: 0, cooldown_converged: null." % why, file=sys.stderr)
        return {"waited_s": 0.0, "converged": None, "watts": None, "temp_c": None,
                "idle_watts": idle_watts, "idle_temp_c": idle_temp_c,
                "max_wait_s": max_wait_s}
    while time.monotonic() - t0 < max_wait_s:
        try:
            watts = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
        except Exception:
            watts = None
        temp = _read_gpu_temperature(pynvml, handle)
        power_ok = watts is not None and watts <= idle_watts + watt_margin
        temp_ok = idle_temp_c is None or temp is None or temp <= idle_temp_c + temp_margin
        if power_ok and temp_ok:
            break
        time.sleep(poll_s)
    waited = time.monotonic() - t0
    converged = (watts is not None and watts <= idle_watts + watt_margin
                 and (idle_temp_c is None or temp is None or temp <= idle_temp_c + temp_margin))
    print("[ecocompute-mlcube] cooldown to idle: %.0f s -> %s W, %s C [%s]" % (
        waited, "?" if watts is None else "%.1f" % watts,
        "?" if temp is None else temp,
        "idle" if converged else "NOT back to idle (timed out)"), file=sys.stderr)
    return {"waited_s": round(waited, 1), "converged": bool(converged),
            "watts": watts, "temp_c": temp, "idle_watts": idle_watts,
            "idle_temp_c": idle_temp_c, "max_wait_s": max_wait_s}


def session_idle_reference():
    """(idle_watts, idle_temp_c) sampled once before any arm; (None, None) on failure.

    A failed NVML pass here means the enforced cooldown cannot run; it is
    recorded as a disclosed deviation (cooldown_s: 0, cooldown_converged: null)
    rather than aborting: the measurement itself opens NVML again and fails
    loudly on its own if the card is unusable.
    """
    try:
        import pynvml
    except Exception:
        return (None, None)
    try:
        pynvml.nvmlInit()
        try:
            return measure_idle_reference(pynvml, nvml_active_handle(pynvml))
        finally:
            pynvml.nvmlShutdown()
    except Exception as e:
        print("[ecocompute-mlcube] idle reference unavailable (%s); the enforced "
              "cooldown cannot run and is recorded as a disclosed deviation "
              "(cooldown_s: 0, cooldown_converged: null)." % e, file=sys.stderr)
        return (None, None)


def resolve_arm_order(precision, mode, seed=None):
    """(arm_order_value, sequence_text, fp16_first): the session's arm order.

    randomized (default): draw FP16-first vs target-first from a recorded seed,
    so the session can be replayed with --arm_seed. fixed: the old behaviour,
    as an explicit 4.6.2 deviation the report discloses.
    """
    if precision == "FP16":
        return ("fixed: single arm (FP16 only - no order to randomize)",
                "single arm: FP16 only", False)
    if mode == "fixed":
        return ("fixed: target precision first, then the FP16 baseline",
                "fixed: %s first, then the FP16 baseline (a disclosed 4.6.2 deviation)" % precision,
                False)
    if seed is None:
        seed = random.SystemRandom().randrange(1, 2**31)
    fp16_first = random.Random(seed).random() < 0.5
    seq = ("FP16 baseline first, then %s" % precision if fp16_first
           else "%s first, then the FP16 baseline" % precision)
    return "randomized", "randomized (seed %d): %s" % (seed, seq), fp16_first


def thermal_session_note(sequence, cooldown, thermal_mode):
    """The disclosure note every measured thermal block carries."""
    waited = cooldown.get("waited_s")
    converged = cooldown.get("converged")
    if converged is True and waited:
        cool_txt = ("an enforced cooldown to idle ran before this arm (%s s, "
                    "the card returned to its idle reference)" % waited)
    elif converged is True:
        cool_txt = ("the enforced cooldown to idle before this arm found the "
                    "card already at its idle reference (cooldown_s: 0, "
                    "cooldown_converged: true)")
    elif converged is False:
        cool_txt = ("an enforced cooldown to idle ran before this arm (%s s; "
                    "the wait TIMED OUT without reaching it)" % waited)
    else:
        why = cooldown.get("no_wait_reason") or "the cooldown did not run"
        cool_txt = ("no enforced inter-arm cooldown wait ran (%s; cooldown_s: 0, "
                    "cooldown_converged: null; 4.6.2's cooldown MUST is a "
                    "disclosed deviation of this run)" % why)
    return (
        "Arm order: %s. Protocol 4.6.2: %s. The container does not verify "
        "steady state, so steady_state_reached: false is recorded as the honest "
        "value (4.6.4); bringing the card to the thermal state you intend to "
        "report is the operator's responsibility (protocol 4.6, mode: %s)."
        % (sequence, cool_txt, thermal_mode))


def _fit_prompt_to_context_length(tok, text, context_length):
    """Tokenize ``text``, then tile/truncate the ids to exactly ``context_length``."""
    return _transformers_helpers().fit_prompt_to_context_length(
        tok, text, context_length)


def _crop_past_key_values(cache, length):
    """Truncate a KV cache to its first ``length`` positions."""
    return _transformers_helpers().crop_past_key_values(cache, length)


def _prefill_for_decode(model, input_ids, attention_mask):
    """Prefill the prompt once and return (kv_cache, first-greedy-token seed)."""
    return _transformers_helpers().prefill_for_decode(
        model, input_ids, attention_mask)


def _decode_cached(model, cache, seed_token, prompt_len, tokens, batch_size, torch):
    """Generate exactly ``tokens`` greedy tokens per sequence from a cached prompt."""
    return _transformers_helpers().decode_cached(
        model, cache, seed_token, prompt_len, tokens, batch_size, torch)


def measure_once(model_name, precision, batch_size, tokens, iterations, warmup, hz,
                 quality=None, trace=False, context_length=2048, thermal_mode="cold",
                 cooldown_idle=None, cooldown_max_s=DEFAULT_COOLDOWN_MAX_S,
                 backend="transformers"):
    """Load, (quantize,) warm up, then measure energy over `iterations` decode runs.

    Inference runs through the selected adapter (default: ``transformers``,
    extracted into ``adapters/transformers_adapter.py``). On the Transformers
    reference path the prompt is prefilled once outside the power-sampler
    window and each measured iteration decodes ``tokens`` new tokens from that
    cached prefix (KV-cache reuse, no per-iteration prefill), so the reported
    energy is decode-only.

    Raises PowerUnsupportedError if the card cannot report power, so the caller can
    fall back to the published-dataset reference path instead of crashing.

    With ``trace=True`` a second sampler also records the whole run from *before*
    the model is loaded (sidecar power trace, schema 1.3); it never feeds the
    reported energy, which keeps coming from the generation-window sampler.

    ``cooldown_idle`` = (idle_watts, idle_temp_c) from before the first arm:
    protocol 4.6.2's enforced cooldown runs before every arm (up to
    ``cooldown_max_s`` seconds) and its outcome lands in the thermal block.
    """
    adapter = _load_adapter(backend)
    import pynvml

    pynvml.nvmlInit()
    try:
        handle = nvml_active_handle(pynvml)
        gpu_name = _nvml_gpu_name(pynvml, handle)
        _assert_power_readable(pynvml, handle)
        return _measure_with_handle(
            pynvml, handle, gpu_name, model_name, precision, batch_size,
            tokens, iterations, warmup, hz, adapter,
            quality=quality, trace=trace, context_length=context_length,
            thermal_mode=thermal_mode, cooldown_idle=cooldown_idle,
            cooldown_max_s=cooldown_max_s)
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def _fit_generic_prompt(tok, text, context_length):
    """Fit ``text`` to ``context_length`` tokens for a non-reference adapter (A5).

    Uses ``tok.encode`` + ``tok.decode`` when available so the prompt passed to
    ``adapter.generate()`` spans the requested context length; if ``decode`` is
    not provided, returns the original text and its true encoded token count so
    the reported ``context_length`` stays honest rather than nominal.
    """
    ids = tok.encode(text)
    if not ids:
        raise ValueError("adapter tokenizer produced no tokens for the measurement prompt")
    if callable(getattr(tok, "decode", None)):
        reps = (context_length + len(ids) - 1) // len(ids)
        fitted = tok.decode((ids * reps)[:context_length])
        return fitted, len(tok.encode(fitted))
    return text, len(ids)


def _build_engine_provenance(adapter, eng_name):
    """Assemble the schema 1.3-r6 ``engine`` block (acceptance A4)."""
    engine = {
        "name": eng_name,
        "version": str(getattr(adapter, "engine_version", "") or "unknown"),
    }
    backend = getattr(adapter, "engine_backend", None)
    if isinstance(backend, str) and backend.strip():
        engine["backend"] = backend.strip()
    model_format = getattr(adapter, "model_format", None)
    if isinstance(model_format, str) and model_format.strip():
        engine["model_format"] = model_format.strip()
    artifact = getattr(adapter, "model_artifact", None)
    if isinstance(artifact, dict) and artifact:
        engine["model_artifact"] = dict(artifact)
    tok_source = getattr(adapter, "tokenizer_source", None)
    tok_verified = getattr(adapter, "tokenizer_verified_against_hf", None)
    tok_block = {}
    if isinstance(tok_source, str) and tok_source.strip():
        tok_block["source"] = tok_source.strip()
    if isinstance(tok_verified, bool):
        tok_block["verified_against_hf"] = tok_verified
    if tok_block:
        engine["tokenizer"] = tok_block
    sync_mech = getattr(adapter, "sync_mechanism", None)
    if isinstance(sync_mech, str) and sync_mech.strip():
        engine["sync"] = sync_mech.strip()
    return engine


def _measure_with_handle(pynvml, handle, gpu_name, model_name, precision, batch_size,
                         tokens, iterations, warmup, hz, adapter,
                         quality=None, trace=False,
                         context_length=2048, thermal_mode="cold",
                         cooldown_idle=None, cooldown_max_s=DEFAULT_COOLDOWN_MAX_S):
    # Enforced cooldown first (4.6.2), then thermal start-of-run reading.
    cooldown = cooldown_to_idle(pynvml, handle, *(cooldown_idle or (None, None)),
                                max_wait_s=cooldown_max_s)
    temp_start = _read_gpu_temperature(pynvml, handle)
    pace_hz = hz * SAMPLE_PACE_HEADROOM

    # Optional whole-run power trace (schema 1.3). Started BEFORE the tokenizer/
    # model load so that, unlike every published bitsandbytes report so far, the
    # window can be re-cut post hoc (generation-only vs whole-process) from the
    # sidecar CSV. The reported joules still come from the dedicated generation
    # window sampler below, so enabling this changes no reported number.
    # give_up_after=0: the tracer is context, not a headline — it keeps
    # retrying through an outage so a transient NVML hiccup does not truncate
    # the whole-run sidecar after the window has already passed.
    tracer = None
    sampler = None
    phases = {}
    result = None
    _ensure_repo_on_path()
    from adapters import REFERENCE_ENGINE, verify as adapter_verify
    from adapters.transformers_adapter import DEFAULT_PROMPT_TEXT

    use_cached_decode = (
        callable(getattr(adapter, "prepare_decode", None))
        and callable(getattr(adapter, "decode_cached_step", None))
    )
    eng_name = str(getattr(adapter, "engine_name", "") or "").strip()
    if not eng_name:
        raise ValueError(
            "adapter %s must declare a non-empty engine_name (see docs/backends.md)"
            % type(adapter).__name__
        )
    if eng_name != REFERENCE_ENGINE and precision in ("NF4", "INT8"):
        raise ValueError(
            "non-reference engine %r cannot use bitsandbytes reference-stack "
            "precision label %r (Protocol §4.3.2 relabelling ban; use FP16 or "
            "a backend-native precision label)" % (eng_name, precision)
        )
    try:
        if trace:
            t_sampler = PowerSampler(handle, hz=pace_hz, give_up_after=0)
            t_sampler.start()
            tracer = t_sampler
            phases["trace_start_s"] = 0.0
            phases["load_start_s"] = tracer.elapsed()

        adapter.load(model_name, precision)
        if tracer:
            phases["model_ready_s"] = tracer.elapsed()

        if use_cached_decode:
            # Decode-only protocol: prefill the prompt once (outside the sampler
            # window), then decode from its KV cache. Warm-up uses the same cached
            # path as the measured loop so its kernels are the ones warmed.
            context_length = adapter.prepare_decode(
                DEFAULT_PROMPT_TEXT, context_length, batch_size)
            for _ in range(warmup):
                adapter.decode_cached_step(tokens)
            if callable(getattr(adapter, "rewind_cache", None)):
                adapter.rewind_cache()
        else:
            # Acceptance A2 (docs/backends.md): non-reference adapters must
            # expose a tokenizer with encode() for runner-authoritative token
            # re-verification — fail closed rather than silently skipping A2.
            tok = getattr(adapter, "tokenizer", None)
            if tok is None or not callable(getattr(tok, "encode", None)):
                raise RuntimeError(
                    "non-reference adapter %r lacks tokenizer.encode required "
                    "for runner-authoritative A2 token verification" % eng_name
                )
            # Acceptance A5: clamp to adapter max context (if declared) and fit
            # the prompt so the recorded context_length matches what ran.
            max_ctx = getattr(adapter, "max_context_length", None)
            if max_ctx is None:
                max_ctx = getattr(getattr(getattr(adapter, "model", None),
                                          "config", None),
                                  "max_position_embeddings", None)
            if max_ctx and context_length > max_ctx:
                print("[ecocompute-mlcube] context_length=%d exceeds the adapter "
                      "maximum (%d); clamping to %d" % (context_length, max_ctx, max_ctx),
                      file=sys.stderr)
                context_length = int(max_ctx)
            fitted_prompt, context_length = _fit_generic_prompt(
                tok, DEFAULT_PROMPT_TEXT, context_length)
            prompts = [fitted_prompt] * int(batch_size)
            for _ in range(warmup):
                adapter.generate(prompts, tokens)
        adapter.synchronize()
        if tracer:
            phases["warmup_end_s"] = tracer.elapsed()

        if tracer:
            phases["measure_start_s"] = tracer.elapsed()
        w_sampler = PowerSampler(
            handle, hz=pace_hz,
            temp_reader=lambda: _read_gpu_temperature(pynvml, handle))
        w_sampler.start()
        sampler = w_sampler
        t0 = time.monotonic()
        total_new = 0
        for _ in range(iterations):
            if use_cached_decode:
                new_tokens = adapter.decode_cached_step(tokens)
            else:
                gen = adapter.generate(prompts, tokens)
                # Runner-authoritative token cross-check (acceptance A2,
                # docs/backends.md): re-tokenize non-reference engine outputs.
                mismatches = adapter_verify.check_generated_tokens(
                    tok, gen.texts, gen.new_tokens)
                if mismatches:
                    raise RuntimeError(
                        "token_count_mismatch: %s" % mismatches[0].detail)
                new_tokens = gen.new_tokens
            total_new += new_tokens
            if sampler.error:
                # Telemetry died mid-window; stop burning GPU time on a run
                # that can no longer produce a valid integral.
                break
        adapter.synchronize()
        wall = time.monotonic() - t0
        sampler.stop()
        if tracer:
            phases["measure_end_s"] = tracer.elapsed()

        # Thermal: read the end temperature and take the peak over every
        # in-window reading (the sampler's temperature samples included), so
        # the block reports a temperature the sensor actually observed.
        temp_end = _read_gpu_temperature(pynvml, handle)
        peak_readings = [v for v in (temp_start, temp_end) if v is not None]
        peak_readings.extend(c for _, c in sampler.temps)
        temp_peak = max(peak_readings) if peak_readings else None

        if sampler.error or len(sampler.samples) < 2:
            raise PowerUnsupportedError(
                sampler.error or "NVML returned too few power samples to integrate energy")

        joules = sampler.energy_joules()

        # Quality is scored only now, with the sampler stopped: a forward pass inside
        # the window would be charged to the decode measurement. Non-Transformers
        # adapters without a compatible forward pass omit quality rather than
        # fabricating one (docs/backends.md).
        quality_result = None
        if quality and getattr(adapter, "model", None) is not None and getattr(adapter, "tokenizer", None) is not None and getattr(adapter, "torch", None) is not None:
            if tracer:
                phases["quality_start_s"] = tracer.elapsed()
            t_q = time.monotonic()
            try:
                quality_result = perplexity(adapter.model, adapter.tokenizer, quality["text"], adapter.torch,
                                            seq_len=quality.get("seq_len") or DEFAULT_QUALITY_SEQ_LEN)
                quality_result["seconds"] = round(time.monotonic() - t_q, 2)
            except Exception as e:  # OOM, unsupported head, anything — energy still stands
                quality_result = {"error": "%s: %s" % (type(e).__name__, str(e).splitlines()[0])}
                print("[ecocompute-mlcube] quality probe failed (%s); the energy "
                      "measurement is unaffected" % quality_result["error"], file=sys.stderr)
            if tracer:
                phases["quality_end_s"] = tracer.elapsed()

        result = {
            "gpu_name": gpu_name,
            "context_length": context_length,  # effective value, after any clamp
            "quality": quality_result,
            "total_energy_joules": round(joules, 3),
            "tokens_generated": total_new,
            "energy_per_token_mj": round(joules / total_new * 1000.0, 3) if total_new else None,
            "avg_power_watts": round(sampler.avg_watts(), 1),
            "throughput_tokens_per_s": round(total_new / wall, 1) if wall else None,
            "wall_seconds": round(wall, 3),
            "dropped_samples": sampler.dropped,
            # The ACHIEVED rate over this arm's window (protocol 4.1.2 requires
            # the report to record it, not the requested rate). The report
            # declares the lower arm's value; the validator re-derives both
            # from the sidecar timestamps.
            "sample_rate_achieved_hz": _achieved_sample_rate_hz(sampler.samples),
            "thermal": {
                "mode": thermal_mode,
                "basis": "measured" if temp_start is not None else "unavailable",
                "warmup_runs": warmup,
                # Protocol 4.6.2 enforced cooldown: the actual wait before this
                # arm, and whether the card actually returned to its idle
                # reference (a timed-out wait is recorded as such, not hidden;
                # null = no enforced wait ran, e.g. no idle reference to
                # converge to, or --cooldown_max_s 0).
                "cooldown_s": cooldown["waited_s"],
                "cooldown_converged": cooldown["converged"],
                "temperature_start_c": temp_start,
                "temperature_steady_c": None,  # steady detection not implemented; excused by the honest false below (4.6.4)
                "temperature_end_c": temp_end,
                "temperature_peak_c": temp_peak,
                # The container never verifies steady state, so it never claims
                # it: false is the honest value and a valid one (only
                # fabrication fails validation).
                "steady_state_reached": False,
            },
        }
        if eng_name != REFERENCE_ENGINE:
            result["engine"] = _build_engine_provenance(adapter, eng_name)
    finally:
        cleanup_errors = []
        if sampler is not None:
            try:
                sampler.stop()
            except Exception as exc:
                cleanup_errors.append(("sampler.stop", exc))
        if tracer is not None:
            try:
                tracer.stop()
            except Exception as exc:
                cleanup_errors.append(("tracer.stop", exc))
        try:
            adapter.close()
        except Exception as exc:
            cleanup_errors.append(("adapter.close", exc))
        if cleanup_errors and sys.exc_info()[0] is None:
            for label, exc in cleanup_errors:
                print("[ecocompute-mlcube] cleanup warning (%s: %s)"
                      % (label, exc), file=sys.stderr)
    # Reached only on success (an exception propagates past here): attach the
    # trace after it has been stopped, so trace_end_s is the real recording end.
    if tracer is not None:
        phases["trace_end_s"] = tracer.elapsed()
        result["power_trace"] = {
            "samples": tracer.samples,
            "phases": phases,
            "dropped_samples": tracer.dropped,
            # The dedicated generation-window sampler's own samples: this is
            # the stream total_energy_joules is computed from, so its sidecar
            # CSV (not the whole-run trace) is the L0 verification target.
            # Its drop count travels separately: the two samplers fail
            # independently, and one count must not overwrite the other.
            "window_dropped_samples": sampler.dropped,
            "window_samples": sampler.samples,
        }
    return result


# ------------------------------------------------------------------- reporting --
QUALITY_NOTE = (
    "Perplexity of this run's model on a fixed vendored text, scored by teacher "
    "forcing after the power sampler stopped, so it costs the energy figure nothing. "
    "Only delta_vs_fp16_pct is meaningful: the absolute value depends on this text "
    "and this tokenizer and is not comparable with published WikiText numbers. "
    "Perplexity is a proxy for language-model damage, not a downstream-task "
    "quality guarantee."
)

POWER_TRACE_NOTE = (
    "Raw NVML GPU-package power samples of the whole run, written to sidecar CSV "
    "files (columns t_s, power_w; t_s is seconds on that file's own trace clock). "
    "The trace starts BEFORE the model is loaded, so the measurement window can be "
    "re-cut post hoc — unlike every bitsandbytes report published before schema 1.3, "
    "which kept only aggregates and could not be re-windowed. The reported "
    "total_energy_joules is unchanged by this option."
)

# Session facts that travel with the measured thermal block (protocol 4.6.2):
# main() randomizes the arm order by default and runs an enforced cooldown to
# idle before every arm; both outcomes land in the block. A caller that builds
# a report without those facts gets the fixed-order fallback below — the old
# behaviour, disclosed as the deviation it is.
ARM_ORDER_UNRECORDED = ("fixed: target precision first, then the FP16 baseline "
                        "(caller did not run a randomized session)")
THERMAL_FALLBACK_NOTE = (
    "Arm order is fixed, a disclosed deviation from 4.6.2 randomization: this "
    "report was assembled without the randomized-session facts (the container "
    "randomizes by default). The container does not verify steady state "
    "(steady_state_reached: false is the honest value, not a claim the "
    "container is entitled to make; an operator who verified a steady plateau "
    "externally may annotate the report)."
)


def build_quality(p, measured, fp16_measured):
    """Assemble the optional `quality` block from whatever the probe returned.

    Both the quantized run and its FP16 baseline score the same bytes in the same
    process, so the delta isolates the quantization kernel. If either side is
    missing the block still records what was measured, rather than a delta against
    an unknown baseline.
    """
    q = (measured or {}).get("quality")
    if not q:
        return None
    corpus = (p.get("quality_corpus") or {}) or None
    if q.get("error"):
        return {"metric": "perplexity", "basis": "unavailable", "corpus": corpus,
                "error": q["error"], "note": QUALITY_NOTE}
    out = {
        "metric": "perplexity",
        "basis": "measured",
        "value": q["perplexity"],
        "mean_nll": q["mean_nll"],
        "tokens_evaluated": q["tokens_evaluated"],
        "windows": q["windows"],
        "seq_len": q["seq_len"],
        "corpus": corpus,
        "note": QUALITY_NOTE,
    }
    base = ((fp16_measured or {}).get("quality") or {}).get("perplexity")
    if base:
        out["fp16_value"] = base
        out["delta_vs_fp16_pct"] = round((q["perplexity"] - base) / base * 100.0, 3)
    elif p["precision"] != "FP16":
        out["delta_note"] = ("no FP16 perplexity from this run, so no delta: an "
                             "absolute perplexity alone says nothing about the "
                             "quantization")
    return out


def write_power_trace_csv(path, samples):
    """Dump (t_seconds, watts) samples as a two-column CSV sidecar."""
    with open(path, "w", newline="") as f:
        f.write("t_s,power_w\n")
        for t, w in samples:
            f.write("%.3f,%.3f\n" % (t, w))


def verify_sidecar_block(csv_path, phases=None, full_window=False):
    """L0 verifiability fields, recomputed from the CSV *as written on disk*.

    The digest, window indices and integral are all derived by reading the
    sidecar file back, never from the in-memory samples: timestamps are
    captured already rounded to the %.3f the CSV writes and watts are
    milliwatt-quantized, so the on-disk values and the in-memory values are
    the same floats and a third party holding the CSV reproduces every number
    bit-for-bit.

    Two modes:
    - full_window=True: the whole file IS the measurement window (the
      dedicated generation-window sampler's own CSV). The integral is then
      the exact same computation that produced total_energy_joules — the
      reader re-derives the reported headline, round(value, 3) == it.
    - phases given: slice [measure_start_s, measure_end_s] out of a
      whole-run trace (with a half-millisecond tolerance for timestamp
      rounding). The integral is then an independent re-cut, NOT the
      headline: the whole-run stream and the dedicated sampler are two
      unsynchronized streams at the same nominal pacing rate, so their
      window integrals differ by sampling-phase noise.
    """
    with open(csv_path, "rb") as f:
        raw = f.read()
    block = {
        "sha256": hashlib.sha256(raw).hexdigest(),
        # file size in bytes: distinguishes a truncated download (size
        # mismatch) from a tampered file (digest mismatch at equal size)
        "bytes": len(raw),
    }
    ts, ws = [], []
    with open(csv_path, "r") as f:
        next(f)  # header
        for line in f:
            if not line.strip():
                continue
            t, w = line.split(",")
            ts.append(float(t))
            ws.append(float(w))
    if full_window:
        if len(ts) < 2:
            return block
        first, last = 0, len(ts) - 1
    else:
        lo, hi = (phases or {}).get("measure_start_s"), (phases or {}).get("measure_end_s")
        if lo is None or hi is None:
            return block
        tol = 5e-4  # timestamps are written %.3f; allow half a milli-second rounding
        idx = [i for i, t in enumerate(ts) if lo - tol <= t <= hi + tol]
        if len(idx) < 2:
            return block
        first, last = idx[0], idx[-1]
    # Same expression and operand order as PowerSampler.energy_joules(), so
    # full-window integrals match the headline computation bit-for-bit.
    value = 0.0
    for i in range(first, last):
        value += (ws[i] + ws[i + 1]) / 2.0 * (ts[i + 1] - ts[i])
    block["sample_window"] = {"first_sample": first, "last_sample": last}
    block["integral"] = {
        # Versioned algorithm identifier, not prose: two independent
        # implementations must agree on one machine-readable rule (the
        # prose explanation lives in `note` and in the schema description).
        "rule": "trapezoid-csv-v1",
        "value": round(value, 6),
        "unit": "joules",
        "note": ("trapezoid over the in-window samples: per-pair dt from the "
                 "CSV timestamps, no endpoint interpolation, no left/right "
                 "Riemann shortcut; recomputed from the sidecar CSV as "
                 "written on disk, so any reader can re-derive it "
                 "bit-for-bit. Sample indices are 0-based data rows (row 0 "
                 "= first row after the header) and inclusive at both "
                 "ends. Watts are milliwatt-quantized at capture, so the "
                 "%.3f quantization floor is about ±0.3 W·s per 600 s "
                 "window — a re-derivation matching the headline inside "
                 "that floor is expected, not a bug" +
                 ("; this is the same integration that produced "
                  "total_energy_joules — round to 3 decimals to compare"
                  if full_window else
                  "; an independent re-cut of the whole-run trace, not the "
                  "source of the reported energy (two unsynchronized streams "
                  "differ by sampling-phase noise)")),
    }
    return block


def build_power_trace_block(files, sample_rate_hz):
    """Assemble the optional `power_trace` block (schema 1.3).

    ``files`` is a list of per-run sidecar descriptors: role (primary |
    fp16_baseline), precision, file name, sample count, dropped count and the
    phase markers on that file's trace clock.
    """
    return {
        "format": "csv",
        "columns": ["t_s", "power_w"],
        "sample_rate_hz": round(float(sample_rate_hz), 3),
        "window": "generation",
        # Machine-readable production stamp (schema 1.3-r7): present means
        # every file below was digest-verified at write time, so a missing
        # sha256 on a 1.3-r7 record is a defect, not a pre-L0 record.
        "l0_revision": "1.3-r7",
        "window_note": (
            "reported energy = trapezoidal integral of a dedicated sampler running "
            "within [phases.measure_start_s, phases.measure_end_s] (decode-only: "
            "the prompt is prefilled once before the window and each iteration "
            "decodes from the cached KV prefix; prefill, model load, "
            "quantization and warm-up excluded; idle power not subtracted). "
            "That sampler's own samples are dumped to the "
            "stream=measure_window sidecar, which carries the sha256/bytes/"
            "sample_window/integral fields: the reported figure is re-derivable "
            "from that file bit-for-bit. The whole-run trace (stream=whole_run) spans the run "
            "from before model load, so generation-only and whole-process "
            "windows can both be re-cut from it without re-running; its integral "
            "is an independent re-cut, not the reported figure (two "
            "unsynchronized streams differ by sampling-phase noise)"
        ),
        "files": files,
        "note": POWER_TRACE_NOTE,
    }


def _build_thermal_block(p, measured, amd_gpu):
    """Assemble the `thermal` block for the report.

    If the measurement succeeded and returned thermal data, use it. Otherwise
    (AMD fallback, dry run, measurement failure) return an "unavailable" block.
    """
    thermal_mode = p.get("thermal_mode", "cold")
    warmup_runs = int(p.get("warmup", 2))

    if measured and measured.get("thermal"):
        t = measured["thermal"]
        return {
            "mode": t.get("mode", thermal_mode),
            "basis": t.get("basis", "measured"),
            "warmup_runs": warmup_runs,
            "cooldown_s": t.get("cooldown_s"),
            "cooldown_converged": t.get("cooldown_converged"),
            "temperature_start_c": t.get("temperature_start_c"),
            "temperature_steady_c": t.get("temperature_steady_c"),
            "temperature_end_c": t.get("temperature_end_c"),
            "temperature_peak_c": t.get("temperature_peak_c"),
            "steady_state_reached": t.get("steady_state_reached"),
            # Session-level facts (main() picks the arm order and runs the
            # cooldowns), attached to the measured dict there; the fallbacks
            # disclose the fixed-order deviation for direct build_report calls.
            "arm_order": t.get("arm_order", ARM_ORDER_UNRECORDED),
            "note": t.get("note", THERMAL_FALLBACK_NOTE),
        }

    # No measurement (AMD, dry run, or failure): thermal unavailable
    return {
        "mode": thermal_mode,
        "basis": "unavailable",
        "warmup_runs": warmup_runs,
        "cooldown_s": None,
        "cooldown_converged": None,
        "temperature_start_c": None,
        "temperature_steady_c": None,
        "temperature_end_c": None,
        "temperature_peak_c": None,
        "steady_state_reached": None,
        "note": ("no on-device measurement was performed" +
                 (" (AMD GPU detected)" if amd_gpu else
                  " (dry run or measurement failed)")),
    }


def _report_sample_rate_hz(p, measured, fp16_measured):
    """The ACHIEVED rate to declare in the report (protocol 4.1.2: achieved,
    not requested). Conservative across arms — the lowest window's achieved
    rate — so no arm's sidecar sits below the declared number. Fractional:
    the achieved value is recorded, never rounded up to the 10 Hz floor.
    Falls back to the requested rate only for report shapes with no on-device
    arm."""
    rates = [m.get("sample_rate_achieved_hz") for m in (measured, fp16_measured)
             if m and m.get("sample_rate_achieved_hz")]
    if rates:
        # No integer rounding: 9.6 must not be declared as 10 (that would
        # launder a sub-floor run past 4.1.2), and 9.4 must not be turned
        # into a schema-invalid 9. Record the achieved value as measured.
        rate = round(min(rates), 3)
        if rate < 10:
            print("[ecocompute-mlcube] ACHIEVED sample rate %.3f Hz is below "
                  "protocol 4.1.2's 10 Hz floor; the report records it "
                  "honestly and tools/validate.py will flag the report."
                  % rate, file=sys.stderr)
        return rate
    return float(p.get("sample_rate_hz", 10))


def build_report(p, measured, ref, fp16_measured=None, measure_error=None,
                 amd_gpu=None, fp16_error=None):
    arch = norm_arch(p["gpu_arch"])
    scenario = "SingleStream" if int(p["batch_size"]) == 1 else "Offline"
    window_class = ("decode-only" if measured
                    else "legacy-generation-window")
    if measured:
        window_note = (
            "decode-only window: the prompt is prefilled once per arm "
            "before the sampler starts and each measured iteration decodes "
            "from that cached KV prefix - prefill, model load, quantization "
            "and warm-up excluded (protocol v1.2 4.4); idle power is not "
            "subtracted"
        )
    else:
        window_note = (
            "legacy generation-window reference: the value is read from the "
            "published v1.1.0 anchors and reference curves, which re-prefilled "
            "the prompt inside every measured iteration and included that "
            "prefill energy (protocol v1.1 4.4; legacy generation-window class, "
            "a separate comparability class from decode-only measurements, "
            "protocol v1.2 4.4); no on-device measurement"
        )
    report = {
        "schema_version": SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "benchmark": "ecocompute-energy-methodology",
        "follows_mlcommons_energy_reporting_conventions": True,
        "certified_benchmark_result": False,
        "scenario": scenario,
        "scenario_note": (
            "Nominal label derived from batch size (1 -> SingleStream, else Offline). "
            "This is NOT enforced by MLPerf LoadGen: the container runs its own "
            "warmup/iterations loop and does not apply LoadGen timing constraints, so "
            "results are a supplemental energy methodology, not a certified benchmark."
        ),
        "timestamp_utc": datetime.datetime.now(
            datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        "system_under_test": {
            "gpu": (measured or {}).get("gpu_name") or p.get("amd_gpu_name")
                   or REFERENCE["gpu_label"].get(arch, p["gpu_arch"]),
            "gpu_arch": arch or p["gpu_arch"],
            "accelerator_count": 1,
            "host": platform.platform(),
        },
        "workload": {
            "model_name": p["model_name"],
            "params_b": p.get("params_b"),
            "precision": p["precision"],
            "batch_size": int(p["batch_size"]),
            # The generation loop always decodes greedily (do_sample=False in
            # measure_once); sampling decoding is a protocol 4.8 MAY that would
            # need its own label. Recorded so the fact travels with the claim.
            "decoding": "greedy",
            # When a measurement ran, record what was actually measured: the
            # value may have been clamped to the model's maximum.
            "context_length": int((measured or {}).get("context_length")
                                  or p.get("context_length", 2048)),
        },
        "measurement": {
            "method": ("NVML on-device power sampling" if measured
                       else "reference estimate from published dataset (no on-device measurement)"),
            "sample_rate_hz": _report_sample_rate_hz(p, measured, fp16_measured),
            # 4.4: the window definition MUST travel with every energy claim.
            "window": "generation",
            "window_class": window_class,
            "window_note": window_note,
            "tokens_per_run": int(p.get("tokens", 256)),
            "iterations": int(p.get("iterations", 10)),
            "warmup": int(p.get("warmup", 2)),
            "iterations_note": (
                "Decode iterations within one run, not independent trials: a single "
                "report is n=1 however high this is."
            ),
        },
        "thermal": _build_thermal_block(p, measured, amd_gpu),
        "software": collect_software(compare_pins=bool(measured)),
        "provenance": {
            "tool": "https://quantenergy.tech",
            # The main dataset a report is compared with / pooled into.
            "dataset_doi": "10.5281/zenodo.24709376",
            # The archived rows the no-GPU reference curves are built from
            # (v1.1.0 seed rows; they are also part of the v1.2.0 record).
            "reference_values_doi": "10.5281/zenodo.19647290",
            "rtx4090_deep_dive_doi": "10.5281/zenodo.22037483",
            "rtx5090_deep_dive_doi": "10.5281/zenodo.22855133",
            "paper_ssrn": "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6854700",
            "code": "https://github.com/hongping-zh/ecocompute-mlcube",
            # Container identity, injected at image build time (Dockerfile
            # ARG -> ENV). The registry tag is a moving label: `0.1.0` is
            # re-pushed on every release, so a bare tag cannot identify the
            # code a report was produced by. These two fields can.
            # Traceability, not endorsement: whoever runs the build stamps
            # these values, so anyone can rebuild an image with arbitrary
            # strings; external anchoring is the follow-up RFC (TECHNICAL.md).
            # A bare local run (no Docker build) has no identity to vouch
            # for and must say so honestly rather than pretending.
            "code_commit": os.environ.get("ECOMPUTE_CODE_COMMIT", "unavailable"),
            "image": os.environ.get("ECOMPUTE_IMAGE_REF", "unavailable"),
        },
        "notice": (
            "Not a certified benchmark result. Energy reported in an MLCommons-style "
            "format. MLCOMMONS, MLPERF, and MLCUBE are trademarks of MLCommons "
            "Association, referenced here nominatively."
        ),
    }
    # Offline semantics: with batch > 1, tokens_per_run is PER SEQUENCE —
    # each decode iteration generates tokens_per_run * batch_size new tokens
    # (tokens_generated records the total). The note keeps energy_per_token_mj
    # from being misread as per-sequence cost.
    if int(p["batch_size"]) > 1:
        report["measurement"]["tokens_per_run_note"] = (
            "tokens_per_run is per sequence; each decode iteration generates "
            "tokens_per_run x batch_size new tokens in total (see tokens_generated); "
            "energy_per_token_mj is amortized over the total"
        )
    if measured:
        report["measurement_source"] = "direct-nvml"
        report["results"] = {
            "total_energy_joules": measured["total_energy_joules"],
            "tokens_generated": measured["tokens_generated"],
            "energy_per_token_mj": measured["energy_per_token_mj"],
            "avg_power_watts": measured["avg_power_watts"],
            "throughput_tokens_per_s": measured["throughput_tokens_per_s"],
            "basis": "measured",
        }
        if fp16_measured and measured["energy_per_token_mj"]:
            base = fp16_measured["energy_per_token_mj"]
            report["results"]["fp16_energy_per_token_mj"] = base
            # Keep the FP16 arm's two components, not just its product: with
            # both arms' power and throughput the delta can be re-derived as
            # (P_q/P_fp16) * (T_fp16/T_q) - 1 and read as a power effect vs a
            # throughput effect, instead of taking vs_fp16_energy_pct on faith.
            report["results"]["fp16_avg_power_watts"] = fp16_measured.get(
                "avg_power_watts")
            report["results"]["fp16_throughput_tokens_per_s"] = fp16_measured.get(
                "throughput_tokens_per_s")
            report["results"]["vs_fp16_energy_pct"] = round(
                (measured["energy_per_token_mj"] - base) / base * 100.0, 1)
        # 4.6.2 per-arm record: thermal.cooldown_* describe the primary arm;
        # the baseline arm's enforced cooldown travels next to its energy and
        # throughput numbers, so "per arm" holds in the report itself.
        fp16_thermal = (fp16_measured or {}).get("thermal") or {}
        if fp16_thermal.get("cooldown_s") is not None:
            report["results"]["fp16_cooldown_s"] = fp16_thermal["cooldown_s"]
        if "cooldown_converged" in fp16_thermal:
            # null (no enforced wait ran) travels as null, never as false:
            # false is reserved for a wait that timed out.
            report["results"]["fp16_cooldown_converged"] = (
                None if fp16_thermal["cooldown_converged"] is None
                else bool(fp16_thermal["cooldown_converged"]))
        if fp16_error and not fp16_measured:
            # The baseline arm failed after the primary arm succeeded: the
            # measurement stands, the missing comparison is disclosed here
            # (and the validator grades the report as missing its baseline,
            # never as conformant).
            report["results"]["fp16_baseline_error"] = fp16_error
        quality = build_quality(p, measured, fp16_measured)
        if quality:
            report["quality"] = quality
        if measured.get("engine"):
            report["engine"] = measured["engine"]
    else:
        if measure_error:
            source = "ecocompute-dataset (on-device measurement failed)"
            note = ("On-device NVML measurement could not run on this GPU/driver "
                    f"({measure_error}) — values derived from the published EcoCompute "
                    "measurements, not a fresh on-device measurement.")
        elif amd_gpu:
            source = "ecocompute-dataset (AMD GPU detected, NVML is NVIDIA-only)"
            note = ("AMD GPU detected (%s) — NVML power telemetry works only on "
                    "NVIDIA GPUs, so no on-device measurement was attempted, and "
                    "no EcoCompute reference exists for AMD (borrowing an NVIDIA "
                    "curve would be a cross-vendor extrapolation). Energy values "
                    "are reported as unavailable. Native ROCm telemetry is "
                    "tracked at %s — comment your card model and ROCm version "
                    "there to help prioritise it. If this host is actually an "
                    "NVIDIA card (e.g. ROCm-built PyTorch on NVIDIA hardware), "
                    "please report the misdetection on the same issue."
                    % (amd_gpu, ROCM_TELEMETRY_ISSUE))
        else:
            source = "ecocompute-dataset (no local GPU)"
            note = ("No local NVIDIA GPU detected — values derived from the published "
                    "EcoCompute measurements, not a fresh on-device measurement.")
        report["measurement_source"] = source
        report["results"] = {
            "energy_per_token_mj": ref["energy_per_token_mj"],
            "fp16_energy_per_token_mj": ref["fp16_energy_per_token_mj"],
            "vs_fp16_energy_pct": ref["vs_fp16_energy_pct"],
            "basis": ref["basis"],
            "note": note,
        }
    if amd_gpu:
        # Schema types nvidia_driver as a string; on an AMD host it must be
        # absent, never null.
        report["software"].pop("nvidia_driver", None)
    return report


def load_params(args):
    p = {}
    if args.parameters_file and os.path.exists(args.parameters_file):
        import yaml
        with open(args.parameters_file) as f:
            p = yaml.safe_load(f) or {}
    # --model is an alias for --model_name (docker-run / dev convenience)
    if getattr(args, "model", None):
        p["model_name"] = args.model
    for k in ("model_name", "precision", "gpu_arch", "backend"):
        if getattr(args, k, None):
            p[k] = getattr(args, k)
    for k in ("batch_size", "params_b", "tokens", "iterations", "warmup",
              "sample_rate_hz", "context_length", "quality_seq_len"):
        v = getattr(args, k, None)
        if v is not None:
            p[k] = v
    if getattr(args, "thermal_mode", None):
        p["thermal_mode"] = args.thermal_mode
    if getattr(args, "arm_order", None):
        p["arm_order"] = args.arm_order
    if getattr(args, "cooldown_max_s", None) is not None:
        p["cooldown_max_s"] = args.cooldown_max_s
    if getattr(args, "quality_text", None):
        p["quality_text"] = args.quality_text
    if getattr(args, "no_quality_probe", False):
        p["quality_probe"] = False
    if getattr(args, "power_trace", False):
        p["power_trace"] = True
    p.setdefault("model_name", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    p.setdefault("backend", "transformers")
    p.setdefault("precision", "NF4")
    p.setdefault("gpu_arch", "auto")
    p.setdefault("batch_size", 1)
    p.setdefault("tokens", 256)
    p.setdefault("iterations", 10)
    p.setdefault("warmup", 2)
    p.setdefault("sample_rate_hz", 10)
    p.setdefault("params_b", None)
    p.setdefault("quality_probe", True)
    p.setdefault("quality_seq_len", DEFAULT_QUALITY_SEQ_LEN)
    p.setdefault("power_trace", False)
    p.setdefault("thermal_mode", "cold")
    p.setdefault("arm_order", "randomized")
    p.setdefault("cooldown_max_s", DEFAULT_COOLDOWN_MAX_S)
    return p


# ------------------------------------------------------------------ validation --
SCHEMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "schema", "energy.schema.json")

_JSON_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool,
               "integer": int, "number": (int, float), "null": type(None)}
_BUILTIN_ASSERTION_KEYWORDS = frozenset({
    "type", "const", "enum", "minimum", "pattern", "minLength", "required",
    "properties", "additionalProperties", "items", "allOf", "if", "then", "else"})
_BUILTIN_ANNOTATION_KEYWORDS = frozenset({
    "$schema", "$id", "title", "description", "default", "examples", "$comment"})


def _builtin_json_equal(a, b):
    """JSON Schema equality: bool is not a number (1 != true), arrays and
    objects compare element-wise."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return (a.keys() == b.keys()
                and all(_builtin_json_equal(a[k], b[k]) for k in a))
    if isinstance(a, list) and isinstance(b, list):
        return (len(a) == len(b)
                and all(_builtin_json_equal(x, y) for x, y in zip(a, b)))
    return type(a) is type(b) and a == b


def _check_against_schema(node, schema, path=""):
    """Dependency-free draft-07 subset check covering every construct in
    schema/energy.schema.json: type/const/enum/minimum/pattern/minLength/
    required/properties/additionalProperties/items/allOf/if-then-else.

    Only used when the `jsonschema` package is absent, so the runtime image does
    not have to carry it. An assertion keyword this checker does not implement
    is reported as an error instead of being waved through, so extending the
    schema can never silently relax the fallback.
    """
    errors = []
    loc = path or "<root>"
    unknown = set(schema) - _BUILTIN_ASSERTION_KEYWORDS - _BUILTIN_ANNOTATION_KEYWORDS
    if unknown:
        errors.append("%s: builtin checker does not support schema keyword(s) %s"
                      % (loc, ", ".join(sorted(unknown))))
    types = schema.get("type")
    if types:
        names = [types] if isinstance(types, str) else list(types)
        allowed = []
        for name in names:
            t = _JSON_TYPES.get(name)
            allowed.extend(t if isinstance(t, tuple) else [t] if t else [])
        allowed = tuple(allowed)
        # bool is a subclass of int in Python; JSON Schema treats them as distinct.
        if not isinstance(node, allowed) or (isinstance(node, bool) and bool not in allowed):
            return ["%s: expected %s, got %s" % (loc, types, type(node).__name__)]
    if "const" in schema and not _builtin_json_equal(node, schema["const"]):
        errors.append("%s: must be %r, got %r" % (path, schema["const"], node))
    if "enum" in schema and not any(_builtin_json_equal(node, e) for e in schema["enum"]):
        errors.append("%s: %r not in %s" % (path, node, schema["enum"]))
    if ("minimum" in schema and isinstance(node, (int, float))
            and not isinstance(node, bool) and node < schema["minimum"]):
        errors.append("%s: %s below minimum %s" % (path, node, schema["minimum"]))
    if isinstance(node, str):
        if "minLength" in schema and len(node) < schema["minLength"]:
            errors.append("%s: shorter than minLength %s" % (loc, schema["minLength"]))
        if "pattern" in schema and re.search(schema["pattern"], node) is None:
            errors.append("%s: %r does not match pattern %r"
                          % (loc, node, schema["pattern"]))
    if isinstance(node, dict):
        for key in schema.get("required", []):
            if key not in node:
                errors.append("%s: missing required field '%s'" % (loc, key))
        properties = schema.get("properties", {})
        for key, sub in properties.items():
            if key in node:
                errors += _check_against_schema(node[key], sub,
                                                "%s.%s" % (path, key) if path else key)
        extra = schema.get("additionalProperties")
        if isinstance(extra, dict):
            for key, value in node.items():
                if key not in properties:
                    errors += _check_against_schema(value, extra,
                                                    "%s.%s" % (path, key) if path else key)
        elif extra is False:
            for key in node:
                if key not in properties:
                    errors.append("%s: additional property '%s' is not allowed"
                                  % (loc, key))
    if isinstance(node, list) and isinstance(schema.get("items"), dict):
        for i, value in enumerate(node):
            errors += _check_against_schema(value, schema["items"], "%s[%d]" % (path, i))
    for sub in schema.get("allOf", []):
        errors += _check_against_schema(node, sub, path)
    if "if" in schema:
        if not _check_against_schema(node, schema["if"], path):
            if "then" in schema:
                errors += _check_against_schema(node, schema["then"], path)
        elif "else" in schema:
            errors += _check_against_schema(node, schema["else"], path)
    return errors


def validate_report(report, schema_path=SCHEMA_PATH):
    """Check the report against the shipped schema -> (ok, validator, detail).

    ok is None when the schema file is not available next to the entrypoint.
    """
    try:
        with open(schema_path) as f:
            schema = json.load(f)
    except Exception as e:
        return None, "none", "schema unavailable (%s)" % e
    try:
        import jsonschema
    except ImportError:
        errors = _check_against_schema(report, schema)
        return (not errors), "builtin", "; ".join(errors[:4])
    try:
        jsonschema.validate(report, schema)
    except jsonschema.ValidationError as e:
        return False, "jsonschema", e.message
    return True, "jsonschema", ""


def gpu_available():
    try:
        import pynvml  # noqa: F401
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def resolve_arch(p):
    """Fill in `gpu_arch` when it is missing or "auto" by asking NVML which card
    this is, so a zero-flag run cannot mislabel the architecture. An explicit
    value always wins, and an unrecognised card is recorded by its NVML name
    rather than guessed into a family."""
    requested = str(p.get("gpu_arch") or "").strip()
    if requested and requested.lower() != "auto":
        return
    name = probe_gpu_name()
    detected = detect_arch(name)
    if detected:
        p["gpu_arch"] = detected
        print("[ecocompute-mlcube] gpu_arch=auto -> '%s' (NVML device name: %s)"
              % (detected, name))
        return
    p["gpu_arch"] = name or "unknown"
    print("[ecocompute-mlcube] gpu_arch=auto could not be mapped to a known "
          "architecture (NVML name: %s). The measurement itself is unaffected; "
          "pass --gpu_arch to compare it against a fitted curve."
          % (name or "unavailable"), file=sys.stderr)


def resolve_quality(p):
    """Load the evaluation text once, for both the quantized run and its FP16
    baseline. A text that cannot be read disables the probe rather than the run."""
    if not p.get("quality_probe", True):
        return None
    try:
        loaded = load_quality_text(p.get("quality_text"))
    except OSError as e:
        print("[ecocompute-mlcube] quality probe disabled: cannot read the evaluation "
              "text (%s)" % e, file=sys.stderr)
        return None
    p["quality_corpus"] = loaded["corpus"]
    loaded["seq_len"] = int(p.get("quality_seq_len") or DEFAULT_QUALITY_SEQ_LEN)
    return loaded


def run(args):
    p = load_params(args)
    # Validate backend selection up front (lazy import; rejects unknown or
    # unimplemented backend names before any model download or fallback).
    selected_adapter = _load_adapter(p["backend"])
    selected_engine = str(getattr(selected_adapter, "engine_name", "") or "").strip()
    if not selected_engine:
        raise ValueError(
            "adapter %s must declare a non-empty engine_name (see docs/backends.md)"
            % type(selected_adapter).__name__
        )
    if selected_engine != "transformers" and p["precision"] in ("NF4", "INT8"):
        raise ValueError(
            "backend %r cannot run with bitsandbytes reference-stack precision "
            "label %r (Protocol §4.3.2 relabelling ban; use --precision FP16)"
            % (p["backend"], p["precision"])
        )
    os.makedirs(args.output_dir, exist_ok=True)
    resolve_arch(p)
    amd_gpu = None if args.dry_run else probe_amd_gpu_name()
    if amd_gpu:
        # Never let an explicit NVIDIA class label an AMD host: the fitted
        # energy curves are NVIDIA-only, and borrowing one would be a
        # cross-vendor extrapolation. (The load_params() default is "auto",
        # resolved by resolve_arch() before this point.)
        if p.get("gpu_arch") not in (None, "", "auto", "amd-rocm"):
            print("[ecocompute-mlcube] AMD GPU detected (%s): ignoring gpu_arch=%s "
                  "- the fitted energy curves are NVIDIA-only."
                  % (amd_gpu, p["gpu_arch"]), file=sys.stderr)
        p["gpu_arch"] = "amd-rocm"
        p["amd_gpu_name"] = amd_gpu
        print("[ecocompute-mlcube] AMD GPU detected (%s): NVML power telemetry is "
              "NVIDIA-only, so no on-device measurement is possible; energy values "
              "are reported as unavailable rather than extrapolated from an NVIDIA "
              "curve. Help prioritise native ROCm telemetry (and report "
              "misdetections) at %s" % (amd_gpu, ROCM_TELEMETRY_ISSUE),
              file=sys.stderr)
    arch = norm_arch(p["gpu_arch"])
    if getattr(args, "prefetch", False):
        prefetch_prediction(getattr(args, "api_base", DEFAULT_API_BASE),
                            _effective_params_b(p), arch, p["precision"],
                            int(p["batch_size"]))
    measured = fp16_measured = ref = None
    measure_error = None
    arm_errors = {}
    thermal_mode = getattr(args, "thermal_mode", None) or p.get("thermal_mode", "cold")
    if gpu_available() and not args.dry_run and not amd_gpu:
        # Protocol 4.6.2: a randomized (recorded-seed) arm order and an enforced
        # cooldown to the pre-session idle before every arm. Steady state stays
        # unverified, so 4.6.4's honest steady_state_reached=false remains.
        arm_mode = p.get("arm_order", "randomized")
        cooldown_max_s = int(p.get("cooldown_max_s", DEFAULT_COOLDOWN_MAX_S))
        arm_order, sequence, fp16_first = resolve_arm_order(
            p["precision"], arm_mode, seed=getattr(args, "arm_seed", None))
        print("[ecocompute-mlcube] thermal (protocol 4.6): arm order %s. An enforced "
              "cooldown to the pre-session idle runs before every arm (up to %d s). "
              "Steady state is not verified — steady_state_reached=false is recorded "
              "as the honest value." % (sequence, cooldown_max_s), file=sys.stderr)
        if thermal_mode == "steady":
            print("[ecocompute-mlcube] --thermal_mode steady is a self-declaration: "
                  "nothing in the container detects a plateau, and the report will "
                  "still record steady_state_reached=false — if you verified one "
                  "externally, annotate the report yourself.", file=sys.stderr)
        cooldown_idle = session_idle_reference()
        quality = resolve_quality(p)  # only the measuring path can score quality
        trace = bool(p.get("power_trace"))
        arms = [("primary", p["precision"])]
        if p["precision"] != "FP16":
            arms.append(("fp16", "FP16"))
        if fp16_first:
            arms.reverse()
        # Each arm is independent: a failed FP16 baseline (an OOM is common on
        # 16 GB cards at 7B) must not throw away a successful primary
        # measurement, and a failed primary must not be mislabelled by a
        # baseline-side error. Only the primary arm's failure is a
        # quantization-backend question.
        results = {}
        for role, precision in arms:
            try:
                measure_kwargs = {}
                if p.get("backend", "transformers") != "transformers":
                    measure_kwargs["backend"] = p["backend"]
                results[role] = measure_once(
                    p["model_name"], precision, int(p["batch_size"]),
                    int(p["tokens"]), int(p["iterations"]), int(p["warmup"]),
                    int(p["sample_rate_hz"]), quality=quality, trace=trace,
                    context_length=int(p.get("context_length", 2048)),
                    thermal_mode=thermal_mode, cooldown_idle=cooldown_idle,
                    cooldown_max_s=cooldown_max_s, **measure_kwargs)
            except Exception as e:  # NVML/driver/arch/OOM issue -> per-arm fallback
                arm_errors[role] = str(e)
                if role == "fp16":
                    print(f"[ecocompute-mlcube] FP16 baseline arm failed ({e}). "
                          "The primary measurement stands; the report will carry "
                          "no vs-FP16 baseline (on 16 GB cards, 7B FP16 weights "
                          "not fitting is a common cause).", file=sys.stderr)
                continue
            th = results[role].get("thermal")
            if th:
                # Session facts ride with every arm's block; the report uses
                # the primary arm's copy.
                th["arm_order"] = arm_order
                no_wait_reason = None
                if th.get("cooldown_converged") is None:
                    no_wait_reason = (
                        "cooldown disabled (--cooldown_max_s %d)" % cooldown_max_s
                        if cooldown_max_s <= 0
                        else "no idle reference could be sampled before the session")
                th["note"] = thermal_session_note(
                    sequence,
                    {"waited_s": th.get("cooldown_s"),
                     "converged": th.get("cooldown_converged"),
                     "no_wait_reason": no_wait_reason},
                    thermal_mode)
        measured = results.get("primary")
        fp16_measured = results.get("fp16")
        if measured is None:
            measure_error = arm_errors.get(
                "primary", "the measurement produced no result")
            hint = _quantization_backend_hint(p["precision"])
            if hint:
                measure_error += " — " + hint
            print(f"[ecocompute-mlcube] on-device measurement failed ({measure_error}); "
                  "falling back to published-dataset reference", file=sys.stderr)

    if measured is None:
        card = None
        if not amd_gpu:
            try:
                card = match_card(arch, probe_gpu_name())
            except Exception:
                card = None
        ref = reference_estimate(float(p["params_b"] or _guess_params(p["model_name"])),
                                 arch, p["precision"], card=card)
        if ref is None:
            print(f"[ecocompute-mlcube] no reference for arch={arch} precision={p['precision']}",
                  file=sys.stderr)
            ref = {"energy_per_token_mj": None, "fp16_energy_per_token_mj": None,
                   "vs_fp16_energy_pct": None, "basis": "unavailable",
                   "window_class": "legacy-generation-window"}

    report = build_report(p, measured, ref, fp16_measured,
                          measure_error=measure_error, amd_gpu=amd_gpu,
                          fp16_error=(arm_errors.get("fp16") if measured else None))
    link = share_url(getattr(args, "site", DEFAULT_SITE), report) if getattr(args, "share", False) else None
    if link:
        report["share_url"] = link

    # Power-trace sidecars (schema 1.3, opt-in via --power_trace). Written only
    # for measured runs: the no-GPU reference path has nothing to trace.
    if measured and measured.get("power_trace"):
        specs = [("primary", p["precision"], measured, "power_trace.csv")]
        if fp16_measured and fp16_measured.get("power_trace"):
            specs.append(("fp16_baseline", "FP16", fp16_measured, "power_trace_fp16.csv"))
        trace_files = []
        for role, precision, m, fname in specs:
            td = m["power_trace"]
            base, ext = fname.rsplit(".", 1)
            fname_window = "%s_measure.%s" % (base, ext)
            # Whole-run trace: context for post-hoc window re-cuts. No L0
            # integral claims on it — it is a second, unsynchronized stream.
            whole_csv = os.path.join(args.output_dir, fname)
            write_power_trace_csv(whole_csv, td["samples"])
            descriptor = {
                "role": role,
                "precision": precision,
                "file": fname,
                "stream": "whole_run",
                "samples": len(td["samples"]),
                "dropped_samples": td["dropped_samples"],
                "phases": td["phases"],
            }
            descriptor.update(verify_sidecar_block(whole_csv))  # digest only
            trace_files.append(descriptor)
            # Measure-window sidecar: the dedicated sampler's own samples —
            # the exact stream total_energy_joules was computed from. The
            # L0 fields land here, so a reader re-derives the headline
            # bit-for-bit instead of a phase-shifted look-alike.
            window_csv = os.path.join(args.output_dir, fname_window)
            write_power_trace_csv(window_csv, td["window_samples"])
            descriptor = {
                "role": role,
                "precision": precision,
                "file": fname_window,
                "stream": "measure_window",
                "samples": len(td["window_samples"]),
                # This stream's own drop count, not the tracer's: the two
                # samplers fail independently, and a window dropout must stay
                # visible in the file that carries the L0 claim.
                "dropped_samples": td.get("window_dropped_samples", 0),
            }
            descriptor.update(verify_sidecar_block(window_csv, full_window=True))
            trace_files.append(descriptor)
        report["power_trace"] = build_power_trace_block(
            trace_files, report["measurement"]["sample_rate_hz"])
        print("[ecocompute-mlcube] wrote power trace sidecars: %s "
              "(measure-window files re-derive the reported energy bit-for-bit; "
              "whole-run files can be re-cut post hoc)"
              % ", ".join(e["file"] for e in trace_files))

    out = os.path.join(args.output_dir, "energy.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[ecocompute-mlcube] wrote {out} (source={report['measurement_source']})")

    q = report.get("quality") or {}
    if q.get("basis") == "measured":
        if q.get("delta_vs_fp16_pct") is not None:
            print("[ecocompute-mlcube] quality: perplexity %.4f vs FP16 %.4f "
                  "(%+.3f%%, %d tokens) - proxy for LM damage, not task quality"
                  % (q["value"], q["fp16_value"], q["delta_vs_fp16_pct"],
                     q["tokens_evaluated"]))
        else:
            print("[ecocompute-mlcube] quality: perplexity %.4f (%d tokens); no FP16 "
                  "baseline in this run, so no delta" % (q["value"], q["tokens_evaluated"]))

    differs = report.get("software", {}).get("differs_from_reference_pins")
    if differs and measured:
        print("[ecocompute-mlcube] note: this run did not use the published pins (%s). "
              "The measurement is real, but quantization kernels change between "
              "releases, so treat vs_fp16 as not directly comparable with image runs. "
              "The versions are recorded in the report."
              % "; ".join(differs), file=sys.stderr)

    ok, validator, detail = validate_report(report)
    if ok:
        print("[ecocompute-mlcube] schema: valid (%s, checked with %s)"
              % (report["schema_version"], validator))
    elif ok is None:
        print("[ecocompute-mlcube] schema: not checked - %s" % detail, file=sys.stderr)
    else:
        print("[ecocompute-mlcube] schema: INVALID (%s) - %s" % (validator, detail),
              file=sys.stderr)
    if getattr(args, "share", False):
        if link:
            with open(os.path.join(args.output_dir, "share_url.txt"), "w") as f:
                f.write(link + "\n")
            print("[ecocompute-mlcube] share this result (overlays your point on the "
                  "crossover curve, 100% in-browser):\n  " + link)
        else:
            print("[ecocompute-mlcube] --share: nothing to overlay - need a "
                  "vs_fp16_energy_pct and a known model size (non-FP16 run).",
                  file=sys.stderr)
    return report


def _guess_params(model_name):
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", model_name or "")
    return float(m.group(1)) if m else 1.1


def _effective_params_b(p):
    """params_b from params, or a best-effort guess from the model name."""
    try:
        n = float(p.get("params_b")) if p.get("params_b") is not None else None
    except (TypeError, ValueError):
        n = None
    return n if (n and n > 0) else _guess_params(p.get("model_name"))


def prefetch_prediction(api_base, params_b, arch, precision, batch, timeout=6.0):
    """Ask the website estimator (/v1/estimate) for its predicted energy delta.

    Best-effort only: prints the site's prediction so a user can eyeball it
    against the local measurement. Any network/timeout error is swallowed and
    never blocks the run.
    """
    import urllib.parse
    import urllib.request
    q = urllib.parse.urlencode({"params_b": params_b, "arch": arch or "",
                                "precision": precision, "batch": batch})
    url = api_base.rstrip("/") + "/v1/estimate?" + q
    req = urllib.request.Request(url, headers={
        "User-Agent": "ecocompute-mlcube/1.0 (+https://github.com/hongping-zh/ecocompute-mlcube)",
        "Accept": "application/json",
    })
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode())
    except Exception as e:  # offline / DNS / timeout / HTTP error
        print(f"[ecocompute-mlcube] prefetch skipped (site estimate unavailable: {e})",
              file=sys.stderr)
        return None
    dp = data.get("delta_pct")
    if dp is None:
        print(f"[ecocompute-mlcube] prefetch: site returned no prediction "
              f"({data.get('error', 'unknown')})", file=sys.stderr)
        return None
    api_window = data.get("window_class") or "unknown"
    print(f"[ecocompute-mlcube] site prediction (/v1/estimate): vs_fp16 ~ {dp:+.1f}% "
          f"(basis: {data.get('basis', '?')}, window_class: {api_window}) - "
          f"will compare with the local result")
    if api_window == "legacy-generation-window":
        print("[ecocompute-mlcube] warning: site prediction is legacy "
              "generation-window, not directly comparable with this container's "
              "decode-only measurement", file=sys.stderr)
    elif api_window != "decode-only":
        print(f"[ecocompute-mlcube] warning: site prediction window_class is "
              f"{api_window}; comparability with this container's decode-only "
              f"measurement is unverified", file=sys.stderr)
    return data


def share_url(site, report):
    """Encode the report's overlay point into a client-side deeplink.

    The point (arch, params_b, vs_fp16_pct, basis, model, gpu) is base64url-JSON
    encoded straight into the query string, so the site restores it purely in the
    browser - nothing is uploaded and no server/DB stores anything.
    """
    import base64
    res = report.get("results") or {}
    w = report.get("workload") or {}
    sut = report.get("system_under_test") or {}
    d_e = res.get("vs_fp16_energy_pct")
    n = w.get("params_b")
    if n is None:
        n = _guess_params(w.get("model_name"))
    if d_e is None or not n:
        return None
    payload = {
        "m": w.get("model_name") or "your model",
        "N": round(float(n), 4),
        "a": sut.get("gpu_arch") or "",
        "p": w.get("precision") or "NF4",
        "e": round(float(d_e), 2),
        "b": res.get("basis") or "unavailable",
        "g": sut.get("gpu") or "",
        # Fit-stack identity (protocol-adjacent): the published curves were fit
        # on specific bitsandbytes/torch releases, so the site can tell a
        # same-stack point from a cross-stack one instead of scoring both alike.
        "bnb": ((report.get("software") or {}).get("packages") or {})
               .get("bitsandbytes") or "",
        "torch": ((report.get("software") or {}).get("packages") or {})
                 .get("torch") or "",
    }
    blob = base64.urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":")).encode()).decode().rstrip("=")
    return site.rstrip("/") + "/?tab=run&overlay=" + blob


def _add_run_args(parser):
    parser.add_argument("--parameters_file", default=None)
    parser.add_argument("--output_dir", default="workspace/outputs")
    parser.add_argument("--model_name", default=None)
    parser.add_argument("--model", default=None, help="alias for --model_name")
    parser.add_argument("--backend", default=None,
                        help="inference backend adapter (default: transformers; "
                             "see docs/backends.md)")
    parser.add_argument("--precision", default=None, choices=[None, "FP16", "NF4", "INT8"])
    parser.add_argument("--gpu_arch", default=None,
                       help="turing | ampere | ada | hopper | blackwell, or "
                            "'auto' (default, also without a parameters file) "
                            "to detect it from the NVML device name")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--params_b", type=float, default=None)
    parser.add_argument("--tokens", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--sample_rate_hz", type=int, default=None,
                        help="floor for the NVML sampling rate (protocol 4.1.2 "
                             "requires an ACHIEVED rate >= 10 Hz). The sampler "
                             "paces %.1fx above the floor so host scheduling "
                             "jitter cannot push the achieved rate below it; "
                             "the report declares the achieved rate."
                             % SAMPLE_PACE_HEADROOM)
    parser.add_argument("--context_length", type=int, default=None)
    parser.add_argument("--thermal_mode", default=None, choices=[None, "cold", "steady"],
                        help="label for the thermal state YOU established before the run "
                             "(the container cools to idle before every arm but does not "
                             "detect a plateau, and always records steady_state_reached: "
                             "false): 'cold' (default) = started from an idle card; "
                             "'steady' = you verified a temperature plateau externally")
    parser.add_argument("--arm_order", default=None, choices=[None, "randomized", "fixed"],
                        help="arm order (protocol 4.6.2): 'randomized' (default) draws "
                             "the order from a recorded seed; 'fixed' runs the target "
                             "precision first, then FP16, and is a deviation the report "
                             "must disclose in its notes")
    parser.add_argument("--arm_seed", type=int, default=None,
                        help="seed for the randomized arm order (default: fresh random "
                             "seed per session, recorded in the report)")
    parser.add_argument("--cooldown_max_s", type=int, default=None,
                        help="maximum enforced cooldown before each arm (default %d "
                             "seconds); the actual wait and whether the card returned "
                             "to its idle reference are recorded per arm"
                             % DEFAULT_COOLDOWN_MAX_S)
    parser.add_argument("--no_quality_probe", action="store_true",
                        help="skip the perplexity probe (it runs after the power "
                             "sampler stops and costs the energy figure nothing, "
                             "but it does load the evaluation text and add a few "
                             "seconds per precision)")
    parser.add_argument("--power_trace", action="store_true",
                        help="write raw NVML power-trace sidecars (power_trace.csv, "
                             "plus power_trace_fp16.csv for the baseline run) covering "
                             "the whole run from BEFORE model load, so the measurement "
                             "window can be re-cut post hoc (schema 1.3; the reported "
                             "energy figure is unchanged)")
    parser.add_argument("--quality_text", default=None,
                        help="score perplexity on your own held-out text instead of "
                             "the vendored one; its sha256 is recorded in the report")
    parser.add_argument("--quality_seq_len", type=int, default=None,
                        help="perplexity window in tokens (default %d, capped at the "
                             "model's context length)" % DEFAULT_QUALITY_SEQ_LEN)
    parser.add_argument("--dry_run", action="store_true", help="force the no-GPU reference path")
    parser.add_argument("--prefetch", action="store_true",
                        help="before measuring, ask the website estimator (/v1/estimate) "
                             "for its predicted energy delta vs FP16 (best-effort, offline-safe)")
    parser.add_argument("--share", action="store_true",
                        help="after measuring, print a shareable quantenergy.tech overlay link "
                             "(point encoded in the URL; nothing uploaded)")
    parser.add_argument("--api_base", default=DEFAULT_API_BASE,
                        help="estimator API base used by --prefetch")
    parser.add_argument("--site", default=DEFAULT_SITE,
                        help="website base used to build --share overlay links")


MEASURE_EXIT_EPILOG = (
    "exit codes: 0 = measured report, every requested arm succeeded (or --dry_run); "
    "3 = measured, but a requested arm failed (e.g. the FP16 baseline did not fit) — "
    "the report is real and discloses the gap; 4 = no on-device measurement (report "
    "written from published reference values; pass --dry_run to request that "
    "deliberately); 5 = the written report failed schema validation")


def measurement_exit_code(report, dry_run=False):
    """Script-facing status of a written report (the report is always written).

    0 complete measurement (or an explicit --dry_run), 3 measured with a
    failed/degraded arm, 4 no on-device measurement. Schema-invalid reports are
    a container bug and exit 5 in main(); they are not distinguishable here.
    """
    if dry_run:
        return 0
    res = report.get("results") or {}
    if res.get("basis") != "measured":
        return 4
    if res.get("fp16_baseline_error"):
        return 3
    return 0


def main():
    ap = argparse.ArgumentParser(description="EcoCompute energy-methodology MLCube",
                                 epilog=MEASURE_EXIT_EPILOG)
    sub = ap.add_subparsers(dest="task", required=True)
    # MLCube task name is `energy_estimate`; `run` kept as an alias.
    for name, help_ in (("energy_estimate", "measure one config and write energy.json"),
                        ("run", "alias of energy_estimate")):
        _add_run_args(sub.add_parser(name, help=help_))
    vp = sub.add_parser(
        "validate",
        help="validate a report: schema-valid is not protocol-conformant "
             "(three verdicts: schema-valid / protocol-conformant / dataset-eligible)")
    vp.add_argument("report", help="path to an energy.json report")
    vp.add_argument("--profile", choices=("v1.1-core", "dataset-eligible"),
                    default="v1.1-core",
                    help="v1.1-core: every Protocol v1.1 MUST; "
                         "dataset-eligible: core plus reportability extras")
    vp.add_argument("--schema", default=None,
                    help="path to the JSON schema (default: schema/energy.schema.json)")
    vp.add_argument("--json", action="store_true",
                    help="machine-readable output for CI")
    args = ap.parse_args()
    if args.task in ("energy_estimate", "run"):
        report = run(args)
        ok, _validator, _detail = validate_report(report)
        if ok is False:
            # A report that does not validate is a container defect, not a
            # measurement status: make it impossible for scripts to miss.
            sys.exit(5)
        sys.exit(measurement_exit_code(report, getattr(args, "dry_run", False)))
    elif args.task == "validate":
        # Thin wrapper around tools/validate.py; no GPU, no side effects.
        sys.path.insert(0, str(Path(__file__).resolve().parent / "tools"))
        import validate as _validate
        argv = [args.report, "--profile", args.profile]
        if args.schema:
            argv += ["--schema", args.schema]
        if args.json:
            argv.append("--json")
        sys.exit(_validate.main(argv))


if __name__ == "__main__":
    main()
