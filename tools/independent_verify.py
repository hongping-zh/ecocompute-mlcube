#!/usr/bin/env python3
"""Code-disjoint, zero-dependency Protocol v1.2 & L0 power-trace cross-check.

Implements the follow-up called out in README.md and TECHNICAL.md
("Certificates, not proofs"): a code-disjoint third-party cross-check of
every EcoCompute Protocol v1.1/v1.2 MUST clause and L0 sidecar re-derivation
using only the Python standard library — sharing no code path with
``tools/validate.py``, ``entrypoint.py``, or ``jsonschema``.

What this tool checks (and what it does not):
  - It re-checks structural validity against the JSON schema, cross-field
    semantic rules (basis/source lockstep, window_class, protocol_version
    floor, workload/engine relabelling, thermal and quality constraints),
    and L0 sidecar integrity (co-location, raw-byte SHA-256, byte size,
    row count, achieved sample rate, ``trapezoid-csv-v1`` re-integration,
    and per-arm headline closure).
  - Like ``tools/validate.py``, it cross-checks certificate arithmetic
    self-consistency against the bytes on disk — it does not prove physical
    truth outside the recorded trace.

Verdict ladder (matching the protocol specification):
  schema-invalid       fails JSON Schema structure check (exit 2)
  schema-valid         passes schema but fails >=1 core MUST (exit 1)
  protocol-conformant  passes all core MUSTs (exit 0 on v1.1-core,
                       exit 1 on dataset-eligible if extras fail)
  dataset-eligible     passes core MUSTs + dataset reportability extras (exit 0)

Exit codes:
  0   conformant / eligible for the requested profile
  1   schema-valid but protocol or dataset-eligibility violations remain
  2   schema-invalid
  3   unreadable or unparseable JSON input
  64  CLI usage error (EX_USAGE; never collides with exit 2)
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import io
import json
import math
import re
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCHEMA_PATH = REPO_ROOT / "schema" / "energy.schema.json"
SUPPORTED_PROFILES = ("v1.1-core", "dataset-eligible")

DATASET_LEVEL_NOTES = (
    "n >= 2 independent sessions per configuration (and n_card when > 1 card) "
    "is verified at the dataset level, not from a single report",
    "maintainer review happens at dataset assembly and is outside single-report "
    "automated verification",
)

_L0_REQUIRED_FIELDS = ("sha256", "bytes", "sample_window", "integral")

_FOREIGN_FORMAT_RE = re.compile(
    r"(?:^|_)(?:gguf|ggml|gptq|awq|exl2|exl3|hqq|aqlm|eetq|fp8|mxfp4|"
    r"nvfp4|marlin|smoothquant|squeezellm|w8a8|w8a16|w4a16|w4a8|w2a16|"
    r"q[2-8](?:_|$)|iq[1-4](?:_|$))"
)

_NF4_CONFLICT_TOKENS = (
    "int8", "8bit", "8_bit", "int_8", "llm_int8", "w8a8", "w8a16",
    "fp16", "fp32", "bf16", "float16", "float32", "bfloat16",
)
_INT8_CONFLICT_TOKENS = (
    "nf4", "int4", "4bit", "4_bit", "w4a16", "w4a8",
    "fp16", "fp32", "bf16", "float16", "float32", "bfloat16",
)

_PROTOCOL_VERSION_RE = re.compile(r"^ecocompute-protocol/(\d+)\.(\d+)$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclasses.dataclass(frozen=True)
class ClauseFinding:
    """One machine-checked protocol or dataset-eligibility finding."""

    clause: str
    message: str

    def format(self) -> str:
        return f"[\u00a74.{self.clause}] {self.message}"


@dataclasses.dataclass(frozen=True)
class L0SidecarAudit:
    """Independent re-derivation telemetry for one sidecar entry."""

    index: int
    file: str
    role: str
    stream: str
    sha256_actual: str | None = None
    bytes_actual: int | None = None
    rows_parsed: int | None = None
    achieved_hz: float | None = None
    rederived_joules: float | None = None


@dataclasses.dataclass(frozen=True)
class VerificationSummary:
    """Structured result of the code-disjoint cross-check."""

    verdict: str
    findings: tuple[ClauseFinding, ...]
    schema_errors: tuple[str, ...]
    notes: tuple[str, ...]
    l0_audit: tuple[L0SidecarAudit, ...]

    def formatted_violations(self) -> list[str]:
        if self.schema_errors:
            return ["; ".join(self.schema_errors[:4])]
        return [f.format() for f in self.findings]


# ----------------------------------------------------------------- helpers --

def _is_finite_number(value: Any) -> bool:
    return (isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value))


def _is_positive_number(value: Any) -> bool:
    return _is_finite_number(value) and value > 0


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_whole_number(value: Any) -> bool:
    return _is_finite_number(value) and float(value).is_integer()


def _escapes_directory(rel_path: str) -> bool:
    posix = PurePosixPath(rel_path)
    win = PureWindowsPath(rel_path)
    return (posix.is_absolute()
            or win.is_absolute()
            or bool(win.drive)
            or ".." in posix.parts
            or ".." in win.parts)


def _is_full_l0_entry(entry: Any) -> bool:
    return (isinstance(entry, dict)
            and entry.get("stream") == "measure_window"
            and all(k in entry for k in _L0_REQUIRED_FIELDS))


def _expected_l0_roles(report: dict[str, Any], files: list[Any]) -> list[str]:
    workload = report.get("workload") or {}
    results = report.get("results") or {}
    roles = ["primary"]
    precision = workload.get("precision")
    has_fp16_claim = (
        results.get("fp16_energy_per_token_mj") is not None
        or results.get("vs_fp16_energy_pct") is not None
        or any(isinstance(fe, dict) and fe.get("role") == "fp16_baseline"
               for fe in files)
    )
    if precision != "FP16" and has_fp16_claim:
        roles.append("fp16_baseline")
    return roles


# ------------------------------------ Layer 1: Code-disjoint JSON Schema ---

_SCHEMA_TYPE_CHECKERS = {
    "object": lambda x: isinstance(x, dict),
    "array": lambda x: isinstance(x, list),
    "string": lambda x: isinstance(x, str),
    "boolean": lambda x: isinstance(x, bool),
    "integer": _is_whole_number,
    "number": lambda x: isinstance(x, (int, float)) and not isinstance(x, bool),
    "null": lambda x: x is None,
}

_SUPPORTED_SCHEMA_KEYWORDS = frozenset({
    # Assertions
    "type", "const", "enum", "minimum", "pattern", "minLength",
    "required", "properties", "additionalProperties", "items",
    "allOf", "if", "then", "else",
    # Annotations / metadata
    "$schema", "$id", "title", "description", "default", "examples", "$comment",
})


def _json_equal(lhs: Any, rhs: Any) -> bool:
    if isinstance(lhs, bool) or isinstance(rhs, bool):
        return isinstance(lhs, bool) and isinstance(rhs, bool) and lhs == rhs
    if isinstance(lhs, (int, float)) and isinstance(rhs, (int, float)):
        return lhs == rhs
    if isinstance(lhs, dict) and isinstance(rhs, dict):
        return (lhs.keys() == rhs.keys()
                and all(_json_equal(lhs[k], rhs[k]) for k in lhs))
    if isinstance(lhs, list) and isinstance(rhs, list):
        return (len(lhs) == len(rhs)
                and all(_json_equal(a, b) for a, b in zip(lhs, rhs)))
    return type(lhs) is type(rhs) and lhs == rhs


def check_schema_structure(instance: Any, schema: dict[str, Any],
                           pointer: str = "") -> list[str]:
    """Cross-check ``instance`` against Draft-07 ``schema``.

    Fails closed on any assertion keyword not implemented here so future
    schema tightenings cannot silently slip past.
    """
    errors: list[str] = []
    loc = pointer or "<root>"

    unsupported = sorted(set(schema) - _SUPPORTED_SCHEMA_KEYWORDS)
    if unsupported:
        errors.append(
            f"{loc}: unsupported schema keyword(s): {', '.join(unsupported)}")

    expected_type = schema.get("type")
    if expected_type is not None:
        type_names = ([expected_type] if isinstance(expected_type, str)
                      else list(expected_type))
        if not any(
            (checker := _SCHEMA_TYPE_CHECKERS.get(tn)) is not None and checker(instance)
            for tn in type_names
        ):
            return [f"{loc}: expected type {expected_type!r}, got {type(instance).__name__}"]

    if "const" in schema and not _json_equal(instance, schema["const"]):
        errors.append(f"{loc}: must equal {schema['const']!r}, got {instance!r}")

    if "enum" in schema and not any(_json_equal(instance, opt) for opt in schema["enum"]):
        errors.append(f"{loc}: {instance!r} not in enum {schema['enum']!r}")

    if ("minimum" in schema
            and isinstance(instance, (int, float))
            and not isinstance(instance, bool)
            and instance < schema["minimum"]):
        errors.append(f"{loc}: {instance} < minimum {schema['minimum']}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{loc}: length {len(instance)} < minLength {schema['minLength']}")
        if "pattern" in schema and re.search(schema["pattern"], instance) is None:
            errors.append(f"{loc}: {instance!r} does not match pattern {schema['pattern']!r}")

    if isinstance(instance, dict):
        for req_key in schema.get("required", ()):
            if req_key not in instance:
                errors.append(f"{loc}: missing required property {req_key!r}")

        props = schema.get("properties", {})
        for key, subschema in props.items():
            if key in instance:
                child_ptr = f"{pointer}.{key}" if pointer else key
                errors.extend(check_schema_structure(instance[key], subschema, child_ptr))

        addl = schema.get("additionalProperties")
        if addl is False:
            for key in instance:
                if key not in props:
                    errors.append(f"{loc}: disallowed additional property {key!r}")
        elif isinstance(addl, dict):
            for key, val in instance.items():
                if key not in props:
                    child_ptr = f"{pointer}.{key}" if pointer else key
                    errors.extend(check_schema_structure(val, addl, child_ptr))

    if isinstance(instance, list) and isinstance(schema.get("items"), dict):
        item_schema = schema["items"]
        for idx, item in enumerate(instance):
            errors.extend(check_schema_structure(item, item_schema, f"{pointer}[{idx}]"))

    for branch in schema.get("allOf", ()):
        errors.extend(check_schema_structure(instance, branch, pointer))

    if "if" in schema:
        cond_errors = check_schema_structure(instance, schema["if"], pointer)
        if not cond_errors:
            if "then" in schema:
                errors.extend(check_schema_structure(instance, schema["then"], pointer))
        elif "else" in schema:
            errors.extend(check_schema_structure(instance, schema["else"], pointer))

    return errors


# -------------------------------- Layer 2: Code-disjoint CSV & Quadrature --

def read_power_csv(raw_bytes: bytes) -> list[tuple[float, float]] | None:
    """Parse raw sidecar bytes as an unquoted ``t_s,power_w`` CSV via stdlib ``csv``.

    Digest verification always runs over ``raw_bytes`` first (no CRLF
    normalization). Parsing accepts LF or CRLF once bytes are authenticated,
    rejects quoted fields (``quoting=csv.QUOTE_NONE``) to match the plain
    numeric sidecar contract, and rejects non-finite (NaN/Inf) values.
    Returns None if UTF-8 decoding, header check, or finite float parsing fails.
    """
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return None

    rows: list[tuple[float, float]] = []
    header_checked = False
    reader = csv.reader(io.StringIO(text, newline=""), quoting=csv.QUOTE_NONE)
    for raw_row in reader:
        if not raw_row or all(not cell.strip() for cell in raw_row):
            continue
        cells = [cell.strip() for cell in raw_row]
        if not header_checked:
            if cells != ["t_s", "power_w"]:
                return None
            header_checked = True
            continue
        if len(cells) < 2:
            return None
        try:
            t_val = float(cells[0])
            w_val = float(cells[1])
        except ValueError:
            return None
        if not (math.isfinite(t_val) and math.isfinite(w_val)):
            return None
        rows.append((t_val, w_val))
    return rows if header_checked else None


def integrate_trapezoid_csv_v1(samples: list[tuple[float, float]]) -> float:
    """Independently compute ``trapezoid-csv-v1`` over ``[(t_s, power_w), ...]``.

    Per-pair trapezoidal rule over consecutive in-window samples using exact
    CSV timestamps, no endpoint interpolation, and no Riemann shortcut.
    """
    energy_j = 0.0
    for idx in range(len(samples) - 1):
        t0, w0 = samples[idx]
        t1, w1 = samples[idx + 1]
        energy_j += 0.5 * (w0 + w1) * (t1 - t0)
    return energy_j


# ------------------------------------ Layer 3: Protocol v1.1/v1.2 Clauses ---

def _verify_version_and_provenance(report: dict[str, Any],
                                   findings: list[ClauseFinding]) -> bool:
    schema_ver = report.get("schema_version", "")
    meas = report.get("measurement") or {}
    res = report.get("results") or {}

    if schema_ver == "ecocompute-energy/1.0":
        findings.append(ClauseFinding(
            "5.2",
            f"schema_version {schema_ver!r} predates the ecocompute-energy/1.2 "
            "conformance floor",
        ))

    basis = res.get("basis")
    source = report.get("measurement_source", "")
    if basis == "measured" and source != "direct-nvml":
        findings.append(ClauseFinding(
            "1.4",
            f"results.basis='measured' requires measurement_source='direct-nvml' "
            f"(got {source!r})",
        ))
    elif source == "direct-nvml" and basis != "measured":
        findings.append(ClauseFinding(
            "1.4",
            f"measurement_source='direct-nvml' requires results.basis='measured' "
            f"(got {basis!r})",
        ))
    elif basis != "measured":
        findings.append(ClauseFinding(
            "1.4",
            f"results.basis is {basis!r}; protocol conformance is restricted to "
            "measured direct-NVML reports",
        ))

    measured_claim = basis == "measured" or source == "direct-nvml"
    if measured_claim:
        method = str(meas.get("method") or "")
        if "nvml" not in method.lower():
            findings.append(ClauseFinding(
                "1.1",
                f"measurement.method {meas.get('method')!r} does not state NVML "
                "on-device power sampling",
            ))

    rate = meas.get("sample_rate_hz")
    if _is_finite_number(rate) and rate < 10:
        findings.append(ClauseFinding(
            "1.2",
            f"measurement.sample_rate_hz {rate!r} is below the 10 Hz minimum floor",
        ))
    return measured_claim


def _verify_baseline_and_headlines(report: dict[str, Any],
                                   measured_claim: bool,
                                   findings: list[ClauseFinding]) -> None:
    workload = report.get("workload") or {}
    res = report.get("results") or {}
    precision = workload.get("precision")

    e_mj = res.get("energy_per_token_mj")
    f_mj = res.get("fp16_energy_per_token_mj")
    vs_pct = res.get("vs_fp16_energy_pct")

    if precision != "FP16" and measured_claim:
        if vs_pct is None or f_mj is None:
            findings.append(ClauseFinding(
                "2.1",
                f"non-FP16 ({precision!r}) measured report lacks same-session FP16 "
                "baseline fields (fp16_energy_per_token_mj / vs_fp16_energy_pct)",
            ))

    if _is_finite_number(e_mj) and _is_positive_number(f_mj) and _is_finite_number(vs_pct):
        implied_vs = (e_mj / f_mj - 1.0) * 100.0
        if abs(vs_pct - implied_vs) > 0.0501:
            findings.append(ClauseFinding(
                "2.1",
                f"vs_fp16_energy_pct={vs_pct!r} contradicts "
                f"energy_per_token_mj={e_mj!r} / fp16_energy_per_token_mj={f_mj!r} "
                f"(implied {implied_vs:.2f}%)",
            ))

    # §4.7.9 power / throughput -> energy_per_token_mj consistency for both arms
    for arm_label, power_key, tps_key, energy_val in (
        ("primary", "avg_power_watts", "throughput_tokens_per_s", e_mj),
        ("FP16 baseline", "fp16_avg_power_watts", "fp16_throughput_tokens_per_s", f_mj),
    ):
        power_w = res.get(power_key)
        tps = res.get(tps_key)
        if _is_positive_number(power_w) and _is_positive_number(tps) and _is_positive_number(energy_val):
            implied_mj = (power_w / tps) * 1000.0
            tolerance = implied_mj * (0.005 + 0.05 / power_w + 0.05 / tps) + 0.05
            if abs(energy_val - implied_mj) > tolerance:
                findings.append(ClauseFinding(
                    "7.9",
                    f"{arm_label}: energy_per_token_mj={energy_val!r} disagrees with "
                    f"{power_key}={power_w!r} / {tps_key}={tps!r} "
                    f"(implied {implied_mj:.3f} mJ/token)",
                ))

    # §4.7.7 primary headline closure: total_energy_joules = energy_per_token_mj * tokens / 1000
    total_j = res.get("total_energy_joules")
    n_tokens = res.get("tokens_generated")
    total_ok = _is_positive_number(total_j)
    tokens_ok = _is_whole_number(n_tokens) and n_tokens > 0
    energy_ok = _is_positive_number(e_mj)

    should_check_chain = False
    if measured_claim:
        if not total_ok:
            findings.append(ClauseFinding(
                "7.7",
                f"measured report lacks positive results.total_energy_joules ({total_j!r})",
            ))
        elif not tokens_ok:
            findings.append(ClauseFinding(
                "7.7",
                f"measured report lacks positive integer results.tokens_generated ({n_tokens!r})",
            ))
        elif not energy_ok:
            findings.append(ClauseFinding(
                "7.7",
                f"measured report lacks positive results.energy_per_token_mj ({e_mj!r})",
            ))
        else:
            should_check_chain = True
    elif total_ok and tokens_ok and energy_ok:
        should_check_chain = True

    if should_check_chain:
        implied_total = e_mj * float(n_tokens) / 1000.0
        tol_j = 5e-4 + 5e-7 * float(n_tokens)
        if abs(total_j - implied_total) > tol_j:
            findings.append(ClauseFinding(
                "7.7",
                f"results.total_energy_joules={total_j!r} disagrees with "
                f"energy_per_token_mj={e_mj!r} * tokens_generated={n_tokens!r} "
                f"({implied_total:.6f} J)",
            ))


def _verify_workload_and_engine(report: dict[str, Any],
                                findings: list[ClauseFinding]) -> None:
    workload = report.get("workload") or {}
    meas = report.get("measurement") or {}
    res = report.get("results") or {}
    precision = workload.get("precision")

    if workload.get("batch_size") != 1:
        findings.append(ClauseFinding(
            "3.1",
            f"workload.batch_size is {workload.get('batch_size')!r}; core profile "
            "requires batch_size=1 (§4.8 MAY for batch > 1)",
        ))

    tpr = meas.get("tokens_per_run")
    if tpr is None:
        findings.append(ClauseFinding(
            "3.2", "measurement.tokens_per_run missing (core requires 256)"))
    elif tpr != 256:
        findings.append(ClauseFinding(
            "3.2", f"measurement.tokens_per_run is {tpr!r} (core requires 256)"))

    iters = meas.get("iterations")
    if iters is None:
        findings.append(ClauseFinding(
            "3.2", "measurement.iterations missing (core requires 10)"))
    elif iters != 10:
        findings.append(ClauseFinding(
            "3.2", f"measurement.iterations is {iters!r} (core requires 10)"))

    tg = res.get("tokens_generated")
    if (_is_finite_number(tpr) and _is_finite_number(iters)
            and _is_whole_number(tg) and tg != tpr * iters):
        findings.append(ClauseFinding(
            "3.2",
            f"results.tokens_generated={tg!r} disagrees with "
            f"tokens_per_run={tpr!r} * iterations={iters!r} ({tpr * iters!r})",
        ))

    decoding = workload.get("decoding")
    if decoding is None:
        findings.append(ClauseFinding(
            "3.2", "workload.decoding missing (core requires 'greedy')"))
    elif decoding != "greedy":
        findings.append(ClauseFinding(
            "3.2", f"workload.decoding is {decoding!r} (core requires 'greedy')"))

    warmup = meas.get("warmup")
    if warmup is None or (isinstance(warmup, (int, float)) and not isinstance(warmup, bool) and warmup < 1):
        findings.append(ClauseFinding(
            "3.4", f"measurement.warmup is {warmup!r} (must be >= 1)"))

    if workload.get("context_length") is None:
        findings.append(ClauseFinding(
            "3.3", "workload.context_length not recorded"))

    # §4.3.2 engine identity and model_format relabelling bans
    engine = report.get("engine") or {}
    eng_name = str(engine.get("name") or "").strip().lower()
    if engine and eng_name != "transformers" and precision in ("NF4", "INT8"):
        findings.append(ClauseFinding(
            "3.2",
            f"engine.name={engine.get('name')!r} cannot use reference-stack "
            f"bitsandbytes precision label {precision!r}",
        ))

    raw_fmt = str(engine.get("model_format") or "").strip()
    if raw_fmt:
        norm_fmt = re.sub(r"[^a-z0-9]+", "_", raw_fmt.lower()).strip("_")
        is_foreign = _FOREIGN_FORMAT_RE.search(norm_fmt) is not None
        if precision in ("NF4", "INT8"):
            conflict_tokens = (
                _NF4_CONFLICT_TOKENS if precision == "NF4" else _INT8_CONFLICT_TOKENS
            )
            has_cross = any(
                re.search(rf"(?:^|_){tok}(?:_|$)", norm_fmt)
                for tok in conflict_tokens
            )
            if is_foreign or has_cross:
                findings.append(ClauseFinding(
                    "3.2",
                    f"engine.model_format={raw_fmt!r} contradicts "
                    f"workload.precision={precision!r} (relabelling violation)",
                ))
        elif precision == "Q4_0" and re.search(r"(?:^|_)q4_0(?:_|$)", norm_fmt) is None:
            findings.append(ClauseFinding(
                "3.2",
                f"engine.model_format={raw_fmt!r} contradicts workload.precision='Q4_0'",
            ))


def _verify_window_and_protocol_version(report: dict[str, Any],
                                        measured_claim: bool,
                                        findings: list[ClauseFinding]) -> None:
    meas = report.get("measurement") or {}
    window = meas.get("window")
    if window is None:
        findings.append(ClauseFinding(
            "4.1", "measurement.window missing (core requires 'generation')"))
    elif window != "generation":
        findings.append(ClauseFinding(
            "4.1", f"measurement.window is {window!r} (core requires 'generation')"))

    window_class = meas.get("window_class")
    if measured_claim and window_class is None:
        findings.append(ClauseFinding(
            "4.4",
            "measurement.window_class missing on a measured report (must be "
            "'decode-only' or 'legacy-generation-window')",
        ))
    elif window_class is not None and window_class not in (
        "decode-only", "legacy-generation-window"
    ):
        findings.append(ClauseFinding(
            "4.4",
            f"measurement.window_class is {window_class!r}; expected "
            "'decode-only' or 'legacy-generation-window'",
        ))

    if measured_claim and window_class == "decode-only":
        proto_ver = report.get("protocol_version")
        if not proto_ver:
            findings.append(ClauseFinding(
                "4.4",
                "protocol_version missing on a measured decode-only report "
                "(Protocol v1.2 §4.4.5 requires ecocompute-protocol/1.2+)",
            ))
        else:
            match = _PROTOCOL_VERSION_RE.fullmatch(str(proto_ver))
            if match is None:
                findings.append(ClauseFinding(
                    "4.4",
                    f"protocol_version {proto_ver!r} does not match "
                    "'ecocompute-protocol/MAJOR.MINOR'",
                ))
            elif (int(match.group(1)), int(match.group(2))) < (1, 2):
                findings.append(ClauseFinding(
                    "4.4",
                    f"protocol_version {proto_ver!r} predates Protocol v1.2 on "
                    "a decode-only report",
                ))


def _verify_software_and_provenance(report: dict[str, Any],
                                    findings: list[ClauseFinding]) -> None:
    sw = report.get("software") or {}
    if not sw:
        findings.append(ClauseFinding("5.1", "software block missing"))
    else:
        if not sw.get("python"):
            findings.append(ClauseFinding("5.1", "software.python missing"))
        pkgs = sw.get("packages") or {}
        missing_pkgs = [p for p in ("torch", "transformers", "bitsandbytes")
                        if not pkgs.get(p)]
        if missing_pkgs:
            findings.append(ClauseFinding(
                "5.1", f"software.packages missing: {', '.join(missing_pkgs)}"))
        if not sw.get("nvidia_driver"):
            findings.append(ClauseFinding("5.1", "software.nvidia_driver missing"))

    if (sw.get("differs_from_reference_pins")
            and sw.get("matches_reference_pins") is not False):
        findings.append(ClauseFinding(
            "5.3",
            "software.differs_from_reference_pins is non-empty while "
            "matches_reference_pins is not false",
        ))

    prov = report.get("provenance") or {}
    if prov:
        for field in ("code_commit", "image"):
            val = prov.get(field)
            if val is not None and (not isinstance(val, str) or not val.strip()):
                findings.append(ClauseFinding(
                    "5.4", f"provenance.{field} must be a non-empty string"))


def _verify_quality_block(report: dict[str, Any],
                          findings: list[ClauseFinding]) -> None:
    quality = report.get("quality")
    if not isinstance(quality, dict):
        return
    precision = (report.get("workload") or {}).get("precision")
    q_basis = quality.get("basis")

    if q_basis == "measured":
        q_val = quality.get("value")
        q_nll = quality.get("mean_nll")
        if not _is_positive_number(q_val):
            findings.append(ClauseFinding(
                "5.5", f"quality.value={q_val!r} must be positive on a measured block"))
        if not (_is_finite_number(q_nll) and q_nll >= 0):
            findings.append(ClauseFinding(
                "5.5", f"quality.mean_nll={q_nll!r} must be non-negative on a measured block"))
        if _is_positive_number(q_val) and _is_finite_number(q_nll) and q_nll >= 0:
            implied_ppl = math.exp(q_nll)
            if abs(q_val - implied_ppl) > 0.01 + 1e-4 * implied_ppl:
                findings.append(ClauseFinding(
                    "5.5",
                    f"quality.value={q_val!r} disagrees with exp(mean_nll)={implied_ppl:.6f}",
                ))
        for count_key in ("tokens_evaluated", "windows", "seq_len"):
            cnt = quality.get(count_key)
            if not (_is_whole_number(cnt) and cnt > 0):
                findings.append(ClauseFinding(
                    "5.5", f"quality.{count_key}={cnt!r} must be a positive integer"))

        corpus = quality.get("corpus")
        if not isinstance(corpus, dict):
            findings.append(ClauseFinding(
                "5.5", "quality.corpus missing on a measured quality block"))
        else:
            cname = corpus.get("name")
            if not isinstance(cname, str) or not cname.strip():
                findings.append(ClauseFinding("5.5", "quality.corpus.name missing"))
            cbytes = corpus.get("bytes")
            if not (_is_whole_number(cbytes) and cbytes > 0):
                findings.append(ClauseFinding(
                    "5.5", f"quality.corpus.bytes={cbytes!r} must be a positive integer"))
            csha = corpus.get("sha256")
            if not (isinstance(csha, str) and _SHA256_HEX_RE.fullmatch(csha)):
                findings.append(ClauseFinding(
                    "5.5", "quality.corpus.sha256 must be a 64-character lowercase hex digest"))

        q_fp16 = quality.get("fp16_value")
        q_delta = quality.get("delta_vs_fp16_pct")
        if (q_fp16 is None) != (q_delta is None):
            findings.append(ClauseFinding(
                "5.5",
                "quality.fp16_value and quality.delta_vs_fp16_pct must be recorded together",
            ))
        elif q_fp16 is not None:
            if not _is_positive_number(q_fp16):
                findings.append(ClauseFinding(
                    "5.5", f"quality.fp16_value={q_fp16!r} must be positive"))
            if not _is_finite_number(q_delta):
                findings.append(ClauseFinding(
                    "5.5", f"quality.delta_vs_fp16_pct={q_delta!r} must be numeric"))
            if _is_positive_number(q_val) and _is_positive_number(q_fp16) and _is_finite_number(q_delta):
                implied_delta = (q_val - q_fp16) / q_fp16 * 100.0
                if abs(q_delta - implied_delta) > 0.0501:
                    findings.append(ClauseFinding(
                        "5.5",
                        f"quality.delta_vs_fp16_pct={q_delta!r} disagrees with "
                        f"value={q_val!r} vs fp16_value={q_fp16!r} "
                        f"(implied {implied_delta:.3f}%)",
                    ))
        elif precision != "FP16" and not str(quality.get("delta_note") or "").strip():
            findings.append(ClauseFinding(
                "5.5",
                "non-FP16 measured quality without fp16_value/delta_vs_fp16_pct "
                "must disclose the gap in quality.delta_note",
            ))
    elif q_basis == "unavailable":
        if not str(quality.get("error") or "").strip():
            findings.append(ClauseFinding(
                "5.5", "quality.basis='unavailable' must record a non-empty error"))
        leaked = [
            f for f in ("value", "fp16_value", "delta_vs_fp16_pct",
                        "mean_nll", "tokens_evaluated", "windows", "seq_len")
            if quality.get(f) is not None
        ]
        if leaked:
            findings.append(ClauseFinding(
                "5.5",
                f"quality.basis='unavailable' leaks measured field(s): {', '.join(leaked)}",
            ))


def _verify_thermal_block(report: dict[str, Any],
                          findings: list[ClauseFinding]) -> None:
    thermal = report.get("thermal")
    res = report.get("results") or {}
    if thermal is None:
        findings.append(ClauseFinding("6.1", "thermal block missing"))
        return

    if thermal.get("mode") not in ("cold", "steady"):
        findings.append(ClauseFinding(
            "6.3", f"thermal.mode={thermal.get('mode')!r} must be 'cold' or 'steady'"))
    if thermal.get("basis") not in ("measured", "unavailable"):
        findings.append(ClauseFinding(
            "6.4", f"thermal.basis={thermal.get('basis')!r} must be 'measured' or 'unavailable'"))

    # §4.6.5 peak temperature sanity (ungated by basis)
    peak_c = thermal.get("temperature_peak_c")
    if _is_finite_number(peak_c):
        for field in ("temperature_start_c", "temperature_end_c", "temperature_steady_c"):
            val = thermal.get(field)
            if _is_finite_number(val) and peak_c < val:
                findings.append(ClauseFinding(
                    "6.5",
                    f"thermal.temperature_peak_c={peak_c!r} is below thermal.{field}={val!r}",
                ))

    if thermal.get("basis") == "measured":
        for field in ("warmup_runs", "cooldown_s", "temperature_start_c",
                      "temperature_end_c", "temperature_peak_c"):
            if thermal.get(field) is None:
                findings.append(ClauseFinding(
                    "6.1", f"thermal.{field} missing on a measured thermal block"))
        if (thermal.get("temperature_steady_c") is None
                and thermal.get("steady_state_reached") is not False):
            findings.append(ClauseFinding(
                "6.1",
                "thermal.temperature_steady_c missing without steady_state_reached=false",
            ))

    arm_order = thermal.get("arm_order")
    note_text = str(thermal.get("note") or "").strip()
    if arm_order is None:
        findings.append(ClauseFinding("6.2", "thermal.arm_order missing"))
    elif arm_order in ("randomized", "counterbalanced"):
        if thermal.get("basis") == "measured" and not note_text:
            findings.append(ClauseFinding(
                "6.2",
                "randomized/counterbalanced measured thermal block missing session note",
            ))
    elif isinstance(arm_order, str) and arm_order.lower().startswith("fixed"):
        if not note_text:
            findings.append(ClauseFinding(
                "6.2",
                "fixed arm order recorded without a non-empty disclosure in thermal.note",
            ))
    else:
        findings.append(ClauseFinding(
            "6.2", f"unrecognised thermal.arm_order={arm_order!r}"))

    if thermal.get("basis") == "measured" and arm_order in ("randomized", "counterbalanced"):
        cs = thermal.get("cooldown_s")
        if cs is None:
            findings.append(ClauseFinding(
                "6.2", "thermal.cooldown_s missing on a randomized measured arm"))
        elif not (_is_finite_number(cs) and cs >= 0):
            findings.append(ClauseFinding(
                "6.2", f"thermal.cooldown_s={cs!r} must be a non-negative number"))

        if "cooldown_converged" not in thermal:
            findings.append(ClauseFinding(
                "6.2", "thermal.cooldown_converged missing on a randomized measured arm"))
        else:
            cc = thermal.get("cooldown_converged")
            if cc is False:
                findings.append(ClauseFinding(
                    "6.2", "thermal.cooldown_converged is false (enforced cooldown timed out)"))
            elif cc is None:
                if _is_finite_number(cs) and cs > 0:
                    findings.append(ClauseFinding(
                        "6.2",
                        f"thermal.cooldown_converged is null while cooldown_s={cs!r} > 0",
                    ))
                elif "cooldown" not in note_text.lower():
                    findings.append(ClauseFinding(
                        "6.2",
                        "thermal.cooldown_converged is null without disclosing the "
                        "omitted cooldown in thermal.note",
                    ))

    fp16_cs = res.get("fp16_cooldown_s")
    if fp16_cs is not None and not (_is_finite_number(fp16_cs) and fp16_cs >= 0):
        findings.append(ClauseFinding(
            "6.2", f"results.fp16_cooldown_s={fp16_cs!r} must be a non-negative number"))
    if res.get("fp16_cooldown_converged") is False:
        findings.append(ClauseFinding(
            "6.2", "results.fp16_cooldown_converged is false (baseline cooldown timed out)"))


def _verify_power_trace_l0(report: dict[str, Any],
                           measured_claim: bool,
                           report_dir: Path | None,
                           findings: list[ClauseFinding],
                           audits: list[L0SidecarAudit]) -> None:
    pt = report.get("power_trace") or {}
    if not pt:
        return

    files = pt.get("files") or []
    meas = report.get("measurement") or {}
    res = report.get("results") or {}
    l0_rev = pt.get("l0_revision")

    if measured_claim:
        for req_role in _expected_l0_roles(report, files):
            if not any(isinstance(fe, dict) and fe.get("role") == req_role and _is_full_l0_entry(fe)
                       for fe in files):
                findings.append(ClauseFinding(
                    "7.2",
                    f"power_trace.files lacks a full-L0 measure_window sidecar "
                    f"for role {req_role!r}",
                ))

    for idx, fe in enumerate(files):
        rel_name = str(fe.get("file", ""))
        tag = f"power_trace.files[{idx}] ({rel_name or '?'})"
        role = str(fe.get("role", ""))
        stream = str(fe.get("stream", "whole_run"))

        if l0_rev == "1.3-r7" and "sha256" not in fe:
            findings.append(ClauseFinding(
                "7.1",
                f"{tag}: l0_revision='1.3-r7' requires sha256 on every sidecar entry",
            ))

        claims_l0 = (stream == "measure_window"
                     or "sample_window" in fe
                     or "integral" in fe)
        if claims_l0:
            for key in _L0_REQUIRED_FIELDS:
                if key not in fe:
                    findings.append(ClauseFinding(
                        "7.2",
                        f"{tag}: partial L0 claim (stream={stream!r}) is missing {key!r}",
                    ))

        sw_obj = fe.get("sample_window")
        if sw_obj is not None:
            fs = sw_obj.get("first_sample")
            ls = sw_obj.get("last_sample")
            n_decl = fe.get("samples")
            window_ok = _is_strict_int(fs) and _is_strict_int(ls) and 0 <= fs <= ls
            if window_ok and _is_strict_int(n_decl) and n_decl >= 0 and ls >= n_decl:
                window_ok = False
            if not window_ok:
                findings.append(ClauseFinding(
                    "7.4",
                    f"{tag}: sample_window={sw_obj!r} is incoherent with samples={n_decl!r}",
                ))

        # §4.7.5 co-location gate (ungated by declared digest)
        escaped = _escapes_directory(rel_name)
        if escaped:
            findings.append(ClauseFinding(
                "7.5",
                f"{tag}: sidecar path {rel_name!r} escapes the report directory",
            ))

        declared_sha = fe.get("sha256")
        raw_bytes: bytes | None = None
        actual_sha: str | None = None
        actual_len: int | None = None

        if not escaped and report_dir is not None:
            sidecar_path = report_dir / rel_name
            try:
                raw_bytes = sidecar_path.read_bytes()
            except OSError:
                raw_bytes = None

            if raw_bytes is None:
                if declared_sha is not None:
                    findings.append(ClauseFinding(
                        "7.5",
                        f"{tag}: sidecar file {rel_name!r} not found next to the report",
                    ))
            else:
                actual_len = len(raw_bytes)
                actual_sha = hashlib.sha256(raw_bytes).hexdigest()
                if declared_sha is not None and actual_sha != declared_sha:
                    decl_bytes = fe.get("bytes")
                    if _is_strict_int(decl_bytes) and actual_len < decl_bytes:
                        reason = f"truncated ({actual_len} vs {decl_bytes} bytes)"
                    elif _is_strict_int(decl_bytes) and actual_len > decl_bytes:
                        reason = f"extended ({actual_len} vs {decl_bytes} bytes)"
                    else:
                        reason = "tampered (equal byte length, digest differs)"
                    findings.append(ClauseFinding(
                        "7.5",
                        f"{tag}: raw-byte sha256 {actual_sha[:16]}... does not match "
                        f"declared digest ({reason})",
                    ))

        rows: list[tuple[float, float]] | None = None
        achieved_hz: float | None = None
        rederived_j: float | None = None

        if raw_bytes is not None:
            rows = read_power_csv(raw_bytes)
            if rows is None:
                findings.append(ClauseFinding(
                    "7.6",
                    f"{tag}: sidecar CSV cannot be parsed as finite t_s,power_w rows",
                ))
            else:
                n_decl = fe.get("samples")
                if _is_strict_int(n_decl) and n_decl != len(rows):
                    findings.append(ClauseFinding(
                        "7.8",
                        f"{tag}: declared samples={n_decl} does not match "
                        f"{len(rows)} parsed CSV rows",
                    ))

                wrows: list[tuple[float, float]] | None = None
                if isinstance(sw_obj, dict):
                    fs = sw_obj.get("first_sample")
                    ls = sw_obj.get("last_sample")
                    if _is_strict_int(fs) and _is_strict_int(ls) and 0 <= fs <= ls < len(rows):
                        wrows = rows[fs:ls + 1]
                    else:
                        findings.append(ClauseFinding(
                            "7.8",
                            f"{tag}: sample_window={sw_obj!r} falls outside "
                            f"{len(rows)} on-disk CSV rows",
                        ))
                else:
                    wrows = rows

                # §4.1.2 achieved rate derived from sidecar timestamps
                if wrows is not None:
                    if len(wrows) < 2:
                        findings.append(ClauseFinding(
                            "1.2",
                            f"{tag}: fewer than two samples in graded window; "
                            "achieved rate cannot be derived",
                        ))
                    else:
                        span_s = wrows[-1][0] - wrows[0][0]
                        if span_s <= 0:
                            findings.append(ClauseFinding(
                                "1.2",
                                f"{tag}: non-advancing sidecar timestamps "
                                f"(span={span_s:.6f} s)",
                            ))
                        else:
                            achieved_hz = (len(wrows) - 1) / span_s
                            declared_rates = [
                                r_val for r_val in (pt.get("sample_rate_hz"),
                                                    meas.get("sample_rate_hz"))
                                if _is_positive_number(r_val)
                            ]
                            if achieved_hz < 10.0:
                                findings.append(ClauseFinding(
                                    "1.2",
                                    f"{tag}: sidecar timestamps imply {achieved_hz:.2f} Hz "
                                    "achieved (< 10.0 Hz minimum)",
                                ))
                            elif declared_rates and achieved_hz < max(declared_rates) * 0.8:
                                findings.append(ClauseFinding(
                                    "1.2",
                                    f"{tag}: sidecar timestamps imply {achieved_hz:.2f} Hz "
                                    f"vs declared {max(declared_rates)!r} Hz",
                                ))

        integral_obj = fe.get("integral")
        if integral_obj is not None and rows is not None:
            if isinstance(sw_obj, dict):
                fs = sw_obj.get("first_sample")
                ls = sw_obj.get("last_sample")
                target_rows = (rows[fs:ls + 1]
                               if (_is_strict_int(fs) and _is_strict_int(ls)
                                   and 0 <= fs <= ls < len(rows))
                               else None)
            else:
                target_rows = rows

            if target_rows is not None:
                rederived_j = integrate_trapezoid_csv_v1(target_rows)
                decl_val = integral_obj.get("value")
                if not _is_finite_number(decl_val) or abs(rederived_j - decl_val) > 1e-6:
                    findings.append(ClauseFinding(
                        "7.6",
                        f"{tag}: re-integrated trapezoid-csv-v1 yields "
                        f"{rederived_j:.6f} J vs declared integral.value={decl_val!r}",
                    ))

        # §4.7.7 arm-specific headline linkage (runs with or without disk files)
        if integral_obj is not None:
            decl_val = integral_obj.get("value")
            if _is_finite_number(decl_val):
                if role == "fp16_baseline":
                    fp16_mj = res.get("fp16_energy_per_token_mj")
                    n_tok = res.get("tokens_generated")
                    if not (_is_finite_number(fp16_mj) and _is_whole_number(n_tok) and n_tok > 0):
                        findings.append(ClauseFinding(
                            "7.7",
                            f"{tag}: FP16 integral link unverifiable without positive "
                            "tokens_generated and fp16_energy_per_token_mj",
                        ))
                    else:
                        implied_fp16_j = fp16_mj * float(n_tok) / 1000.0
                        tol_fp16 = 5e-7 * (float(n_tok) + 1.0)
                        if abs(decl_val - implied_fp16_j) > tol_fp16:
                            findings.append(ClauseFinding(
                                "7.7",
                                f"{tag}: integral.value={decl_val!r} disagrees with "
                                f"FP16 headline ({implied_fp16_j:.6f} J)",
                            ))
                else:
                    total_j = res.get("total_energy_joules")
                    if _is_finite_number(total_j) and abs(decl_val - total_j) > 5e-4:
                        findings.append(ClauseFinding(
                            "7.7",
                            f"{tag}: integral.value={decl_val!r} disagrees with "
                            f"results.total_energy_joules={total_j!r}",
                        ))

        audits.append(L0SidecarAudit(
            index=idx,
            file=rel_name,
            role=role,
            stream=stream,
            sha256_actual=actual_sha,
            bytes_actual=actual_len,
            rows_parsed=(len(rows) if rows is not None else None),
            achieved_hz=(round(achieved_hz, 4) if achieved_hz is not None else None),
            rederived_joules=(round(rederived_j, 6) if rederived_j is not None else None),
        ))

    fp16_window_indices = [
        idx for idx, fe in enumerate(files)
        if fe.get("role") == "fp16_baseline"
        and (fe.get("stream") == "measure_window" or fe.get("integral") is not None)
    ]
    if len(fp16_window_indices) > 1:
        findings.append(ClauseFinding(
            "7.7",
            f"power_trace.files has {len(fp16_window_indices)} fp16_baseline "
            f"measure-window/integral entries (indices {fp16_window_indices})",
        ))


def verify_protocol_core(
    report: dict[str, Any],
    report_dir: Path | None = None,
) -> tuple[list[ClauseFinding], list[L0SidecarAudit]]:
    """Run all Protocol v1.1/v1.2 MUST checks independently."""
    findings: list[ClauseFinding] = []
    audits: list[L0SidecarAudit] = []

    measured_claim = _verify_version_and_provenance(report, findings)
    _verify_baseline_and_headlines(report, measured_claim, findings)
    _verify_workload_and_engine(report, findings)
    _verify_window_and_protocol_version(report, measured_claim, findings)
    _verify_software_and_provenance(report, findings)
    _verify_quality_block(report, findings)
    _verify_thermal_block(report, findings)
    _verify_power_trace_l0(report, measured_claim, report_dir, findings, audits)
    return findings, audits


# ------------------------------------ Layer 4: Dataset-Eligibility Extras ---

def verify_dataset_eligible(
    report: dict[str, Any],
    report_dir: Path | None = None,
) -> list[ClauseFinding]:
    """Run dataset-eligibility extras beyond core protocol conformance."""
    findings: list[ClauseFinding] = []
    res = report.get("results") or {}
    pt = report.get("power_trace") or {}
    files = pt.get("files") or []

    if "power_trace" not in report or not files:
        findings.append(ClauseFinding(
            "5/4.4.3",
            "power_trace sidecar evidence missing (required for dataset-eligible)",
        ))
    else:
        for idx, fe in enumerate(files):
            rel_name = str(fe.get("file", ""))
            tag = f"power_trace.files[{idx}] ({rel_name or '?'})"
            if _escapes_directory(rel_name):
                findings.append(ClauseFinding(
                    "5/4.4.3",
                    f"{tag}: sidecar path escapes the report directory",
                ))
            elif report_dir is None:
                findings.append(ClauseFinding(
                    "5/4.4.3",
                    f"{tag}: sidecar presence cannot be verified without report_dir",
                ))
            else:
                sidecar_path = report_dir / rel_name
                if not sidecar_path.is_file():
                    findings.append(ClauseFinding(
                        "5/4.4.3",
                        f"{tag}: sidecar file {rel_name!r} is missing next to the report",
                    ))
                else:
                    try:
                        raw_bytes = sidecar_path.read_bytes()
                    except OSError:
                        raw_bytes = None
                    if raw_bytes is not None:
                        decl_sha = fe.get("sha256")
                        if decl_sha is not None:
                            actual_sha = hashlib.sha256(raw_bytes).hexdigest()
                            if actual_sha != decl_sha:
                                findings.append(ClauseFinding(
                                    "5/4.4.3",
                                    f"{tag}: on-disk sha256 {actual_sha[:16]}... "
                                    "differs from declared digest",
                                ))
                        decl_bytes = fe.get("bytes")
                        if _is_strict_int(decl_bytes) and decl_bytes != len(raw_bytes):
                            findings.append(ClauseFinding(
                                "5/4.4.3",
                                f"{tag}: on-disk byte count {len(raw_bytes)} "
                                f"differs from declared bytes={decl_bytes}",
                            ))

        for req_role in _expected_l0_roles(report, files):
            if not any(isinstance(fe, dict) and fe.get("role") == req_role and _is_full_l0_entry(fe)
                       for fe in files):
                findings.append(ClauseFinding(
                    "5/4.4.3",
                    f"power_trace.files lacks a full-L0 measure_window sidecar "
                    f"for role {req_role!r}",
                ))

    if (report.get("measurement") or {}).get("sample_rate_hz") is None:
        findings.append(ClauseFinding("1.2", "measurement.sample_rate_hz not recorded"))

    if res.get("basis") != "measured":
        findings.append(ClauseFinding(
            "C", f"results.basis={res.get('basis')!r}; dataset release requires 'measured'"))

    engine = report.get("engine") or {}
    eng_name = str(engine.get("name") or "").strip().lower()
    if eng_name and eng_name != "transformers":
        findings.append(ClauseFinding(
            "C",
            f"engine.name={engine.get('name')!r}: cross-engine runs are engine-relative "
            "and cannot be pooled into the transformers reference dataset",
        ))
    return findings


# ------------------------------------------------------- Public Entrypoints --

def verify_report_detailed(
    report: Any,
    schema: dict[str, Any],
    profile: str = "v1.1-core",
    report_dir: Path | None = None,
) -> VerificationSummary:
    """Cross-check ``report`` and return structured verdict + audit data."""
    if profile not in SUPPORTED_PROFILES:
        raise ValueError(f"unknown profile {profile!r}; expected one of {SUPPORTED_PROFILES}")

    schema_errs = check_schema_structure(report, schema)
    if schema_errs:
        return VerificationSummary(
            verdict="schema-invalid",
            findings=(),
            schema_errors=tuple(schema_errs),
            notes=(),
            l0_audit=(),
        )

    core_findings, audits = verify_protocol_core(report, report_dir)
    if core_findings:
        return VerificationSummary(
            verdict="schema-valid",
            findings=tuple(core_findings),
            schema_errors=(),
            notes=(),
            l0_audit=tuple(audits),
        )

    if profile == "v1.1-core":
        return VerificationSummary(
            verdict="protocol-conformant",
            findings=(),
            schema_errors=(),
            notes=(),
            l0_audit=tuple(audits),
        )

    dataset_findings = verify_dataset_eligible(report, report_dir)
    if dataset_findings:
        return VerificationSummary(
            verdict="protocol-conformant",
            findings=tuple(dataset_findings),
            schema_errors=(),
            notes=(),
            l0_audit=tuple(audits),
        )

    return VerificationSummary(
        verdict="dataset-eligible",
        findings=(),
        schema_errors=(),
        notes=DATASET_LEVEL_NOTES,
        l0_audit=tuple(audits),
    )


def verify_report(
    report: Any,
    schema: dict[str, Any],
    profile: str = "v1.1-core",
    report_dir: Path | None = None,
) -> tuple[str, list[str], list[str]]:
    """Return ``(verdict, violations, notes)`` matching the validator contract."""
    summary = verify_report_detailed(report, schema, profile, report_dir)
    return summary.verdict, summary.formatted_violations(), list(summary.notes)


class _Exit64Parser(argparse.ArgumentParser):
    """Route CLI usage errors to exit 64 (EX_USAGE) instead of colliding with 2."""

    def error(self, message: str):  # pragma: no cover - exercised via subprocess
        self.print_usage(sys.stderr)
        print(f"error: {message}", file=sys.stderr)
        sys.exit(64)


def main(argv: list[str] | None = None) -> int:
    parser = _Exit64Parser(
        prog="independent_verify.py",
        description="Code-disjoint zero-dependency EcoCompute Protocol v1.2 & L0 cross-check",
    )
    parser.add_argument("report", help="path to an energy.json report")
    parser.add_argument(
        "--profile",
        choices=SUPPORTED_PROFILES,
        default="v1.1-core",
        help="v1.1-core (Protocol v1.1/v1.2 MUSTs) or dataset-eligible",
    )
    parser.add_argument(
        "--schema",
        default=str(DEFAULT_SCHEMA_PATH),
        help=f"path to JSON schema (default: {DEFAULT_SCHEMA_PATH})",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit machine-readable JSON output including L0 sidecar audit",
    )
    args = parser.parse_args(argv)

    try:
        report = json.loads(Path(args.report).read_text(encoding="utf-8"))
        schema = json.loads(Path(args.schema).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: cannot read input: {exc}", file=sys.stderr)
        return 3

    summary = verify_report_detailed(
        report, schema, args.profile, Path(args.report).resolve().parent
    )
    violations = summary.formatted_violations()

    if args.json:
        payload = {
            "verifier": "code-disjoint-stdlib-crosscheck",
            "report": args.report,
            "profile": args.profile,
            "verdict": summary.verdict,
            "violations": violations,
            "notes": list(summary.notes),
            "l0_audit": [dataclasses.asdict(a) for a in summary.l0_audit],
        }
        print(json.dumps(payload, indent=2))
    else:
        sv = report.get("schema_version", "?") if isinstance(report, dict) else "?"
        print(f"== EcoCompute code-disjoint cross-check ({args.profile}) ==")
        print(f"schema-valid:        {'yes' if summary.verdict != 'schema-invalid' else 'no'} ({sv})")
        if summary.verdict == "schema-invalid":
            print(f"schema error:        {violations[0]}")
        elif violations:
            print(f"protocol violations: {len(violations)}")
            for item in violations:
                print(f"  - {item}")
        else:
            print("protocol violations: 0")
        print(f"verdict:             {summary.verdict}")
        for note in summary.notes:
            print(f"note:                {note}")

    if summary.verdict == "schema-invalid":
        return 2
    if summary.verdict == "schema-valid" or (args.profile == "dataset-eligible" and violations):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
