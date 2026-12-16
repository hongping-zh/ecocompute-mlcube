#!/usr/bin/env python3
"""EcoCompute report validator: schema-valid is not protocol-conformant.

The JSON schema (schema/energy.schema.json) checks STRUCTURE. It cannot check
cross-field semantics ("an NF4 report must carry a same-session FP16 baseline",
"basis: measured requires direct-NVML sampling", "the thermal block must be
present and honest"). Those are Protocol v1.1 MUSTs, and this tool checks them.

Three verdicts, deliberately distinct:

  schema-valid          passes energy.schema.json structure validation
  protocol-conformant   schema-valid AND every Protocol v1.1 MUST holds
                        (--profile v1.1-core)
  dataset-eligible      protocol-conformant AND the reportability extras
                        (--profile dataset-eligible); replication counts and
                        review are dataset-level and flagged as such

Exit codes: 0 conformant/eligible, 1 schema-valid but violations,
2 schema-invalid, 3 cannot read/parse input, 64 usage error
(EX_USAGE). argparse's default usage exit is 2, which would collide
with schema-invalid; usage errors are rerouted to 64.

Usage:
  python tools/validate.py report.json
  python tools/validate.py report.json --profile dataset-eligible
  ecocompute validate --profile v1.1-core report.json   (container CLI alias)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

try:
    import jsonschema
except ImportError:  # standard-library fallback: the container image has no jsonschema
    jsonschema = None

REPO = Path(__file__).resolve().parent.parent
DEFAULT_SCHEMA = REPO / "schema" / "energy.schema.json"

PROFILES = ("v1.1-core", "dataset-eligible")


class Violation:
    def __init__(self, clause, text, hint=""):
        self.clause = clause      # e.g. "2.1"
        self.text = text          # one-line statement of what failed
        self.hint = hint          # optional fix hint


def _fmt(v: "Violation") -> str:
    line = f"[\u00a74.{v.clause}] {v.text}"
    if v.hint:
        line += f"\n       fix: {v.hint}"
    return line


def _path_escapes_report_dir(fp: str) -> bool:
    """True when a sidecar reference could resolve outside the report
    directory (absolute path, drive letter, or a '..' segment)."""
    return (PurePosixPath(fp).is_absolute()
            or PureWindowsPath(fp).is_absolute()
            or PureWindowsPath(fp).drive != ""
            or ".." in PurePosixPath(fp).parts
            or ".." in PureWindowsPath(fp).parts)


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


def _builtin_schema_errors(node, schema, path="") -> list[str]:
    """Dependency-free draft-07 subset check covering every construct in
    schema/energy.schema.json: type/const/enum/minimum/pattern/minLength/
    required/properties/additionalProperties/items/allOf/if-then-else.

    Mirrors entrypoint._check_against_schema so the standalone validator (and
    the validator inside the container image, which ships no jsonschema) grade
    a report exactly as the image's built-in checker does. An assertion keyword
    this checker does not implement is reported as an error, not waved through.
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
                errors += _builtin_schema_errors(node[key], sub,
                                                 "%s.%s" % (path, key) if path else key)
        extra = schema.get("additionalProperties")
        if isinstance(extra, dict):
            for key, value in node.items():
                if key not in properties:
                    errors += _builtin_schema_errors(
                        value, extra, "%s.%s" % (path, key) if path else key)
        elif extra is False:
            for key in node:
                if key not in properties:
                    errors.append("%s: additional property '%s' is not allowed"
                                  % (loc, key))
    if isinstance(node, list) and isinstance(schema.get("items"), dict):
        for i, value in enumerate(node):
            errors += _builtin_schema_errors(
                value, schema["items"], "%s[%d]" % (path, i))
    for sub in schema.get("allOf", []):
        errors += _builtin_schema_errors(node, sub, path)
    if "if" in schema:
        if not _builtin_schema_errors(node, schema["if"], path):
            if "then" in schema:
                errors += _builtin_schema_errors(node, schema["then"], path)
        elif "else" in schema:
            errors += _builtin_schema_errors(node, schema["else"], path)
    return errors


def check_schema(report, schema) -> str | None:
    """Returns None on success, a compact message on failure."""
    if jsonschema is None:
        errors = _builtin_schema_errors(report, schema)
        return "; ".join(errors[:4]) if errors else None
    try:
        jsonschema.validate(report, schema)
        return None
    except jsonschema.ValidationError as e:
        path = "/".join(str(p) for p in e.absolute_path) or "<root>"
        return f"{e.message} (at {path})"


def check_protocol_v11_core(r: dict, report_dir: Path | None = None) -> list[Violation]:
    """Every Protocol v1.1 MUST that is machine-checkable from a single report.

    Clause numbers refer to the normative document
    'EcoCompute Measurement Protocol v1.1' (DOI 10.5281/zenodo.22958675).

    A report that does not RECORD a protocol-required fact (window, decoding,
    arm order, iterations, ...) cannot be verified against it - it is
    schema-valid, never protocol-conformant. Honest failure states
    (steady_state_reached: false, thermal basis: unavailable) are still
    valid; a results.basis other than measured is not protocol-conformant.
    Provenance is two-way (measured <-> direct-nvml), and arithmetic checks
    on fields the report carries are never gated on that label.

    report_dir: directory holding the report's sidecar CSVs. When given, the
    L0 recompute clauses (4.7.5-4.7.8) re-derive the declared digests and
    integrals from the files on disk; when None (dict-only callers such as
    unit tests) they are skipped. The digest is checked over RAW BYTES -
    no line-ending normalization, so the reader-side bit-for-bit claim holds.
    """
    v: list[Violation] = []
    sv = r.get("schema_version", "")
    w = r.get("workload", {}) or {}
    m = r.get("measurement", {}) or {}
    res = r.get("results", {}) or {}
    sw = r.get("software", {}) or {}
    th = r.get("thermal")

    basis = res.get("basis")
    src = r.get("measurement_source", "")
    precision = w.get("precision")

    # --- 4.5.2 version floor: conformance is defined against 1.2+ ---
    if sv == "ecocompute-energy/1.0":
        v.append(Violation(
            "5.2", f"schema_version {sv!r} predates the protocol floor "
            "(conformance is defined against ecocompute-energy/1.2 or later)",
            "a 1.0 report can be schema-valid but never protocol-conformant"))

    # --- 4.1 Power measurement ---
    # Provenance is a two-way contract, and protocol conformance only exists
    # for a measured report: a self-declared `basis` must not be able to
    # relabel a measurement as derived and switch the measured-report checks
    # off. Every combination other than measured + direct-nvml is flagged.
    if basis == "measured" and src != "direct-nvml":
        v.append(Violation(
            "1.4", "basis: measured requires measurement_source: direct-nvml "
            f"(found {src!r})",
            "values derived from TDP or vendor typical power MUST NOT be "
            "reported as measurements"))
    elif src == "direct-nvml" and basis != "measured":
        v.append(Violation(
            "1.4", "measurement_source: direct-nvml requires results.basis: "
            f"measured (found {basis!r})",
            "direct-NVML telemetry is an on-device measurement; a report that "
            "did not measure on-device MUST NOT label itself direct-nvml"))
    elif basis != "measured":
        v.append(Violation(
            "1.4", f"results.basis is {basis!r}; protocol conformance requires "
            "a measured report (basis: measured, measurement_source: "
            "direct-nvml)",
            "a report that fell back to dataset-derived values must name the "
            "fallback and is schema-valid at best, never protocol-conformant"))
    measured_claim = basis == "measured" or src == "direct-nvml"
    if measured_claim:
        method = str(m.get("method") or "")
        if "nvml" not in method.lower():
            v.append(Violation(
                "1.1", f"measurement.method is {m.get('method')!r}; a measured "
                "report MUST record NVML on-device GPU-package power sampling",
                "any non-NVML method (TDP math, vendor tools, wall meter) "
                "MUST NOT back a basis: measured claim"))
    rate = m.get("sample_rate_hz")
    if rate is not None and rate < 10:
        v.append(Violation(
            "1.2", f"sample_rate_hz is {rate!r}, below the 10 Hz minimum",
            "the report MUST record the ACHIEVED rate, and it MUST be >= 10 Hz"))

    # --- 4.2 Baseline: EVERY non-FP16 precision, not just NF4/INT8 ---
    if precision != "FP16" and measured_claim:
        if res.get("vs_fp16_energy_pct") is None or res.get("fp16_energy_per_token_mj") is None:
            v.append(Violation(
                "2.1", f"{precision or 'quantized'} measured report lacks the "
                "same-session FP16 baseline fields (vs_fp16_energy_pct / "
                "fp16_energy_per_token_mj)",
                "a quantized run without a same-session FP16 baseline MUST NOT "
                "yield a vs-FP16 claim"))
    # 4.2.1 arithmetic: the vs-FP16 claim IS the per-token energy ratio
    # minus one, not a free-standing number. Stored at one decimal, so
    # +/-0.05 of storage rounding is allowed on top of the ratio's own
    # (negligible) rounding.
    e_mj = res.get("energy_per_token_mj")
    f_mj = res.get("fp16_energy_per_token_mj")
    vs = res.get("vs_fp16_energy_pct")
    if isinstance(e_mj, (int, float)) and not isinstance(e_mj, bool) \
            and isinstance(f_mj, (int, float)) and not isinstance(f_mj, bool) \
            and f_mj > 0 and isinstance(vs, (int, float)) \
            and not isinstance(vs, bool):
        implied_vs = (e_mj / f_mj - 1.0) * 100.0
        if abs(vs - implied_vs) > 0.0501:
            v.append(Violation(
                "2.1", f"vs_fp16_energy_pct is {vs!r} but "
                f"energy_per_token_mj {e_mj!r} / fp16_energy_per_token_mj "
                f"{f_mj!r} implies {implied_vs:.2f}%",
                "the vs-FP16 figure must follow from the two stored "
                "per-token headlines; a claim that contradicts them is not "
                "a baseline comparison"))

    # --- 4.7.7 headline chain: total = per-token x tokens ---
    # The L0 sidecar links to total_energy_joules, and total is linked to
    # nothing downstream: a report could shrink energy_per_token_mj (and
    # re-state vs-FP16 to match) while every sidecar digest, integral and
    # total stayed intact, and still pass. The site and the paper quote the
    # per-token and vs-FP16 headlines, so "re-derivable bit-for-bit" must
    # hold for them too: the per-token figure times the token count has to
    # reproduce the stored total. Both are stored rounded (total to 1 mJ,
    # mJ/token to 0.001 mJ, i.e. up to 0.5 uJ per token over the run).
    #
    # The chain is arithmetic on fields the report actually carries, so it
    # must not hang on the self-declared basis label: measured reports must
    # carry every field, and any report whose three chain fields are present
    # (whatever its labels say) must still close the arithmetic.
    base_total = res.get("total_energy_joules")
    n_tok = res.get("tokens_generated")
    total_ok = isinstance(base_total, (int, float)) \
        and not isinstance(base_total, bool) and base_total > 0
    n_ok = isinstance(n_tok, (int, float)) and not isinstance(n_tok, bool) \
        and float(n_tok).is_integer() and n_tok > 0
    e_ok = isinstance(e_mj, (int, float)) and not isinstance(e_mj, bool) \
        and e_mj > 0
    check_chain = False
    if measured_claim:
        if not total_ok:
            v.append(Violation(
                "7.7", "measured report without a positive "
                f"results.total_energy_joules (found {base_total!r})",
                "the total is the link the measure-window integral checks "
                "against; a measured report that omits it severs the L0 "
                "chain at its first edge"))
        elif not n_ok:
            v.append(Violation(
                "7.7", "measured report without a positive integer "
                f"results.tokens_generated (found {n_tok!r})",
                "without the token count the per-token headline cannot be "
                "aggregated back to the total - an unverifiable claim is "
                "not a passing one"))
        elif not e_ok:
            v.append(Violation(
                "7.7", f"results.energy_per_token_mj is {e_mj!r} on a "
                "measured report",
                "the per-token headline is the number the site and the paper "
                "quote; a measured report MUST record it as a positive number "
                "- the chain starts here"))
        else:
            check_chain = True
    elif total_ok and n_ok and e_ok:
        check_chain = True
    if check_chain:
        implied_total = e_mj * float(n_tok) / 1000.0
        tol_total = 5e-4 + 5e-7 * float(n_tok)
        if abs(base_total - implied_total) > tol_total:
            v.append(Violation(
                "7.7", f"results.total_energy_joules {base_total!r} does "
                f"not round to energy_per_token_mj {e_mj!r} x "
                f"tokens_generated {n_tok!r} = {implied_total:.6f} J",
                "the headline chain must close: total = per-token x "
                "tokens (mJ-per-token storage floor allowed). The sidecar "
                "integral and the vs-FP16 ratio both hang off these two "
                "numbers; when they disagree, at least one of them is "
                "not the measurement"))

    # --- 4.3 Workload ---
    if w.get("batch_size") != 1:
        v.append(Violation(
            "3.1", f"batch_size is {w.get('batch_size')!r}, protocol core is batch 1",
            "additional batch sizes are a 4.8 MAY and must be labelled "
            "separately; they do not qualify for the v1.1-core profile"))
    tpr = m.get("tokens_per_run")
    if tpr is None:
        v.append(Violation(
            "3.2", "tokens_per_run not recorded (protocol core is 256)",
            "an unrecorded length cannot be verified; other token counts are a "
            "4.8 MAY and must be labelled separately"))
    elif tpr != 256:
        v.append(Violation(
            "3.2", f"tokens_per_run is {tpr!r}, protocol core is 256",
            "other token counts are a 4.8 MAY and must be labelled separately"))
    it = m.get("iterations")
    if it is None:
        v.append(Violation(
            "3.2", "decode iterations not recorded (protocol core is 10)",
            "the iterations-to-aggregation rule (pooled ratio) presumes 10; an "
            "unrecorded count cannot be verified"))
    elif it != 10:
        v.append(Violation(
            "3.2", f"decode iterations is {it!r}, protocol core is 10",
            "other counts are a 4.8 MAY and must be labelled separately"))
    # 4.3.2 arithmetic: the generation window produces
    # tokens_per_run x iterations tokens, and results.tokens_generated is
    # the aggregate of exactly those runs. A total that contradicts the
    # recorded counts breaks every per-token number derived from it.
    tg = res.get("tokens_generated")
    if isinstance(tpr, (int, float)) and not isinstance(tpr, bool) \
            and isinstance(it, (int, float)) and not isinstance(it, bool) \
            and isinstance(tg, (int, float)) and not isinstance(tg, bool) \
            and float(tg).is_integer() and tg != tpr * it:
        v.append(Violation(
            "3.2", f"tokens_generated is {tg!r} but tokens_per_run {tpr!r} "
            f"x iterations {it!r} = {tpr * it!r}",
            "the headline aggregates the per-run decode counts; a total "
            "that contradicts them undoes the tokens-to-energy arithmetic"))
    dec = w.get("decoding")
    if dec is None:
        v.append(Violation(
            "3.2", "decoding strategy not recorded (protocol core is greedy)",
            "record workload.decoding: greedy (do_sample=false); sampling "
            "decoding is a 4.8 MAY and must be labelled separately"))
    elif dec != "greedy":
        v.append(Violation(
            "3.2", f"workload.decoding is {dec!r}, protocol core is greedy "
            "decoding", "sampling decoding is a 4.8 MAY, labelled separately"))
    if m.get("warmup") is None or m.get("warmup") < 1:
        v.append(Violation(
            "3.4", "warm-up missing or zero",
            "warm-up MUST precede measurement (excluded from the window by 4.4)"))
    if w.get("context_length") is None:
        v.append(Violation("3.3", "context_length not recorded"))

    # --- 4.3 Engine identity (schema 1.3-r6): no relabelling ---
    # NF4/INT8 mean bitsandbytes quantization in the transformers reference
    # stack. A foreign engine (llama.cpp GGUF, ...) must not borrow them.
    eng = r.get("engine") or {}
    eng_name = str(eng.get("name") or "").strip().lower()
    if eng and eng_name != "transformers" and precision in ("NF4", "INT8"):
        v.append(Violation(
            "3.2", f"engine.name is {eng.get('name')!r} but precision is "
            f"{precision!r}: NF4/INT8 are bitsandbytes reference-stack labels",
            "record the honest artifact in engine.model_format; relabelling a "
            "foreign format (e.g. GGUF Q4_K_M as NF4) must not pass validation"))

    # --- 4.4 Measurement window ---
    win = m.get("window")
    if win is None:
        v.append(Violation(
            "4.1", "measurement window not stated (protocol core is the "
            "generation window)",
            "the window definition MUST travel with every energy claim (4.4.2); "
            "record measurement.window: generation"))
    elif win != "generation":
        v.append(Violation(
            "4.1", f"measurement.window is {win!r}; protocol core is the "
            "generation window (model load, quantization and warm-up excluded)"))

    # --- 4.5 Report contents ---
    pkgs = sw.get("packages", {}) or {}
    missing_pkg = [p for p in ("torch", "transformers", "bitsandbytes") if not pkgs.get(p)]
    if not sw:
        v.append(Violation(
            "5.1", "software block missing",
            "the full version set actually used MUST be recorded"))
    else:
        if not sw.get("python"):
            v.append(Violation("5.1", "software.python missing"))
        if missing_pkg:
            v.append(Violation(
                "5.1", f"software.packages missing: {', '.join(missing_pkg)}",
                "quantization kernels change between releases; two reports are "
                "only comparable when these agree"))
        if not sw.get("nvidia_driver"):
            v.append(Violation("5.1", "software.nvidia_driver missing"))
    if sw.get("differs_from_reference_pins") and sw.get("matches_reference_pins") is not False:
        v.append(Violation(
            "5.3", "differs_from_reference_pins is non-empty but "
            "matches_reference_pins is not false",
            "a run on a different stack is real but MUST be flagged as not "
            "directly comparable"))

    # --- 5.4 provenance container identity: shape only (traceability,
    # not endorsement: the value is stamped by whoever ran the build) ---
    prov = r.get("provenance") or {}
    if prov:
        for key in ("code_commit", "image"):
            val = prov.get(key)
            if val is not None and (not isinstance(val, str) or not val.strip()):
                v.append(Violation(
                    "5.4", f"provenance.{key} must be a non-empty string",
                    "container identity is recorded at image build time; the "
                    "validator checks the shape, not the truth of the value"))

    # --- 4.6 Thermal state ---
    if th is None:
        v.append(Violation(
            "6.1", "thermal block missing",
            "the report MUST record the thermal block (warm-up count, "
            "temperatures at start/steady/end/peak)"))
    else:
        if th.get("mode") not in ("cold", "steady"):
            v.append(Violation("6.3", f"thermal.mode is {th.get('mode')!r}, "
                              "must be one thermal mode: cold or steady"))
        if th.get("basis") not in ("measured", "unavailable"):
            v.append(Violation(
                "6.4", f"thermal.basis is {th.get('basis')!r}",
                "a card without a sensor MUST report basis: unavailable "
                "rather than inventing a value"))
        if th.get("basis") == "measured":
            # 4.6.1: warm-up count + temperatures at start/end/peak are
            # unconditionally required; the steady temperature is excused
            # only by the honest steady_state_reached: false (4.6.4).
            for f in ("warmup_runs", "cooldown_s", "temperature_start_c",
                      "temperature_end_c", "temperature_peak_c"):
                if th.get(f) is None:
                    v.append(Violation(
                        "6.1", f"thermal.{f} missing (thermal.basis: measured "
                        "MUST record it)",
                        "4.6.1: warm-up count, cooldown and start/end/peak "
                        "temperatures MUST be recorded"))
            if th.get("temperature_steady_c") is None and th.get("steady_state_reached") is not False:
                v.append(Violation(
                    "6.1", "thermal.temperature_steady_c missing without the "
                    "honest steady_state_reached: false marker",
                    "either record the steady temperature, or declare the arm "
                    "never settled (4.6.4)"))
        # 4.6.2 arm order: randomised/counterbalanced, or a disclosed deviation
        ao = th.get("arm_order")
        if ao is None:
            v.append(Violation(
                "6.2", "arm order not recorded",
                "MUST be randomised or counterbalanced; a fixed order is a "
                "deviation that MUST be disclosed - record thermal.arm_order"))
        elif ao in ("randomized", "counterbalanced"):
            if th.get("basis") == "measured" and not str(th.get("note") or "").strip():
                v.append(Violation(
                    "6.2", "randomized arm order recorded without the session "
                    "note (seed/sequence)",
                    "4.6.2's randomization is replayable only when the seed "
                    "and the order it produced travel with the report - "
                    "record them in thermal.note"))
        elif isinstance(ao, str) and ao.lower().startswith("fixed"):
            if not str(th.get("note") or "").strip():
                v.append(Violation(
                    "6.2", "fixed arm order recorded but the deviation is not "
                    "disclosed (thermal.note is empty)",
                    "a fixed order is a deviation that MUST be disclosed"))
        else:
            v.append(Violation(
                "6.2", f"thermal.arm_order is {ao!r}",
                "allowed: randomized, counterbalanced, or a fixed-order "
                "disclosure such as 'fixed (deviation disclosed in note)'"))
        # 4.6.2 enforced cooldown: on the default randomized path the report
        # MUST record that the wait ran and whether the card actually returned
        # to idle. (Pre-r9 reports ran a fixed order and predate the
        # cooldown_converged field; they are graded on the fixed-order
        # deviation instead.) cooldown_s may be 0 when the card was already
        # at its idle reference; false convergence is a real failure of the
        # arm separation, not a hidden footnote. An explicit null is the
        # schema's "no enforced wait ran" state (no idle reference to converge
        # to, or cooldown disabled): not a timeout, but it MUST be disclosed
        # in the note - an absent field is still not recorded.
        if th.get("basis") == "measured" and ao in ("randomized", "counterbalanced"):
            cs = th.get("cooldown_s")
            if cs is None:
                v.append(Violation(
                    "6.2", "thermal.cooldown_s not recorded on a measured arm",
                    "4.6.2: record the enforced cooldown's actual wait"))
            elif not (isinstance(cs, (int, float)) and not isinstance(cs, bool)
                      and cs >= 0):
                v.append(Violation(
                    "6.2", f"thermal.cooldown_s is {cs!r}",
                    "seconds waited must be a non-negative number"))
            if "cooldown_converged" not in th:
                v.append(Violation(
                    "6.2", "thermal.cooldown_converged not recorded on a "
                    "randomized measured arm",
                    "4.6.2: whether the card returned to its idle reference "
                    "MUST be recorded (false is honest, absent is not)"))
            else:
                cc = th.get("cooldown_converged")
                if cc is False:
                    v.append(Violation(
                        "6.2", "thermal.cooldown_converged is false: the enforced "
                        "cooldown timed out",
                        "the arm began before the card returned to idle; the "
                        "4.6.2 separation did not complete - cool the card and "
                        "re-run (raise --cooldown_max_s if needed)"))
                elif cc is None:
                    if (isinstance(cs, (int, float)) and not isinstance(cs, bool)
                            and cs > 0):
                        v.append(Violation(
                            "6.2", f"thermal.cooldown_converged is null but "
                            f"cooldown_s is {cs}: a wait ran without a recorded "
                            "outcome",
                            "null is for a cooldown that did not run (cooldown_s: "
                            "0); a wait that ran records true (reached idle) or "
                            "false (timed out)"))
                    elif "cooldown" not in str(th.get("note") or "").lower():
                        v.append(Violation(
                            "6.2", "thermal.cooldown_converged is null (no "
                            "enforced cooldown ran) and thermal.note does not "
                            "disclose it",
                            "4.6.2: a cooldown that did not run is a deviation "
                            "that MUST be disclosed in thermal.note"))
        # The baseline arm's cooldown is optional (schema 1.3-r10); when
        # present, false (a timed-out wait) or a negative wait is graded like
        # the primary arm's.
        fcs = res.get("fp16_cooldown_s")
        if fcs is not None and not (isinstance(fcs, (int, float))
                                    and not isinstance(fcs, bool) and fcs >= 0):
            v.append(Violation(
                "6.2", f"results.fp16_cooldown_s is {fcs!r}",
                "the baseline arm's wait must be a non-negative number"))
        fcc = res.get("fp16_cooldown_converged")
        if fcc is False:
            v.append(Violation(
                "6.2", "results.fp16_cooldown_converged is false: the "
                "baseline arm's enforced cooldown timed out",
                "the FP16 baseline began before the card returned to idle; "
                "the 4.6.2 separation did not complete - cool the card and "
                "re-run (raise --cooldown_max_s if needed)"))
        # honest failure states are VALID: steady_state_reached=false and
        # basis=unavailable pass - only fabrication fails.

    # --- 4.7 Power-trace L0 verifiability fields (schema 1.3-r7) ---
    # The per-file sha256/bytes/sample_window/integral fields are optional
    # (backward compatibility), but WHEN PRESENT they must be coherent:
    # structural shape (pattern/enum/minimum) is the schema's job; THIS block
    # is the cross-field semantics a single-file schema cannot express.
    pt = r.get("power_trace") or {}
    if pt:
        l0r = pt.get("l0_revision")
        for i, fe in enumerate(pt.get("files") or []):
            tag = f"power_trace.files[{i}] ({fe.get('file', '?')})"
            stream = fe.get("stream", "whole_run")  # absent = pre-r7 whole-run
            if l0r == "1.3-r7" and "sha256" not in fe:
                v.append(Violation(
                    "7.1", f"{tag}: l0_revision 1.3-r7 requires every "
                    "sidecar file to carry a sha256 digest",
                    "the revision stamp makes presence decidable: a 1.3-r7 "
                    "report with a digest-less file is incomplete, not old"))
            if stream == "measure_window":
                for key in ("sha256", "bytes", "sample_window", "integral"):
                    if key not in fe:
                        v.append(Violation(
                            "7.2", f"{tag}: stream=measure_window files "
                            f"must carry {key}",
                            "the measure-window sidecar is the verification "
                            "target that re-derives total_energy_joules; a "
                            "partial L0 claim must not pass as a full one"))
            sw = fe.get("sample_window")
            if sw is not None:
                fs, ls, n = sw.get("first_sample"), sw.get("last_sample"), fe.get("samples")
                ok = (isinstance(fs, int) and isinstance(ls, int)
                      and 0 <= fs <= ls)
                if ok and isinstance(n, int) and n >= 0 and ls >= n:
                    ok = False
                if not ok:
                    v.append(Violation(
                        "7.4", f"{tag}: sample_window {sw!r} is incoherent "
                        f"with samples={n!r}",
                        "indices are 0-based data rows, both ends inclusive: "
                        "0 <= first_sample <= last_sample < samples must hold"))

            # --- 4.7.5-4.7.8: L0 recompute clauses (need the sidecar on disk) ---
            # Judgement order: digest first (4.7.5, raw bytes, no CRLF
            # normalization), then on-disk metadata (4.7.8), then the
            # integral re-derivation (4.7.6), then the headline link (4.7.7,
            # which is a pure cross-field check and also runs without files).
            #
            # Co-location gate (4.7.5, ungated by declared_sha): pathlib drops
            # report_dir when the right operand carries an anchor (absolute
            # path, drive letter), and '..' segments walk out of the tree —
            # either way the recompute below would read, and certify, a file
            # outside the directory being validated. The published contract
            # ("the sidecar sits next to the report") is enforced here.
            fp = str(fe.get("file", ""))
            escaped = _path_escapes_report_dir(fp)
            if escaped:
                v.append(Violation(
                    "7.5", f"{tag}: the sidecar path {fp!r} escapes the "
                    "report directory (absolute path or '..' segment)",
                    "the co-location contract is what a verdict certifies: "
                    "reference sidecars by bare relative name and validate "
                    "the report in the directory that holds them"))
            declared_sha = fe.get("sha256")
            raw = None
            if not escaped and report_dir is not None:
                # Read the sidecar whenever it sits next to the report, even
                # without a declared digest: a digest-less entry is a pre-L0
                # record in core, but once the file is there its timestamps
                # and row count are still graded - "whole_run", or no digest,
                # must not switch the checks off.
                sidecar = report_dir / str(fe.get("file", ""))
                try:
                    raw = sidecar.read_bytes()
                except OSError:
                    raw = None
                if raw is None:
                    if declared_sha is not None:
                        v.append(Violation(
                            "7.5", f"{tag}: declared a sha256 digest but the "
                            f"sidecar file {fe.get('file')!r} is not found "
                            "next to the report",
                            "an L0 claim must ship its evidence: validate the "
                            "report in the directory that holds its sidecar CSVs"))
                elif declared_sha is not None:
                    actual_sha = hashlib.sha256(raw).hexdigest()
                    if actual_sha != declared_sha:
                        db = fe.get("bytes")
                        if isinstance(db, int) and len(raw) < db:
                            kind = f"truncated: {len(raw)} bytes on disk vs {db} declared"
                        elif isinstance(db, int) and len(raw) > db:
                            kind = f"extended: {len(raw)} bytes on disk vs {db} declared"
                        else:
                            kind = "tampered: byte count matches but content differs"
                        v.append(Violation(
                            "7.5", f"{tag}: recomputed sha256 "
                            f"{actual_sha[:16]}... does not match the "
                            f"declared digest (file looks {kind})",
                            "the sidecar changed after the report was "
                            "generated - restore the original file or "
                            "regenerate the report"))

            rows = None
            if raw is not None:
                rows = _parse_trace_rows(raw)
                if rows is None:
                    v.append(Violation(
                        "7.6", f"{tag}: the sidecar CSV (digest-verified) "
                        "cannot be parsed as t_s,power_w data rows",
                        "the declared digest covers a file that is not a "
                        "valid power-trace CSV"))
                else:
                    n_declared = fe.get("samples")
                    if isinstance(n_declared, int) and n_declared != len(rows):
                        v.append(Violation(
                            "7.8", f"{tag}: samples={n_declared!r} but the "
                            f"sidecar holds {len(rows)} data rows",
                            "the per-file metadata must describe the file the "
                            "digest covers"))
                    if sw is not None:
                        fs2, ls2 = sw.get("first_sample"), sw.get("last_sample")
                        if not (isinstance(fs2, int) and isinstance(ls2, int)
                                and 0 <= fs2 <= ls2 < len(rows)):
                            v.append(Violation(
                                "7.8", f"{tag}: sample_window points outside "
                                f"the sidecar ({len(rows)} data rows on disk)",
                                "indices are 0-based data rows, both ends "
                                "inclusive, and must land inside the file"))

                    # 4.1.2 ACHIEVED rate: the declared sample_rate_hz must
                    # be what the timestamps show, not what was requested.
                    # Without this edge a 1 Hz sidecar behind a declared
                    # 10 Hz window would certify as a 10 Hz measurement -
                    # the digest, window and integral are all self-
                    # consistent at any rate. Every parsed sidecar is
                    # graded, whatever its `stream` label: whole_run is a
                    # second sampler, not an exemption. The graded window
                    # is sample_window when it names a valid slice, else
                    # the whole file.
                    wrows = None
                    if isinstance(sw, dict):
                        fs3, ls3 = sw.get("first_sample"), sw.get("last_sample")
                        if (isinstance(fs3, int) and isinstance(ls3, int)
                                and 0 <= fs3 <= ls3 < len(rows)):
                            wrows = rows[fs3:ls3 + 1]
                    else:
                        wrows = rows
                    if wrows is not None:
                        if len(wrows) < 2:
                            v.append(Violation(
                                "1.2", f"{tag}: the sidecar holds fewer than "
                                "two samples in the graded window; no achieved "
                                "sample rate can be derived",
                                "t_s must span at least one interval so the "
                                "achieved rate can be derived"))
                        else:
                            span = wrows[-1][0] - wrows[0][0]
                            if span <= 0:
                                v.append(Violation(
                                    "1.2", f"{tag}: the sidecar timestamps do "
                                    "not advance; no achieved sample rate can "
                                    "be derived",
                                    "t_s must increase across the window the "
                                    "integral is taken over"))
                            else:
                                achieved = (len(wrows) - 1) / span
                                declared = [
                                    x for x in (pt.get("sample_rate_hz"),
                                                m.get("sample_rate_hz"))
                                    if isinstance(x, (int, float))
                                    and not isinstance(x, bool) and x > 0]
                                # 10 Hz floor with 5% engineering tolerance:
                                # sleep-drift on a healthy 10 Hz sampler
                                # reads 9.8-10.0, never 9.5 or below.
                                if achieved < 10.0 * 0.95:
                                    v.append(Violation(
                                        "1.2", f"{tag}: the sidecar "
                                        f"timestamps imply {achieved:.2f} Hz "
                                        f"achieved ({len(wrows) - 1} "
                                        f"intervals over {span:.3f} s), below "
                                        "the 10 Hz minimum",
                                        "sample_rate_hz must record the "
                                        "ACHIEVED rate; a trace sampled slower "
                                        "than 10 Hz does not meet protocol "
                                        "4.1.2 however consistently it "
                                        "integrates"))
                                elif declared and achieved < max(declared) * 0.8:
                                    v.append(Violation(
                                        "1.2", f"{tag}: the sidecar "
                                        f"timestamps imply {achieved:.2f} Hz "
                                        f"but the report declares "
                                        f"{max(declared)!r} Hz",
                                        "the declared rate must describe the "
                                        "trace the L0 chain re-derives; the "
                                        "sample timestamps are the achieved "
                                        "rate"))

            iv = fe.get("integral")
            if iv is not None and rows is not None:
                # The integral's window is sample_window when it names a valid
                # slice; a whole_run integral with no declared window can only
                # be the whole file. An incoherent window is already flagged
                # by 4.7.4/4.7.8 and is not re-integrated.
                if isinstance(sw, dict):
                    fs2, ls2 = sw.get("first_sample"), sw.get("last_sample")
                    valid_window = (isinstance(fs2, int) and isinstance(ls2, int)
                                    and 0 <= fs2 <= ls2 < len(rows))
                    window = rows[fs2:ls2 + 1] if valid_window else None
                else:
                    window = rows
                rederived = None
                if window is not None:
                    rederived = 0.0
                    for i in range(len(window) - 1):
                        rederived += (window[i][1] + window[i + 1][1]) / 2.0 \
                            * (window[i + 1][0] - window[i][0])
                declared_value = iv.get("value")
                if rederived is None:
                    pass
                elif not isinstance(declared_value, (int, float)) \
                        or isinstance(declared_value, bool) \
                        or abs(rederived - declared_value) > 1e-6:
                    v.append(Violation(
                        "7.6", f"{tag}: re-integrated the in-window sidecar "
                        f"rows to {rederived:.6f} J, but the report declares "
                        f"{declared_value!r}",
                        "integral.value must be the trapezoid of the in-window "
                        "samples as written in the CSV (rule trapezoid-csv-v1), "
                        "the same integration that produced the headline"))

            # 4.7.7: each declared integral must agree with ITS OWN arm's
            # reported headline - for any stream. stream=measure_window is
            # the production shape, but stream=whole_run (or an absent
            # stream) is not an exemption: relabelling the file must not
            # switch the headline link off. A quantized default run measures
            # two arms in one session, so the FP16 integral links to the FP16
            # headline (fp16_energy_per_token_mj), never to the primary
            # total_energy_joules - issue #52, where the old primary-only
            # comparison flagged every valid two-arm report.
            if iv is not None:
                declared_value = iv.get("value")
                if isinstance(declared_value, (int, float)):
                    if fe.get("role") == "fp16_baseline":
                        fp16_mj = res.get("fp16_energy_per_token_mj")
                        n_tok = res.get("tokens_generated")
                        # JSON 2560.0 is an integer per JSON Schema; a
                        # type-strict isinstance(int) must not silently
                        # skip the link.
                        n_ok = isinstance(n_tok, (int, float)) \
                            and not isinstance(n_tok, bool) \
                            and float(n_tok).is_integer() and n_tok > 0
                        if not isinstance(fp16_mj, (int, float)) \
                                or isinstance(fp16_mj, bool) or not n_ok:
                            # Skipping an unverifiable claim would let a
                            # report drop tokens_generated and declare any
                            # FP16 integral: unverifiable is not valid.
                            v.append(Violation(
                                "7.7", f"{tag}: the FP16 headline link is "
                                "unverifiable - tokens_generated and "
                                "fp16_energy_per_token_mj must both be "
                                "present and positive",
                                "without a positive token count and the "
                                "per-token figure the FP16 integral cannot "
                                "be checked against its own arm's headline; "
                                "an unverifiable claim is not a passing one"))
                        else:
                            implied = fp16_mj * n_tok / 1000.0
                            # fp16_energy_per_token_mj is stored in mJ at
                            # %.3f, i.e. +/-5e-7 J per token over the run
                            # (issue #52: 8665.838637 J vs an implied
                            # 8665.838080 J is a 0.557 mJ gap that is
                            # inherent to the storage, not a drift); the
                            # integral itself is stored at %.6f J.
                            tol = 5e-7 * (n_tok + 1)
                            if abs(declared_value - implied) > tol:
                                v.append(Violation(
                                    "7.7", f"{tag}: integral.value "
                                    f"{declared_value!r} does not round to "
                                    f"the FP16 baseline headline "
                                    f"(fp16_energy_per_token_mj {fp16_mj!r} "
                                    f"x {n_tok} tokens = {implied:.6f} J)",
                                    "each measure-window integral must agree "
                                    "with its own arm's headline: the FP16 "
                                    "sidecar against fp16_energy_per_token_mj "
                                    "x tokens_generated (mJ quantization "
                                    "floor allowed), not the primary "
                                    "total_energy_joules"))
                    else:
                        total = res.get("total_energy_joules")
                        if isinstance(total, (int, float)) \
                                and abs(declared_value - total) > 5e-4:
                            v.append(Violation(
                                "7.7", f"{tag}: integral.value "
                                f"{declared_value!r} does not round to "
                                f"results.total_energy_joules {total!r}",
                                "the measure-window integral IS the reported "
                                "headline: round integral.value to 3 decimals "
                                "and compare - they must agree to the "
                                "millijoule"))

        fp16_windows = [
            i for i, fe in enumerate(pt.get("files") or [])
            if fe.get("role") == "fp16_baseline"
            and (fe.get("stream") == "measure_window"
                 or fe.get("integral") is not None)]
        if len(fp16_windows) > 1:
            v.append(Violation(
                "7.7", f"power_trace.files: {len(fp16_windows)} "
                "files claim role fp16_baseline with a measure-window / "
                f"integral headline (indices {', '.join(str(i) for i in fp16_windows)})",
                "a report carries exactly one FP16 baseline headline; two "
                "baseline windows cannot both link to the same "
                "fp16_energy_per_token_mj x tokens_generated figure, so "
                "more than one is an ambiguous pairing"))

    return v


def _parse_trace_rows(raw: bytes):
    """Parse a power-trace sidecar CSV into [(t_s, power_w), ...].

    CRLF-tolerant at the PARSING layer only - the digest (4.7.5) is always
    over raw bytes, so line-ending changes are caught as tampering; this
    tolerance only exists so a CRLF-written file whose digest covers those
    CRLF bytes still integrates. Returns None if the file is not a parseable
    t_s,power_w CSV (first non-empty line = header, then float pairs)."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    rows = []
    header_seen = False
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if not header_seen:
            cells = [c.strip() for c in line.split(",")]
            if cells != ["t_s", "power_w"]:
                return None
            header_seen = True
            continue
        cells = [c.strip() for c in line.split(",")]
        if len(cells) < 2:
            return None
        try:
            rows.append((float(cells[0]), float(cells[1])))
        except ValueError:
            return None
    return rows if header_seen else None


def check_dataset_eligible(r: dict, report_dir: Path | None = None) -> list[Violation]:
    """Extras beyond protocol conformance for a report to be poolable into a
    dataset release. Some level-C criteria (n >= 2 sessions, review, cross-card
    spread) are dataset-level and cannot be checked from one report; they are
    reported as NOTES, not violations.

    Presence is part of eligibility: a power_trace block naming sidecar files
    is a claim that those CSVs travel with the report, so the files must
    actually sit next to it (and stay inside its directory). report_dir=None
    (a dict-only caller) cannot verify presence and is graded as unverified,
    not as present."""
    v: list[Violation] = []
    res = r.get("results", {}) or {}
    pt = r.get("power_trace") or {}
    files = pt.get("files") or []
    if "power_trace" not in r or not files:
        v.append(Violation(
            "5/4.4.3", "no whole-run power-trace sidecar attached",
            "RECOMMENDED by the protocol and required for dataset eligibility: "
            "the trace lets the window be re-cut post hoc without re-running"))
    else:
        for i, fe in enumerate(files):
            fp = str(fe.get("file", ""))
            tag = f"power_trace.files[{i}] ({fp or '?'})"
            if _path_escapes_report_dir(fp):
                v.append(Violation(
                    "5/4.4.3", f"{tag}: the sidecar path escapes the report "
                    "directory (absolute path or '..' segment)",
                    "dataset eligibility certifies the evidence that travels "
                    "with the report: reference sidecars by bare relative name"))
            elif report_dir is None:
                v.append(Violation(
                    "5/4.4.3", f"{tag}: sidecar presence cannot be verified "
                    "without the report directory",
                    "validate the report in the directory that holds its "
                    "sidecars (the CLI resolves the report's own directory)"))
            elif not (report_dir / fp).is_file():
                v.append(Violation(
                    "5/4.4.3", f"{tag}: sidecar file {fp!r} is not present "
                    "next to the report",
                    "dataset eligibility requires the power-trace sidecar to "
                    "ship with the report: copy the CSV next to energy.json "
                    "or drop the power_trace block"))
    if r.get("measurement", {}).get("sample_rate_hz") is None:
        v.append(Violation("1.2", "achieved sample_rate_hz not recorded"))
    if res.get("basis") != "measured":
        v.append(Violation(
            "C", f"results.basis is {res.get('basis')!r}, dataset release "
            "requires measured"))
    # Engine-relative class (schema 1.3-r6, docs/backends.md): a cross-engine
    # run is a valid measurement but belongs to its own comparability class
    # with an engine-internal FP16 baseline — same standing as
    # context_length != 2048 (qualified vs exploratory).
    eng = r.get("engine") or {}
    eng_name = str(eng.get("name") or "").strip().lower()
    if eng_name and eng_name != "transformers":
        v.append(Violation(
            "C", f"engine.name is {eng.get('name')!r}: cross-engine runs are "
            "engine-relative (same standing as context_length != 2048)",
            "valid measurement, separate comparability class: pool it with "
            "its engine-internal FP16 baseline (A3), not with the v1.1.0 "
            "transformers reference curves"))
    return v


DATASET_NOTES = [
    "n >= 2 independent sessions per configuration (and n_card when > 1 card) "
    "is verified at the DATASET level (build CSV + review), not per report",
    "maintainer review happens before a report enters a release; this tool "
    "cannot check it",
]


def validate_report(report: dict, schema: dict, profile: str,
                    report_dir: Path | None = None) -> tuple[str, list[str], list[str]]:
    """Returns (verdict, violations, notes). verdict in
    {'schema-invalid', 'schema-valid', 'protocol-conformant', 'dataset-eligible'}"""
    notes: list[str] = []
    err = check_schema(report, schema)
    if err:
        return "schema-invalid", [err], notes
    viol = check_protocol_v11_core(report, report_dir)
    if viol:
        return "schema-valid", [_fmt(x) for x in viol], notes
    if profile == "v1.1-core":
        return "protocol-conformant", [], notes
    viol2 = check_dataset_eligible(report, report_dir)
    if viol2:
        return "protocol-conformant", [_fmt(x) for x in viol2], notes
    if profile == "dataset-eligible":
        notes.extend(DATASET_NOTES)
    return "dataset-eligible", [], notes


class _UsageParser(argparse.ArgumentParser):
    """Usage errors exit 64 (EX_USAGE), not argparse's default 2.

    Exit 2 is documented as schema-invalid; a wrapper consuming the exit
    code could not tell bad CLI usage from a schema-invalid report.
    """

    def error(self, message):  # pragma: no cover - exercised via subprocess
        self.print_usage(sys.stderr)
        print("error: %s" % message, file=sys.stderr)
        sys.exit(64)


def main(argv=None) -> int:
    ap = _UsageParser(
        prog="ecocompute validate",
        description="EcoCompute report validator: schema-valid is not protocol-conformant")
    ap.add_argument("report", help="path to an energy.json report")
    ap.add_argument("--profile", choices=PROFILES, default="v1.1-core",
                    help="v1.1-core: every Protocol v1.1 MUST; "
                         "dataset-eligible: core plus reportability extras")
    ap.add_argument("--schema", default=str(DEFAULT_SCHEMA),
                    help=f"path to the JSON schema (default: {DEFAULT_SCHEMA})")
    ap.add_argument("--json", action="store_true",
                    help="machine-readable output for CI")
    args = ap.parse_args(argv)

    try:
        report = json.loads(Path(args.report).read_text(encoding="utf-8"))
        schema = json.loads(Path(args.schema).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        print(f"error: cannot read input: {e}", file=sys.stderr)
        return 3

    verdict, viol, notes = validate_report(
        report, schema, args.profile, Path(args.report).resolve().parent)

    if args.json:
        print(json.dumps({
            "report": args.report, "profile": args.profile,
            "verdict": verdict, "violations": viol, "notes": notes}, indent=2))
    else:
        sv = report.get("schema_version", "?")
        print(f"== EcoCompute validation ({args.profile}) ==")
        print(f"schema-valid:        {'yes' if verdict != 'schema-invalid' else 'no'} ({sv})")
        if verdict == "schema-invalid":
            print(f"schema error:        {viol[0]}")
        elif viol:
            print(f"protocol violations: {len(viol)}")
            for t in viol:
                print(f"  - {t}")
        else:
            print("protocol violations: 0")
        print(f"verdict:             {verdict}")
        for n in notes:
            print(f"note:                {n}")
        if verdict == "schema-valid":
            print("hint: structure is fine but the report does not satisfy "
                  "Protocol v1.1 MUSTs - see the violations above")

    if verdict == "schema-invalid":
        return 2
    if verdict == "schema-valid" or (args.profile == "dataset-eligible" and viol):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
