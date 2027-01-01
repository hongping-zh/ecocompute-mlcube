"""Differential & code-disjoint cross-check tests for tools/independent_verify.py.

Verifies two properties:
1. Code-disjoint isolation: ``tools/independent_verify.py`` uses strictly the
   Python standard library (runs under ``python -S``) and shares zero imports
   with ``tools/validate.py``, ``entrypoint.py``, or ``jsonschema``.
2. Differential agreement: across every shipped example, every test fixture,
   and an adversarial mutation suite spanning Protocol v1.1/v1.2 and L0
   power-trace cross-checking, ``independent_verify`` and ``validate`` reach
   identical verdicts and flag the exact same protocol clause sets (with known
   non-finite CSV divergence explicitly covered).
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
TOOLS = REPO / "tools"
EXAMPLES = REPO / "examples"
FIXTURES = REPO / "tests" / "fixtures"
SCHEMA_PATH = REPO / "schema" / "energy.schema.json"
SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

sys.path.insert(0, str(TOOLS))
import independent_verify as iv  # noqa: E402
import validate as ref_val  # noqa: E402

CLAUSE_RE = re.compile(r"^\[§4\.([^\]]+)\]")


def _clauses(violations: list[str]) -> set[str]:
    found = set()
    for line in violations:
        m = CLAUSE_RE.match(line.strip())
        if m:
            found.add(m.group(1))
    return found


def _assert_differential_match(report: dict, profile: str = "v1.1-core",
                               report_dir: Path | None = None,
                               expected_verdict: str | None = None,
                               expected_clauses: set[str] | None = None):
    ref_v, ref_viol, _ = ref_val.validate_report(report, SCHEMA, profile, report_dir)
    ind_v, ind_viol, _ = iv.verify_report(report, SCHEMA, profile, report_dir)
    assert ind_v == ref_v, (
        f"verdict mismatch for profile={profile}: "
        f"independent={ind_v!r} ({ind_viol}) vs reference={ref_v!r} ({ref_viol})"
    )
    if expected_verdict is not None:
        assert ind_v == expected_verdict, (ind_v, ind_viol)
    if ref_v != "schema-invalid":
        assert _clauses(ind_viol) == _clauses(ref_viol), (
            f"clause mismatch for profile={profile}: "
            f"independent={sorted(_clauses(ind_viol))} vs "
            f"reference={sorted(_clauses(ref_viol))}\n"
            f"ind_viol={ind_viol}\nref_viol={ref_viol}"
        )
        if expected_clauses is not None:
            assert expected_clauses.issubset(_clauses(ind_viol)), (
                expected_clauses, _clauses(ind_viol), ind_viol
            )
    return ind_v, ind_viol


def _base_conformant() -> dict:
    return json.loads((FIXTURES / "conformant-v1.1.json").read_text(encoding="utf-8"))


def _write_csv_and_bind(directory: Path, filename: str,
                        rows: list[tuple[float, float]],
                        *, crlf: bool = False) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    nl = "\r\n" if crlf else "\n"
    lines = ["t_s,power_w"] + [f"{t:.3f},{w:.3f}" for t, w in rows]
    raw = (nl.join(lines) + nl).encode("utf-8")
    (directory / filename).write_bytes(raw)
    energy_j = 0.0
    for (t0, w0), (t1, w1) in zip(rows, rows[1:]):
        energy_j += 0.5 * (w0 + w1) * (t1 - t0)
    return {
        "file": filename,
        "samples": len(rows),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "sample_window": {"first_sample": 0, "last_sample": len(rows) - 1},
        "integral": {
            "rule": "trapezoid-csv-v1",
            "value": round(energy_j, 6),
            "unit": "joules",
        },
    }


def _make_full_l0_report(tmp_path: Path, *, crlf: bool = False,
                         rate_hz: float = 15.0) -> tuple[dict, Path]:
    """Build a two-arm (NF4 + FP16) report with authentic L0 CSV sidecars."""
    r = _base_conformant()
    dt = 1.0 / rate_hz
    # 10 s windows so integrals are exact clean numbers:
    # primary: 100 W * 10 s = 1000 J over 2560 tokens -> 390.625 mJ/tok
    # fp16:    125 W * 10 s = 1250 J over 2560 tokens -> 488.281 mJ/tok
    n_steps = int(round(10.0 * rate_hz))
    primary_rows = [(round(i * dt, 3), 100.0) for i in range(n_steps + 1)]
    fp16_rows = [(round(i * dt, 3), 125.0) for i in range(n_steps + 1)]

    p_meta = _write_csv_and_bind(tmp_path, "power_trace_measure.csv",
                                 primary_rows, crlf=crlf)
    f_meta = _write_csv_and_bind(tmp_path, "power_trace_fp16_measure.csv",
                                 fp16_rows, crlf=crlf)

    p_j = p_meta["integral"]["value"]
    f_j = f_meta["integral"]["value"]
    e_mj = round(p_j / 2560.0 * 1000.0, 3)
    f_mj = round(f_j / 2560.0 * 1000.0, 3)
    vs_pct = round((e_mj - f_mj) / f_mj * 100.0, 1)
    span_p = primary_rows[-1][0] - primary_rows[0][0]
    span_f = fp16_rows[-1][0] - fp16_rows[0][0]
    achieved = round(min((len(primary_rows) - 1) / span_p,
                         (len(fp16_rows) - 1) / span_f), 3)

    r["schema_version"] = "ecocompute-energy/1.4"
    r["protocol_version"] = "ecocompute-protocol/1.2"
    r["measurement"]["window_class"] = "decode-only"
    r["measurement"]["sample_rate_hz"] = achieved
    r["results"]["total_energy_joules"] = round(p_j, 3)
    r["results"]["tokens_generated"] = 2560
    r["results"]["energy_per_token_mj"] = e_mj
    r["results"]["fp16_energy_per_token_mj"] = f_mj
    r["results"]["vs_fp16_energy_pct"] = vs_pct
    r["results"]["avg_power_watts"] = 100.0
    r["results"]["throughput_tokens_per_s"] = round(2560.0 / span_p, 1)
    r["results"]["fp16_avg_power_watts"] = 125.0
    r["results"]["fp16_throughput_tokens_per_s"] = round(2560.0 / span_f, 1)

    r["power_trace"] = {
        "format": "csv",
        "columns": ["t_s", "power_w"],
        "sample_rate_hz": achieved,
        "window": "generation",
        "l0_revision": "1.3-r7",
        "files": [
            {"role": "primary", "precision": "NF4", "stream": "measure_window", **p_meta},
            {"role": "fp16_baseline", "precision": "FP16", "stream": "measure_window", **f_meta},
        ],
    }
    return r, tmp_path


# --- 1. Code-disjoint isolation & zero third-party dependencies -------------

def test_code_disjoint_imports_stdlib_only_and_no_validate_import():
    """AST check: independent_verify.py must NEVER import validate, entrypoint,
    or any non-stdlib module."""
    source = (TOOLS / "independent_verify.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative imports forbidden in standalone verifier"
            if node.module:
                imported.add(node.module.split(".")[0])
    forbidden = {"validate", "tools", "entrypoint", "jsonschema", "yaml", "adapters"}
    assert imported.isdisjoint(forbidden), imported & forbidden
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    non_stdlib = imported - stdlib
    assert not non_stdlib, f"unexpected non-stdlib imports: {non_stdlib}"


def test_runs_under_python_dash_s_without_site_packages():
    """Zero-dependency proof: works under `python -S` with no site-packages."""
    # Conformant + dataset-eligible fixture exits 0 under python -S
    proc = subprocess.run(
        [
            sys.executable, "-S",
            str(TOOLS / "independent_verify.py"),
            str(FIXTURES / "conformant-v1.1.json"),
            "--profile", "dataset-eligible",
            "--json",
        ],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["verifier"] == "code-disjoint-stdlib-crosscheck"
    assert payload["verdict"] == "dataset-eligible"
    assert payload["violations"] == []
    assert len(payload["l0_audit"]) == 2
    assert all(a["rows_parsed"] > 0 and a["rederived_joules"] is not None
               for a in payload["l0_audit"])

    # Accepted-trace L0 example passes every §4.7.* L0 recompute check under python -S
    proc_acc = subprocess.run(
        [
            sys.executable, "-S",
            str(TOOLS / "independent_verify.py"),
            str(EXAMPLES / "accepted-trace" / "energy.json"),
            "--json",
        ],
        capture_output=True, text=True,
    )
    assert proc_acc.returncode == 1, proc_acc.stdout + proc_acc.stderr
    acc_payload = json.loads(proc_acc.stdout)
    assert acc_payload["verdict"] == "schema-valid"
    assert not any(c.startswith("7.") for c in _clauses(acc_payload["violations"]))
    assert acc_payload["l0_audit"][0]["rows_parsed"] == 61
    assert acc_payload["l0_audit"][0]["rederived_joules"] == 1724.855


# --- 2. Differential parity across ALL shipped examples & fixtures ----------

SHIPPED_REPORTS = [
    EXAMPLES / "accepted-trace" / "energy.json",
    EXAMPLES / "rejected-tampered-trace" / "energy.json",
    EXAMPLES / "energy.no-gpu.json",
    EXAMPLES / "energy.measured.illustrative.json",
    FIXTURES / "conformant-v1.1.json",
    FIXTURES / "re-measured-4090-nf4.json",
]


@pytest.mark.parametrize("report_path", SHIPPED_REPORTS,
                         ids=lambda p: str(p.relative_to(REPO)))
@pytest.mark.parametrize("profile", ["v1.1-core", "dataset-eligible"])
def test_differential_agreement_on_all_shipped_reports(report_path, profile):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    _assert_differential_match(report, profile=profile, report_dir=report_path.parent)

    # Also verify CLI exit codes agree identically
    p_ref = subprocess.run(
        [sys.executable, str(TOOLS / "validate.py"), str(report_path),
         "--profile", profile, "--json"],
        capture_output=True, text=True,
    )
    p_ind = subprocess.run(
        [sys.executable, str(TOOLS / "independent_verify.py"), str(report_path),
         "--profile", profile, "--json"],
        capture_output=True, text=True,
    )
    assert p_ind.returncode == p_ref.returncode, (
        report_path, profile, p_ind.returncode, p_ref.returncode,
        p_ind.stdout, p_ref.stdout,
    )
    d_ref = json.loads(p_ref.stdout)
    d_ind = json.loads(p_ind.stdout)
    assert d_ind["verdict"] == d_ref["verdict"]
    assert _clauses(d_ind["violations"]) == _clauses(d_ref["violations"])


# --- 3. Adversarial L0 sidecar & quadrature mutation suite ------------------

def test_valid_two_arm_l0_and_crlf_sidecars_agree(tmp_path):
    r_lf, d_lf = _make_full_l0_report(tmp_path / "lf", crlf=False)
    _assert_differential_match(r_lf, "v1.1-core", d_lf,
                               expected_verdict="protocol-conformant")
    _assert_differential_match(r_lf, "dataset-eligible", d_lf,
                               expected_verdict="dataset-eligible")

    d_crlf_dir = tmp_path / "crlf"
    d_crlf_dir.mkdir()
    r_crlf, d_crlf = _make_full_l0_report(d_crlf_dir, crlf=True)
    _assert_differential_match(r_crlf, "dataset-eligible", d_crlf,
                               expected_verdict="dataset-eligible")


def test_tampered_byte_equal_size_caught_identically(tmp_path):
    r, d = _make_full_l0_report(tmp_path)
    csv_path = d / "power_trace_measure.csv"
    raw = csv_path.read_bytes()
    # Replace one digit while preserving exact byte length
    tampered = raw.replace(b"100.000", b"101.000", 1)
    assert len(tampered) == len(raw) and tampered != raw
    csv_path.write_bytes(tampered)

    _, viol = _assert_differential_match(
        r, "v1.1-core", d, expected_verdict="schema-valid",
        expected_clauses={"7.5", "7.6"},
    )
    assert any("tampered" in line for line in viol)


def test_truncated_and_extended_csv_caught_identically(tmp_path):
    # Truncated CSV
    d_trunc = tmp_path / "trunc"
    d_trunc.mkdir()
    r, _ = _make_full_l0_report(d_trunc)
    csv_p = d_trunc / "power_trace_measure.csv"
    lines = csv_p.read_text(encoding="utf-8").splitlines(keepends=True)
    csv_p.write_text("".join(lines[:-3]), encoding="utf-8")
    _, viol = _assert_differential_match(
        r, "v1.1-core", d_trunc, expected_verdict="schema-valid",
        expected_clauses={"7.5", "7.8"},
    )
    assert any("truncated" in line for line in viol)

    # Extended CSV
    d_ext = tmp_path / "ext"
    d_ext.mkdir()
    r2, _ = _make_full_l0_report(d_ext)
    csv_p2 = d_ext / "power_trace_measure.csv"
    csv_p2.write_bytes(csv_p2.read_bytes() + b"10.067,100.000\n")
    _, viol2 = _assert_differential_match(
        r2, "v1.1-core", d_ext, expected_verdict="schema-valid",
        expected_clauses={"7.5", "7.8"},
    )
    assert any("extended" in line for line in viol2)


def test_missing_sidecar_and_path_escapes_caught_identically(tmp_path):
    r, d = _make_full_l0_report(tmp_path)
    (d / "power_trace_measure.csv").unlink()
    _assert_differential_match(r, "v1.1-core", d,
                               expected_verdict="schema-valid",
                               expected_clauses={"7.5"})

    for bad_path in ("../escape.csv", "/etc/passwd", "C:\\escape.csv"):
        r_esc = copy.deepcopy(r)
        r_esc["power_trace"]["files"][0]["file"] = bad_path
        _assert_differential_match(r_esc, "v1.1-core", d,
                                   expected_verdict="schema-valid",
                                   expected_clauses={"7.5"})


def test_swapped_integral_and_drifted_arm_headlines_caught_identically(tmp_path):
    r, d = _make_full_l0_report(tmp_path)

    # Swap primary and FP16 declared integrals
    r_swap = copy.deepcopy(r)
    p_iv = r_swap["power_trace"]["files"][0]["integral"]["value"]
    f_iv = r_swap["power_trace"]["files"][1]["integral"]["value"]
    r_swap["power_trace"]["files"][0]["integral"]["value"] = f_iv
    r_swap["power_trace"]["files"][1]["integral"]["value"] = p_iv
    _assert_differential_match(r_swap, "v1.1-core", d,
                               expected_verdict="schema-valid",
                               expected_clauses={"7.6", "7.7"})

    # Duplicate fp16_baseline measure_window entry
    r_dup = copy.deepcopy(r)
    r_dup["power_trace"]["files"].append(copy.deepcopy(r["power_trace"]["files"][1]))
    _assert_differential_match(r_dup, "v1.1-core", d,
                               expected_verdict="schema-valid",
                               expected_clauses={"7.7"})

    # Primary headline shrinkage with basis flipped to interpolated
    r_shrink = copy.deepcopy(r)
    r_shrink["results"]["energy_per_token_mj"] = 200.0
    r_shrink["results"]["basis"] = "interpolated"
    r_shrink["measurement_source"] = "ecocompute-dataset (no local GPU)"
    _assert_differential_match(r_shrink, "v1.1-core", d,
                               expected_verdict="schema-valid",
                               expected_clauses={"1.4", "2.1", "7.7", "7.9"})


def test_corrupt_csv_even_with_matching_digest_caught_identically(tmp_path):
    r, d = _make_full_l0_report(tmp_path)
    bad_raw = b"wrong_header,other\n0.0,100.0\n"
    (d / "power_trace_measure.csv").write_bytes(bad_raw)
    r["power_trace"]["files"][0]["sha256"] = hashlib.sha256(bad_raw).hexdigest()
    r["power_trace"]["files"][0]["bytes"] = len(bad_raw)
    _assert_differential_match(r, "v1.1-core", d,
                               expected_verdict="schema-valid",
                               expected_clauses={"7.6"})


@pytest.mark.parametrize("case,csv_body", [
    ("quoted_header", '"t_s","power_w"\n0.000,100.000\n0.100,100.000\n'),
    ("quoted_values", 't_s,power_w\n"0.000","100.000"\n"0.100","100.000"\n'),
    ("quoted_single_cell", 't_s,power_w\n0.000,"100.000"\n0.100,100.000\n'),
])
def test_quoted_csv_sidecar_rejected_identically(tmp_path, case, csv_body):
    """Both validators reject quoted fields in plain numeric sidecar CSVs."""
    d = tmp_path / case
    r, _ = _make_full_l0_report(d)
    raw = csv_body.encode("utf-8")
    assert iv.read_power_csv(raw) is None
    assert ref_val._parse_trace_rows(raw) is None
    (d / "power_trace_measure.csv").write_bytes(raw)
    r["power_trace"]["files"][0]["sha256"] = hashlib.sha256(raw).hexdigest()
    r["power_trace"]["files"][0]["bytes"] = len(raw)
    _assert_differential_match(r, "v1.1-core", d,
                               expected_verdict="schema-valid",
                               expected_clauses={"7.6"})


@pytest.mark.parametrize("bad_token", ["nan", "NaN", "inf", "-inf"])
def test_non_finite_csv_sidecar_fails_closed(tmp_path, bad_token):
    """Non-finite sidecar values (NaN/Inf) with consistent sha256/bytes fail closed
    in independent_verify (§4.7.6).

    Note: tools/validate.py's _parse_trace_rows() currently parses float('nan')
    without a math.isfinite() guard, causing abs(nan - declared) > 1e-6 to
    evaluate False and silently lose the §4.7.6 violation on NaN. We keep
    validate.py untouched here (hardened separately) while verifying both the
    fail-closed rejection in independent_verify and the differential inf/nan
    behavior.
    """
    d = tmp_path / bad_token.replace("-", "neg_")
    r, _ = _make_full_l0_report(d)
    csv_path = d / "power_trace_measure.csv"
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    # Replace one interior power sample with a non-finite literal while keeping
    # sha256, bytes, and row count completely consistent.
    mid = len(lines) // 2
    t_str, _ = lines[mid].split(",")
    lines[mid] = f"{t_str},{bad_token}"
    raw = ("\n".join(lines) + "\n").encode("utf-8")
    csv_path.write_bytes(raw)
    r["power_trace"]["files"][0]["sha256"] = hashlib.sha256(raw).hexdigest()
    r["power_trace"]["files"][0]["bytes"] = len(raw)

    assert iv.read_power_csv(raw) is None
    ind_v, ind_viol, _ = iv.verify_report(r, SCHEMA, "v1.1-core", d)
    assert ind_v == "schema-valid", (bad_token, ind_v, ind_viol)
    assert "7.6" in _clauses(ind_viol), (bad_token, ind_viol)

    ref_v, ref_viol, _ = ref_val.validate_report(r, SCHEMA, "v1.1-core", d)
    if bad_token.lower() != "nan":
        # +/-inf produces abs(inf - declared) > 1e-6 == True in validate.py too
        assert ref_v == "schema-valid", (bad_token, ref_v, ref_viol)
        assert "7.6" in _clauses(ref_viol), (bad_token, ref_viol)
    else:
        # Either unpatched validate.py misses NaN (protocol-conformant) or a
        # future fail-closed validate.py catches it (schema-valid + §4.7.6).
        assert ref_v in ("protocol-conformant", "schema-valid"), (ref_v, ref_viol)
        if ref_v == "schema-valid":
            assert "7.6" in _clauses(ref_viol), ref_viol


def test_sidecar_achieved_rate_violations_agree(tmp_path):
    # 9.8 Hz sidecar (just below 10 Hz floor)
    d_slow = tmp_path / "slow"
    d_slow.mkdir()
    r_slow, _ = _make_full_l0_report(d_slow, rate_hz=9.8)
    r_slow["measurement"]["sample_rate_hz"] = 10.0
    r_slow["power_trace"]["sample_rate_hz"] = 10.0
    _assert_differential_match(r_slow, "v1.1-core", d_slow,
                               expected_verdict="schema-valid",
                               expected_clauses={"1.2"})

    # 12 Hz sidecar vs 20 Hz declared (< 80% of declared)
    d_over = tmp_path / "over"
    d_over.mkdir()
    r_over, _ = _make_full_l0_report(d_over, rate_hz=12.0)
    r_over["measurement"]["sample_rate_hz"] = 20.0
    r_over["power_trace"]["sample_rate_hz"] = 20.0
    _assert_differential_match(r_over, "v1.1-core", d_over,
                               expected_verdict="schema-valid",
                               expected_clauses={"1.2"})

    # Constant timestamps (span == 0)
    d_zero = tmp_path / "zero"
    d_zero.mkdir()
    r_zero, _ = _make_full_l0_report(d_zero, rate_hz=15.0)
    flat_rows = [(1.0, 100.0), (1.0, 100.0), (1.0, 100.0)]
    meta = _write_csv_and_bind(d_zero, "power_trace_measure.csv", flat_rows)
    r_zero["power_trace"]["files"][0].update(meta)
    _assert_differential_match(r_zero, "v1.1-core", d_zero,
                               expected_verdict="schema-valid",
                               expected_clauses={"1.2"})


def test_partial_l0_and_missing_l0_revision_digest_agree(tmp_path):
    r, d = _make_full_l0_report(tmp_path)

    # Relabelling primary stream to whole_run removes verifiable L0 target
    r_relabel = copy.deepcopy(r)
    r_relabel["power_trace"]["files"][0]["stream"] = "whole_run"
    _assert_differential_match(r_relabel, "v1.1-core", d,
                               expected_verdict="schema-valid",
                               expected_clauses={"7.2"})

    # Dropping sha256 under l0_revision 1.3-r7
    r_nosha = copy.deepcopy(r)
    del r_nosha["power_trace"]["files"][0]["sha256"]
    _assert_differential_match(r_nosha, "v1.1-core", d,
                               expected_verdict="schema-valid",
                               expected_clauses={"7.1", "7.2"})


# --- 4. Adversarial Protocol v1.1/v1.2 semantic mutations -------------------

@pytest.mark.parametrize("name,mutate,profile,expected_verdict,expected_clauses", [
    (
        "relabel_gguf_as_nf4_foreign_engine",
        lambda r: r.__setitem__("engine", {
            "name": "llama.cpp", "version": "b4325", "model_format": "gguf-q4_k_m"}),
        "v1.1-core", "schema-valid", {"3.2"},
    ),
    (
        "relabel_gguf_under_transformers_name",
        lambda r: r.__setitem__("engine", {
            "name": "transformers", "version": "4.46.3", "model_format": "gguf-q4_k_m"}),
        "v1.1-core", "schema-valid", {"3.2"},
    ),
    (
        "swap_int8_format_on_nf4_workload",
        lambda r: r.__setitem__("engine", {
            "name": "transformers", "version": "4.46.3", "model_format": "bnb-int8"}),
        "v1.1-core", "schema-valid", {"3.2"},
    ),
    (
        "q4_0_with_mismatched_model_format",
        lambda r: (
            r["workload"].__setitem__("precision", "Q4_0"),
            r.__setitem__("engine", {
                "name": "llama.cpp", "version": "b4325", "model_format": "bnb-nf4"}),
        ),
        "v1.1-core", "schema-valid", {"3.2"},
    ),
    (
        "cross_engine_fp16_rejected_for_dataset_eligible",
        lambda r: (
            r["workload"].__setitem__("precision", "FP16"),
            r.__setitem__("engine", {
                "name": "llama.cpp", "version": "b4325", "model_format": "gguf-f16"}),
        ),
        "dataset-eligible", "protocol-conformant", {"C"},
    ),
    (
        "missing_window_class_on_measured",
        lambda r: r["measurement"].pop("window_class", None),
        "v1.1-core", "schema-valid", {"4.4"},
    ),
    (
        "decode_only_missing_protocol_version",
        lambda r: (
            r["measurement"].__setitem__("window_class", "decode-only"),
            r.pop("protocol_version", None),
        ),
        "v1.1-core", "schema-valid", {"4.4"},
    ),
    (
        "decode_only_with_protocol_1_1",
        lambda r: (
            r["measurement"].__setitem__("window_class", "decode-only"),
            r.__setitem__("protocol_version", "ecocompute-protocol/1.1"),
        ),
        "v1.1-core", "schema-valid", {"4.4"},
    ),
    (
        "decode_only_with_protocol_1_2_passes",
        lambda r: (
            r["measurement"].__setitem__("window_class", "decode-only"),
            r.__setitem__("protocol_version", "ecocompute-protocol/1.2"),
        ),
        "v1.1-core", "protocol-conformant", set(),
    ),
    (
        "batch_size_gt_1_off_core",
        lambda r: r["workload"].__setitem__("batch_size", 4),
        "v1.1-core", "schema-valid", {"3.1"},
    ),
    (
        "tokens_per_run_non_core",
        lambda r: r["measurement"].__setitem__("tokens_per_run", 128),
        "v1.1-core", "schema-valid", {"3.2"},
    ),
    (
        "iterations_non_core",
        lambda r: r["measurement"].__setitem__("iterations", 5),
        "v1.1-core", "schema-valid", {"3.2"},
    ),
    (
        "sampling_decoding_non_core",
        lambda r: r["workload"].__setitem__("decoding", "sampling"),
        "v1.1-core", "schema-valid", {"3.2"},
    ),
    (
        "warmup_zero",
        lambda r: r["measurement"].__setitem__("warmup", 0),
        "v1.1-core", "schema-valid", {"3.4"},
    ),
    (
        "schema_1_0_below_protocol_floor",
        lambda r: r.__setitem__("schema_version", "ecocompute-energy/1.0"),
        "v1.1-core", "schema-valid", {"5.2"},
    ),
    (
        "basis_measured_wrong_source",
        lambda r: r.__setitem__("measurement_source", "tdp-estimate"),
        "v1.1-core", "schema-valid", {"1.4"},
    ),
    (
        "direct_nvml_wrong_basis",
        lambda r: r["results"].__setitem__("basis", "interpolated"),
        "v1.1-core", "schema-valid", {"1.4"},
    ),
    (
        "thermal_peak_below_end_temp",
        lambda r: r["thermal"].__setitem__("temperature_peak_c", 40.0),
        "v1.1-core", "schema-valid", {"6.5"},
    ),
    (
        "randomized_cooldown_timed_out",
        lambda r: (
            r["thermal"].__setitem__("arm_order", "randomized"),
            r["thermal"].__setitem__("cooldown_converged", False),
        ),
        "v1.1-core", "schema-valid", {"6.2"},
    ),
    (
        "baseline_cooldown_timed_out",
        lambda r: r["results"].__setitem__("fp16_cooldown_converged", False),
        "v1.1-core", "schema-valid", {"6.2"},
    ),
    (
        "power_throughput_mismatch",
        lambda r: r["results"].__setitem__("avg_power_watts", 999.0),
        "v1.1-core", "schema-valid", {"7.9"},
    ),
    (
        "quality_exp_nll_mismatch",
        lambda r: r.__setitem__("quality", {
            "metric": "perplexity", "basis": "measured",
            "value": 25.0, "mean_nll": math.log(10.0),
            "tokens_evaluated": 1024, "windows": 2, "seq_len": 512,
            "corpus": {"name": "eval.txt", "bytes": 4096, "sha256": "a" * 64},
            "delta_note": "no FP16 quality baseline in this session",
        }),
        "v1.1-core", "schema-valid", {"5.5"},
    ),
    (
        "quality_unavailable_leaking_value",
        lambda r: r.__setitem__("quality", {
            "metric": "perplexity", "basis": "unavailable",
            "error": "OOM during perplexity", "value": 9.5,
        }),
        "v1.1-core", "schema-valid", {"5.5"},
    ),
    (
        "pin_mismatch_without_false_flag",
        lambda r: (
            r["software"].__setitem__("differs_from_reference_pins", ["torch"]),
            r["software"].__setitem__("matches_reference_pins", True),
        ),
        "v1.1-core", "schema-valid", {"5.3"},
    ),
])
def test_adversarial_semantic_mutations_agree(
    name, mutate, profile, expected_verdict, expected_clauses
):
    r = _base_conformant()
    mutate(r)
    _assert_differential_match(
        r, profile=profile, report_dir=FIXTURES,
        expected_verdict=expected_verdict,
        expected_clauses=expected_clauses,
    )


# --- 5. Schema-invalid & fail-closed schema checks --------------------------

@pytest.mark.parametrize("bad_mut", [
    lambda r: r.__setitem__("certified_benchmark_result", True),
    lambda r: r.__setitem__("benchmark", "something-else"),
    lambda r: r.pop("results"),
    lambda r: r["workload"].__setitem__("batch_size", 0),
    lambda r: r["workload"].__setitem__("batch_size", True),
    lambda r: r["workload"].__setitem__("precision", "GGUF"),
])
def test_schema_invalid_mutations_agree(bad_mut):
    r = _base_conformant()
    bad_mut(r)
    _assert_differential_match(r, "v1.1-core", FIXTURES,
                               expected_verdict="schema-invalid")


def test_draft07_integer_accepts_whole_number_floats_and_rejects_fractions():
    """Draft-07 JSON Schema `integer` accepts zero-fractional floats like 2560.0
    and rejects fractional floats (2560.5) and booleans identically to jsonschema."""
    r_whole = _base_conformant()
    r_whole["results"]["tokens_generated"] = 2560.0
    _assert_differential_match(r_whole, "v1.1-core", FIXTURES,
                               expected_verdict="protocol-conformant")
    _assert_differential_match(r_whole, "dataset-eligible", FIXTURES,
                               expected_verdict="dataset-eligible")

    r_frac = _base_conformant()
    r_frac["results"]["tokens_generated"] = 2560.5
    _assert_differential_match(r_frac, "v1.1-core", FIXTURES,
                               expected_verdict="schema-invalid")

    r_bool = _base_conformant()
    r_bool["results"]["tokens_generated"] = True
    _assert_differential_match(r_bool, "v1.1-core", FIXTURES,
                               expected_verdict="schema-invalid")


def test_code_disjoint_schema_checker_fails_closed_on_unknown_keyword():
    errs = iv.check_schema_structure({"x": 1}, {"type": "object", "maxProperties": 1})
    assert errs and "unsupported schema keyword" in errs[0]


# --- 6. CLI exit codes (0, 1, 2, 3, 64) -------------------------------------

def test_cli_exit_codes_match_protocol_contract(tmp_path):
    # 0: conformant & dataset-eligible
    rc0_core = iv.main([str(FIXTURES / "conformant-v1.1.json")])
    assert rc0_core == 0
    rc0_ds = iv.main([str(FIXTURES / "conformant-v1.1.json"),
                      "--profile", "dataset-eligible"])
    assert rc0_ds == 0

    # 1: schema-valid but protocol violations
    rc1 = iv.main([str(EXAMPLES / "rejected-tampered-trace" / "energy.json")])
    assert rc1 == 1

    # 2: schema-invalid
    bad_schema = tmp_path / "invalid.json"
    bad_schema.write_text(json.dumps({"not": "a report"}), encoding="utf-8")
    rc2 = iv.main([str(bad_schema)])
    assert rc2 == 2

    # 3: missing or malformed JSON file
    rc3_missing = iv.main([str(tmp_path / "does-not-exist.json")])
    assert rc3_missing == 3
    bad_json = tmp_path / "corrupt.json"
    bad_json.write_text("{not json", encoding="utf-8")
    rc3_json = iv.main([str(bad_json)])
    assert rc3_json == 3

    # 64: CLI usage error (never collides with 2)
    proc = subprocess.run(
        [sys.executable, str(TOOLS / "independent_verify.py"), "--unknown-flag"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 64
