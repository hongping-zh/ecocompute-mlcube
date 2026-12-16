# Technical Documentation

Deep dive into the EcoCompute energy methodology: JSON schema, validation, protocol conformance, reproducible builds, and backend extension (interface status in docs/backends.md).

---

## Table of Contents

- [Repository layout](#repository-layout)
- [JSON schema](#json-schema)
- [Inputs (energy_params.yaml)](#inputs-energy_paramsyaml)
- [Output (energy.json)](#output-energyjson)
- [Schema versions](#schema-versions)
- [Context length comparability](#context-length-comparability)
- [Validation](#validation)
- [Protocol conformance check](#protocol-conformance-check)
- [The quality probe (perplexity)](#the-quality-probe-perplexity)
- [The power-trace sidecar](#the-power-trace-sidecar)
- [No-GPU behaviour](#no-gpu-behaviour)
- [Scope and limitations](#scope-and-limitations)
- [Reproducible builds](#reproducible-builds)
- [Adding an inference backend](#adding-an-inference-backend)
- [Testing](#testing)
- [Verified with MLCube CLI](#verified-with-mlcube-cli)

---

## Repository layout

```
ecocompute-mlcube/
├── mlcube.yaml          # MLCube descriptor: energy_estimate task, inputs/outputs, GPU platform
├── mlcube.cpu.yaml      # CPU-only descriptor for GPU-less MLCube-contract verification / CI
├── Dockerfile           # production, multi-stage: cuda + torch + transformers + bitsandbytes + NVML
├── Dockerfile.cpu       # slim CPU image (verification/CI, no-GPU reference path only)
├── entrypoint.py        # energy_estimate task: load → (quantize) → warmup → NVML sampler (paced above the floor; achieved rate recorded) → infer → energy.json
├── requirements.txt     # top-level runtime deps, exact == pins
├── requirements.lock.txt# full transitive lock (pip freeze from the verified image)
├── requirements-dev.txt # pyyaml, jsonschema, pytest (tests only)
├── schema/energy.schema.json   # JSON Schema for the report (energy + optional quality fields)
├── quality/             # fixed public-domain text the perplexity probe scores, + its sha256
├── examples/            # sample energy.json outputs (no-GPU + measured), schema-valid
├── tests/               # pytest: schema validity, param passing, no-GPU honesty
├── tools/check_regression.py   # grade a measured report against the published curve (needs a GPU host)
├── tools/validate.py    # semantic validator: schema-valid ≠ protocol-conformant
├── quickstart.sh        # zero-config one-liner (docker or, without it, a venv install)
├── autodl/00_setup.sh   # AutoDL-specific setup (venv, torch, bitsandbytes preflight)
├── .github/workflows/ci.yml             # CI: pytest + shellcheck + CPU image + schema check
├── .github/workflows/publish-image.yml  # builds and pushes ghcr.io/hongping-zh/ecocompute-mlcube
├── LICENSE / NOTICE     # Apache-2.0
└── workspace/
    ├── parameters/energy_params.yaml   # run inputs (mirror of /v1/estimate)
    ├── parameters/bert_bs32.yaml       # example alternate params (model swap, batch_size=32)
    ├── models/          # HF cache / local weights
    └── outputs/energy.json             # result
```

---

## JSON schema

The report schema is defined in [`schema/energy.schema.json`](schema/energy.schema.json).

**Core fields (always present):**
- `total_energy_j` — joules for the measurement window
- `tokens` — total tokens generated
- `energy_per_token_mj` — millijoules per 1000 tokens
- `avg_power_watts` — average power during decode
- `throughput_tokens_per_s` — tokens per second
- `vs_fp16_energy_pct` — energy delta vs FP16 baseline (negative = savings)
- `basis` — `measured` / `interpolated` / `extrapolated`
- `measurement_source` — `direct-nvml` / `ecocompute-dataset`
- `software` — versions of python, torch, CUDA, driver, packages; `matches_reference_pins` boolean

**Optional blocks and fields (additive, schema 1.1+):**
- `quality` — perplexity probe results (schema 1.1)
- `power_trace` — sidecar file metadata (schema 1.3)
- `thermal` — GPU temperature at measurement start/end/peak (schema 1.3-r5)
- `engine` — inference engine identity (schema 1.3-r6; explicitly required with non-empty `name`/`version`/`model_format` on schema 1.5 measured reports)
- `measurement.integration` — optional schema 1.5 declaration of the integration rule (`method: "trapezoid"`, `clock: "monotonic"`, `edge_policy: "no-extrapolation"`); the container emits it on measured runs
- `results.dropped_samples` / `results.fp16_dropped_samples` — dropped-sample counts for the primary and FP16 baseline arms (schema 1.5 measured reports; integer ≥ 0, no maximum ratio; `fp16_dropped_samples` is required when an FP16 baseline is claimed)
- `results.n_sessions` / `results.n_cards` — optional schema 1.5 replication counts (positive integers; a single-run report is n = 1; dataset-level thresholds remain outside the report validator)
- `results.fp16_avg_power_watts` / `results.fp16_throughput_tokens_per_s` — the FP16 arm's own power and throughput, inside the `results` block next to the fields they check (schema 1.3, added 2026-12, optional). They make the headline checkable: `vs_fp16_energy_pct = (P_q / P_fp16) × (T_fp16 / T_q) − 1`. Reports written before the fields existed simply omit them.

---

## Inputs (energy_params.yaml)

| Field | Meaning |
|---|---|
| `model_name` | Hugging Face model id or local path |
| `params_b` | Billions of parameters (used by the no-GPU reference path) |
| `precision` | `FP16` \| `NF4` \| `INT8` (weight-only quantization) |
| `batch_size` | `1` → SingleStream scenario; `>1` → Offline |
| `gpu_arch` | `auto` (default — from the NVML device name) \| `turing` \| `ampere` \| `ada` \| `hopper` \| `blackwell` \| a GPU name |
| `tokens` | Tokens per decode iteration (default 256) |
| `iterations` | Number of decode iterations (default 10) |
| `warmup` | Number of warmup iterations before measurement (default 2) |
| `sample_rate_hz` | NVML sampling rate (default 10) |
| `quality_probe` | Enable perplexity probe (default true) |
| `quality_seq_len` | Sequence length for perplexity scoring (default 1024) |
| `power_trace` | Enable raw NVML sidecar (schema 1.3, default false) |

**Example:**
```yaml
model_name: TinyLlama/TinyLlama-1.1B-Chat-v1.0
params_b: 1.1
precision: NF4
batch_size: 1
gpu_arch: auto
tokens: 256
iterations: 10
warmup: 2
sample_rate_hz: 10
quality_probe: true
quality_seq_len: 1024
power_trace: false
arm_order: randomized     # protocol 4.6.2; "fixed" = disclosed deviation
cooldown_max_s: 240       # enforced cooldown to idle before every arm
```

---

## Output (energy.json)

See [examples/energy.measured.illustrative.json](examples/energy.measured.illustrative.json) for a complete example.

**Key sections:**

```json
{
  "total_energy_j": 12.34,
  "tokens": 2560,
  "energy_per_token_mj": 4.82,
  "avg_power_watts": 296,
  "throughput_tokens_per_s": 155.9,
  "vs_fp16_energy_pct": -61.9,
  "basis": "measured",
  "measurement_source": "direct-nvml",
  "scenario": "SingleStream",
  "scenario_note": "Not a certified benchmark; no LoadGen timing constraints",
  "follows_mlcommons_energy_reporting_conventions": true,
  "certified_benchmark_result": false,
  "software": {
    "python": "3.12.3",
    "torch": "2.13.0",
    "cuda": "13.0",
    "driver": "580.65.06",
    "bitsandbytes": "0.43.3",
    "matches_reference_pins": true,
    "differs_from_reference_pins": []
  },
  "quality": {
    "perplexity_fp16": 7.3260,
    "perplexity_quantized": 7.7364,
    "delta_vs_fp16_pct": 5.60,
    "tokens_scored": 10624,
    "corpus_sha256": "abc123..."
  },
  "power_trace": {
    "files": ["power_trace_fp16.csv", "power_trace_nf4.csv"],
    "samples": 1234,
    "phase_markers": {
      "load_start_s": 0.0,
      "model_ready_s": 45.2,
      "warmup_end_s": 48.1,
      "measure_start_s": 48.2,
      "measure_end_s": 64.5
    }
  },
  "thermal": {
    "mode": "cold",
    "basis": "measured",
    "warmup_runs": 2,
    "cooldown_s": 38.0,
    "cooldown_converged": true,
    "temperature_start_c": 27,
    "temperature_steady_c": null,
    "temperature_end_c": 31,
    "temperature_peak_c": 34,
    "steady_state_reached": false,
    "arm_order": "randomized",
    "note": "Arm order: randomized (seed 1234): FP16 baseline first, then NF4. ..."
  },
  "engine": {
    "name": "transformers",
    "version": "4.57.6",
    "backend": "bitsandbytes",
    "model_format": "safetensors",
    "artifact_hash": "sha256:...",
    "tokenizer_provenance": "huggingface-hub",
    "sync_point": "2026-09-20T12:00:00Z"
  }
}
```

---

## Schema versions

### Schema 1.0 (initial)
Core energy fields only.

### Schema 1.1 (2026-08)
Added optional `quality` object (perplexity probe). Additive — 1.0 reports remain valid.

### Schema 1.3 (2026-09)
Added optional `power_trace` object (raw NVML sidecar). Additive — older reports remain valid.

### Schema 1.3-r5 (2026-10-19)
Populated `thermal` block: GPU temperature at measurement start/end/peak via NVML (from r10 the peak is sampled across the window's readings, see below). `basis: "measured"` for on-device reads, `basis: "unavailable"` for AMD/dry-run/measurement-failure paths. Protocol 4.6.2 session facts ride along: the arm order (randomized from a recorded seed by default) and the enforced cooldown's actual wait (`cooldown_s`) and whether the card returned to idle (`cooldown_converged`) for the primary arm; from schema 1.3-r10 the FP16 baseline arm's cooldown is recorded in `results.fp16_cooldown_s` / `results.fp16_cooldown_converged`. `cooldown_converged` is `true` (reached idle, including 0 s when the card was already at its idle reference), `false` (the wait ran and timed out) or `null` with `cooldown_s: 0` (no enforced wait ran: the idle-reference probe read no power, or `--cooldown_max_s 0`; disclosed in the note).

### Schema 1.3-r6 (2026-10-21)
Added optional `engine` object: inference engine identity (name, version, backend, model_format, artifact hash, tokenizer provenance, sync point). Absent means the transformers reference stack. Cross-engine runs are valid measurements but engine-relative — a separate comparability class, never pooled with the v1.1.0 transformers reference curves.

### Schema 1.3-r7 (2026-11, L0 verifiability)
Every `power_trace` file entry may now carry `sha256` + `bytes` (sidecar digest and size, distinguishing a truncated download from a tampered file), `sample_window` (window indices: 0-based data rows, both ends inclusive) and `integral` (`rule: "trapezoid-csv-v1"`, `value` in joules). Two changes of substance: **(1)** the dedicated generation-window sampler dumps its *own* CSV (`power_trace_measure*.csv`, `stream: "measure_window"`) — timestamps are quantized to `%.3f` at capture, so `round(integral.value, 3) == results.total_energy_joules` **exactly**, re-derivable by any reader bit-for-bit; **(2)** the whole-run trace (`stream: "whole_run"`) keeps phase markers and a digest but makes **no** integral claim — it is a second, unsynchronized stream at the same nominal pacing rate, and integrating its window slice reproduces the headline only up to sampling-phase noise (~2%), not exactly. Reports carry `power_trace.l0_revision: "1.3-r7"` as the decidable production stamp; `files[].window` is renamed `sample_window` (three-way name collision with `power_trace.window` and `measurement.window`). Additive — older reports remain valid; the validator gained clause 4.7 (cross-field coherence of the L0 fields), and since the recompute extension also clauses 4.7.5–4.7.8: when `tools/validate.py` runs in the directory holding the sidecars it re-derives the sha256 over raw bytes (classifying truncated vs tampered from the declared `bytes`), re-integrates the in-window rows with the same expression order, and cross-checks each `integral.value` against its own arm's headline — `results.total_energy_joules` for the primary sidecar, `fp16_energy_per_token_mj x tokens_generated` (mJ-quantization floor included) for the FP16 baseline sidecar. An FP16 window whose `tokens_generated` or `fp16_energy_per_token_mj` is missing or non-positive is flagged unverifiable rather than skipped, and at most one `fp16_baseline` measure-window file is permitted per report; alongside, the stored arithmetics `tokens_generated == tokens_per_run x iterations` (4.3.2) and `vs_fp16_energy_pct == (energy_per_token_mj / fp16_energy_per_token_mj - 1) x 100` (4.2.1, within its one-decimal storage floor) must hold.

### Schema 1.4-r12 (2026-12-16)
`ecocompute-energy/1.4` adds the fractional `sample_rate_hz` relaxation as a released schema version and keeps 1.3 reports valid. The validator's r12 changes (two-way measured provenance, full-L0 measure-window targets, sidecar digest/byte verification at `dataset-eligible`, weak-check arithmetic) are detailed under "Schema 1.4-r12" in the Validation section below.

### Schema 1.5-r13 (2026-12-16)
`ecocompute-energy/1.5` makes the measured-report contract explicit: conditional schema rules require `software.matches_reference_pins`, an explicit `engine` with non-empty `name`/`version`/`model_format`, positive `workload.params_b`, non-empty `measurement.window_note`, `results.dropped_samples`, and `results.fp16_dropped_samples` when an FP16 baseline is claimed. Optional `measurement.integration` (`method: "trapezoid"`, `clock: "monotonic"`, `edge_policy: "no-extrapolation"`) and optional `results.n_sessions`/`results.n_cards` (positive integers) are additive. 1.2/1.3/1.4 reports remain valid and do not acquire missing-field violations; the version-gated validator behaviour and R0/R1/R2 contract are detailed under "Schema 1.5-r13" in the Validation section below.

---

## Context length comparability

**Qualified submission** (directly comparable to v1.1.0 baseline):
- `context_length = 2048`
- `engine` absent or `engine.name = transformers`
- Your ΔE% can be plotted against the published crossover curves and compared with the main dataset.

**Exploratory submission** (separate comparability class):
- `context_length ≠ 2048`, **or** `engine.name` other than `transformers` (schema 1.3-r6)
- Your run forms a separate comparability class and is **not directly comparable** with v1.1.0 anchors (whose context_length was nominal ~20 tokens regardless of the recorded value, prior to PR #22).
- Still valuable — fills the variable matrix — but plotted and analyzed separately. Cross-engine runs pair against their own engine-internal FP16 baseline (see [docs/backends.md](docs/backends.md), A3).

See [quantenergy.tech/contribute/](https://quantenergy.tech/contribute/#comparability) for details.

---

## Validation

### Schema validation

Check that a report is structurally valid:

```bash
python3 -c "
import json, jsonschema
report = json.load(open('ecocompute-out/energy.json'))
schema = json.load(open('schema/energy.schema.json'))
jsonschema.validate(report, schema)
print('schema-valid')
"
```

### Semantic validation

Schema validation checks **structure**. It cannot check cross-field semantics ("an NF4 report must carry a same-session FP16 baseline", "`basis: measured` requires `direct-nvml` and vice versa", "the thermal block must be present and honest").

Those are Protocol v1.1 MUSTs, checked by the semantic validator:

```bash
python3 tools/validate.py ecocompute-out/energy.json
# or via the entrypoint alias:
python3 entrypoint.py validate ecocompute-out/energy.json --profile v1.1-core
```

**Three verdicts, deliberately distinct:**

| Verdict | Meaning |
|---|---|
| `schema-valid` | Structure passes `energy.schema.json` — and nothing more |
| `protocol-conformant` | Schema-valid **plus** every Protocol v1.1 MUST (v1.1-core profile) |
| `dataset-eligible` | Protocol-conformant plus reportability extras (every declared power-trace sidecar present next to the report, its sha256 and declared byte count recomputed on disk, a complete full-L0 `measure_window` sidecar for each required arm, achieved sample rate, `basis: measured`, reference transformers engine); replication counts and review stay dataset-level. This is **not** a Level C certificate: Level C's `environment` block is a draft/future schema and n ≥ 3 sessions or ≥ 2 cards remain dataset-level criteria |

**The certificate boundary:** `protocol-conformant` is open only to a measured report. `results.basis: "measured"` and `measurement_source: "direct-nvml"` require each other (§4.1.4), and a dataset-derived fallback — honest and schema-valid as it is — is never protocol-conformant. The checks that protect field-level claims (the 4.2 same-session baseline and the 4.7.7 headline chain) key off a measured provenance claim or the fields the report actually carries, never the self-declared `basis` label alone, so relabelling `basis` to `interpolated` cannot switch arithmetic off.

### Schema 1.3-r9 / r10 / r11 (2026-12)
r9 (2026-12-14) added `thermal.cooldown_converged`, the optional provenance DOIs (`dataset_doi`, `reference_values_doi`), and the 4.7.7 headline-chain / 4.1.2 achieved-rate validator checks; the container's sampler now paces to a deadline and declares the ACHIEVED rate. r10 (2026-12-14) makes that declaration fractional (no integer rounding into or below the 10 Hz floor), samples the thermal peak during the window instead of taking max(first, last), records the FP16 baseline arm's cooldown in `results`, and makes `quickstart.sh` propagate the container's exit code (3 is a valid report with a failed arm, not a retry). r11 (2026-12-15) is a patch release with no schema change: a randomized measured arm whose enforced cooldown could not run (`cooldown_converged: null`, `cooldown_s: 0`, disclosed in `thermal.note`) is accepted by the validator as the honest "no wait ran" state (an absent key, or `false` — a wait that ran and timed out — still violates 4.6.2), the container records that state as `null` instead of `false` when the idle-reference probe reads no power or `--cooldown_max_s 0`, reports an already-idle card as converged instead of as a no-cooldown deviation, and `tools/check_regression.py` returns the constant `A` for a null `Nstar` (degenerate ampere/NF4 fit). Additive: `schema_version` stays `ecocompute-energy/1.3`; pre-r11 reports remain valid.

### Schema 1.4-r12 (2026-12-16)
The first release after r11 (tag `schema-1.4-r12`) collects the post-r11 `main` work and the r12 tightening. **Schema:** `schema_version` enum gains `ecocompute-energy/1.4` and the conditional rules accept 1.3 and 1.4 (1.3 reports remain valid); `sample_rate_hz` (measurement and power_trace) is formally a fractional number — the type relaxation was on `main` after r11 without a version bump, and 1.4 makes it a released change; the validator, not the schema, enforces the 10 Hz floor. **Post-r11 container/CI fixes:** the image ships `tools/validate.py` so `entrypoint.py validate` works inside the image without `ModuleNotFoundError`; the built-in schema checker (used when `jsonschema` is absent, as in the production image) covers `pattern`, `minLength`, `allOf` and `if`/`then`/`else` and refuses unknown assertion keywords instead of passing them; the Docker base image is CUDA 13.0.3 on Ubuntu 24.04, matching the cu13 lock; `doctor.py` reports an empty NVML device list as a message instead of crashing; `quickstart.sh` takes `ECOCOMPUTE_BATCH_SIZE`, defaults to the digest-pinned image, and the one-liner wrapper pins that digest; the validator grades the timestamps and any declared integral of every readable sidecar regardless of `stream`, reads digest-less sidecars that sit next to the report, and `dataset-eligible` requires each listed sidecar to exist. **Validator r12:** the basis-relabel bypass is closed — measured provenance is two-way (`results.basis: measured` ⇔ `measurement_source: direct-nvml`), protocol conformance is restricted to measured reports, and the 4.2 baseline / 4.7.7 headline-chain checks stay active when their fields are present whatever the basis label says; a measured report with a `power_trace` block must name a full-L0 `stream: "measure_window"` sidecar per required arm (primary, plus the FP16 baseline when its comparison is claimed) — relabelling the stream to `whole_run` or deleting `stream`/an L0 field is schema-valid at best (§4.7.2); `dataset-eligible` recomputes each sidecar's sha256 and declared byte count on disk and requires the same full-L0 targets; the weak checks are graded without regard to the basis label — §4.7.9 power/throughput consistency, §4.6.5 thermal-peak sanity, §4.3.2 `engine.model_format` against `workload.precision`, and §4.5.5 quality-block arithmetic/provenance. **No-GPU reference:** `REFERENCE` gains per-card delta fits for Ada RTX 4090 (NF4, INT8) and RTX 4090D (NF4), matched against the NVML product name and used ahead of the pooled class curve (FP16 absolute energy stays class-level). **Docs:** repeat-run copy is corrected — each arm may wait up to 240 s of enforced cooldown, so a warm run takes several minutes, not "~2 minutes".

### Schema 1.5-r13 (2026-12-16)
**Schema 1.5 (D4):** `schema_version` enum gains `ecocompute-energy/1.5`. On a 1.5 measured report the conditional rules require `software.matches_reference_pins` (boolean), an explicit `engine` with non-empty `name`/`version`/`model_format`, positive `workload.params_b`, non-empty `measurement.window_note`, and `results.dropped_samples` (integer ≥ 0); an NF4/INT8/Q4_0 measured report that claims an FP16 baseline via numeric `fp16_energy_per_token_mj` or `vs_fp16_energy_pct` also requires `results.fp16_dropped_samples`. Optional `measurement.integration` accepts only `method: "trapezoid"`, `clock: "monotonic"`, `edge_policy: "no-extrapolation"`; optional `results.n_sessions`/`n_cards` must be positive integers. The `exclusiveMinimum` keyword is implemented in both built-in schema checkers (validator and entrypoint). 1.2/1.3/1.4 reports keep their old expectations. **D1 / R0-R1-R2:** a report is measured only when `results.basis == "measured"` AND `measurement_source == "direct-nvml"`. Any other report is R0 schema-valid at best: `v1.1-core` emits only the §4.1.4 provenance root cause (plus §5.2's 1.0 version floor when applicable) and does not cascade measured-only checks (NVML method, achieved rate, baseline, workload core, window/window_note, software contents, thermal, arm order, `params_b`, dropped samples) onto it. R1 (`v1.1-core`) is reserved for measured reports; R2 (`dataset-eligible`) is R1 plus the reference engine and verifiable L0 sidecars. **D2 dropped samples:** the container writes `measured["dropped_samples"]` and the FP16 arm's count into `results`; the validator versions the requirement to 1.5, requires integers ≥ 0, imposes no maximum ratio, and when a `power_trace` block is present compares each count with the same-role `stream: "measure_window"` sidecar descriptor — never with the separate `whole_run` tracer's count. **D3 engine:** the container emits the reference `engine` block on measured runs (`transformers`, package version with lock/`"unavailable"` fallback, `backend: "cuda"`, `model_format: "hf-safetensors"`, tokenizer `hf`/verified, `sync: "torch.cuda.synchronize"`). On legacy 1.4-and-earlier reports an absent engine still means transformers; a non-transformers engine must record its own non-empty identity and `software.packages` (the validator does not demand `torch`/`transformers`/`bitsandbytes` for it), and remains engine-relative — `dataset-eligible` rejects it. **D11 gating:** the new measured MUSTs (params_b, window_note, matches_reference_pins, dropped samples, explicit engine) are gated to schema 1.5 so older reports do not acquire retroactive violations; contradictions in fields they do carry are still graded, and `thermal.mode: "steady"` with `steady_state_reached: false` stays a warning rather than a violation. **D5 Level C:** `dataset-eligible` is not a Level C certificate. Level C's `environment` block is a draft/future schema and is not implemented; n ≥ 3 sessions or ≥ 2 cards and cross-card spread are dataset-level criteria, stated in the validator docstring and `DATASET_NOTES`, not enforced from one report. **Fixtures, examples and tests:** the conformance fixture and illustrative measured example are schema 1.5 with explicit engine, integration and dropped-sample counts; the no-GPU example is regenerated at 1.5; tests cover the version-gated schema/validator rules, the D1 early return, engine-relative software checks, same-role dropped-sample parity, the achieved `dataset-eligible` rung and `exclusiveMinimum`.

**Exit codes** (CI-friendly):
- `0` — conformant/eligible
- `1` — schema-valid but violating (violations listed with the protocol clause number)
- `2` — schema-invalid
- `3` — cannot read the report
- `5` — (entrypoint `energy_estimate`/`run` only) the written report failed schema validation
- `64` — usage error

**Honest failure states pass:** `steady_state_reached: false` and `thermal.basis: "unavailable"` are valid reports of reality, not violations — only fabrication that breaks arithmetic self-consistency fails. A fallback report (`results.basis` other than `measured`) is schema-valid at best, never protocol-conformant. A self-consistent fabrication (a moved window, a zero-or-negative headline on a whole-run record, a declared-but-not-achieved rate) is out of this checker's reach; see the threat model below.

**Protocol v1.1 MUSTs checked:**
- Measured provenance for conformance: `results.basis: measured` and `measurement_source: direct-nvml` are mutually required; a non-measured report is schema-valid at best (§4.1.4). On a non-measured report `v1.1-core` reports only this root cause — measured-only requirements (NVML method, achieved rate, workload core, window/window_note, software contents, thermal records, pin comparison) are not cascaded onto it, while arithmetic over fields the report actually carries is still graded
- NVML method for measured reports (§4.1.1)
- Achieved rate ≥ 10 Hz (§4.1.2)
- 256 tokens / 10 iterations / greedy decoding on measured reports (§4.3.2)
- Generation window stated and a non-empty `measurement.window_note` recorded on measured reports (§4.4.1/4.4.2)
- FP16-baseline rule covers every non-FP16 precision, keyed off a measured provenance claim or direct-nvml source so relabelling `basis` cannot switch it off (§4.2.1)
- Measured reports must carry a positive `workload.params_b`; a non-measured report that records one must still keep it positive (§4.5.1)
- Schema 1.5 measured reports must carry an explicit `engine` with non-empty `name`/`version`/`model_format` and `results.dropped_samples`; an FP16 baseline claim also requires `results.fp16_dropped_samples`, matched against the same-role `measure_window` sidecar when one is present (never the `whole_run` tracer) (§4.1.7/§4.5.1)
- Optional `measurement.integration`, when present, must be `method: "trapezoid"`, `clock: "monotonic"`, `edge_policy: "no-extrapolation"`; optional `results.n_sessions`/`n_cards` must be positive integers (§4.1.5/§4.7.3)
- Measured reports must record `software.matches_reference_pins` as a boolean; `false` requires a non-empty `differs_from_reference_pins` and `comparability_note`, and unreadable reference pins are recorded as `false`, never silence (§4.5.3)
- Headline chain `total_energy_joules = energy_per_token_mj × tokens_generated / 1000` whenever those fields are present, whatever the basis label; a measured report must carry all three (§4.7.7)
- Measured thermal blocks need warm-up + cooldown + start/end/peak temperatures with the steady temperature excused only by the honest `steady_state_reached: false` (§4.6.1/4.6.4)
- Arm order recorded as randomized/counterbalanced or a disclosed deviation (§4.6.2)
- Cooldown records on a randomized measured arm: `cooldown_s` and `cooldown_converged` present; `false` is a timed-out wait, `null` with `cooldown_s: 0` is a disclosed "no wait ran" (§4.6.2)
- Full-L0 evidence target when a `power_trace` block is present: a measured report must carry a complete `stream: "measure_window"` sidecar (`sha256`, `bytes`, `sample_window`, `integral`) for every required arm — `primary`, plus `fp16_baseline` when an FP16 comparison is claimed; relabelling `stream` to `whole_run` or dropping an L0 field is schema-valid at best, and any partial L0 claim must carry all four fields (§4.7.2)
- Power/throughput consistency: when `avg_power_watts`, `throughput_tokens_per_s` and `energy_per_token_mj` are present (or the `fp16_*` baseline triple), `avg_power_watts / throughput_tokens_per_s × 1000` must reproduce the stored per-token energy within stored rounding, whatever the basis label (§4.7.9)
- Thermal peak sanity: `thermal.temperature_peak_c` cannot be below any recorded start, steady or end reading, whatever `thermal.basis` says (§4.6.5)
- No format relabelling: an `engine.model_format` naming a foreign quantized family (GGUF/GGML/GPTQ/AWQ/FP8/int4/int8/…) or the other bitsandbytes width while `workload.precision` is NF4/INT8 is a violation; `Q4_0` requires an artifact naming `q4_0` (§4.3.2)
- Quality-block arithmetic: a measured `quality.value` must equal `exp(mean_nll)` within rounding, `delta_vs_fp16_pct` must follow from `value` and `fp16_value` (recorded together), counts and corpus identity (`name`/`bytes`/`sha256`) must be present; an `unavailable` block must record `error` and carry no measured numbers (§4.5.5)
- A `thermal.mode: steady` report with `steady_state_reached: false` is honest and remains conformant, but adds a warning note (§4.6.4)
- Conformance is defined against schema 1.2+ (§4.5.2)

**Provenance container identity (optional).** `provenance.code_commit` and `provenance.image` record the commit and image reference the producing container was built from, injected as Docker build args (`ECOMPUTE_CODE_COMMIT` / `ECOMPUTE_IMAGE_REF` → ENV, read by the entrypoint). A bare local run records `"unavailable"` honestly. These fields are **traceability, not endorsement**: whoever runs the build stamps the values, anyone can rebuild an image with arbitrary strings, and the validator (clause 5.4) checks only their shape — a non-empty string, never the truth. Schema-wise they are optional typed properties of the provenance object.

**Pinned artifacts** (sha256 over the LF-normalized committed repository bytes, not a CRLF working-tree checkout; the schema and validator values are the schema-1.5-r13 files):
- Report schema SHA-256: `08b46e5549bde33cf23feaca05638d52f0053c255d91dc91ebe9a8ec0ac1c94e`
- `tools/validate.py` SHA-256: `d7c186228271a4df84cad92585440c19f3d1ebbc38e54e5ef5a208248bdb9bb9`
- Container image: `ghcr.io/hongping-zh/ecocompute-mlcube@sha256:b8b1e8571e59343a9b503fa26ccc1bdd58c4c8d0e19210b6cb0e35724de91f3e` (currently the r12 image built from `b47a367`; the schema-1.5-r13 image is to be built from the tagged commit and its digest pinned in a follow-up commit — do not treat this r12 digest as the r13 image)

The schema hash changed additively since r7: the two optional #55 `results` fields, then the r9 additions — `thermal.cooldown_converged` (the 4.6.2 honest timeout record) and the optional `provenance.dataset_doi` / `provenance.reference_values_doi` DOIs. The schema-1.4-r12 schema moved the hash to `094bec15…`: `schema_version` gains `ecocompute-energy/1.4` (the conditional rules accept 1.3 and 1.4), and the `sample_rate_hz` widening from integer to fractional number — present on `main` after r11 without a version bump — became a released 1.4 change; the validator, not the schema, enforces the 10 Hz floor, so a slow host yields an honest, schema-valid, protocol-nonconformant report rather than a mislabelled schema failure. 1.3 reports remain valid. The schema-1.5-r13 schema moves the hash to `08b46e55…`: `schema_version` gains `ecocompute-energy/1.5`, 1.5 measured reports conditionally require explicit `engine` identity, positive `params_b`, non-empty `window_note`, `matches_reference_pins` and dropped-sample counts, and the schema adds optional `measurement.integration`, `results.n_sessions`/`n_cards` and the `exclusiveMinimum` assertion; 1.2–1.4 reports remain valid. The validator hash history: r8 shipped the two-arm 4.7.7 fix; r9 adds the 4.7.7 headline-chain and 4.1.2 achieved-sample-rate checks (issue #52, see CHANGELOG); r10 adds the 4.6.2 cooldown-record checks (primary and baseline arm), the positive-headline requirement on measured reports, and the seed-note requirement for randomized arms; r11 accepts an explicit `cooldown_converged: null` with `cooldown_s: 0` and a note that discloses the missing cooldown, and flags a null with a positive wait; r12 adds the built-in stdlib schema checker (so the validator runs without `jsonschema`, as in the production image), closes the basis-relabel bypass (measured provenance is two-way, conformance requires a measured report, and the 4.2/4.7.7 checks key off a measured claim or the fields present), requires full-L0 measure-window sidecar targets per required arm when a `power_trace` block is present (§4.7.2), recomputes sidecar sha256 and declared byte count on disk and requires the same L0 targets at `dataset-eligible`, and grades §4.7.9 power/throughput consistency, §4.6.5 thermal-peak sanity, §4.3.2 `engine.model_format` against `workload.precision`, and §4.5.5 quality-block arithmetic. r13 moves the validator hash to `d7c18622…`: schema-1.5 measured checks (explicit engine, `params_b`, `window_note`, `matches_reference_pins`, dropped samples), the D1 early return for non-measured reports (only the 4.1.4 root cause, plus the 5.2 1.0 floor), same-role `measure_window` dropped-sample parity (never `whole_run`), engine-conditioned software-package checks, optional `integration`/`n_sessions`/`n_cards` validation, and `exclusiveMinimum` in the built-in checker. The `schema-1.3-r11` release's `SHA256SUMS` / `SHA256SUMS.all` pin the r11 release schema (`8546a969…`, unchanged from r10) and the r11 release validator (`cf4110ae…`), alongside that release's `quickstart.sh`; those r11 assets predate the post-r11 fixes above. The `schema-1.4-r12` release's `SHA256SUMS.all` pins the r12 schema hash (`094bec15…`) and the r12 release validator (`df5b2d55…`) alongside that release's `quickstart.sh`; those r12 assets predate the schema 1.5 / batch-0 changes. The `schema-1.5-r13` release preparation pins the schema and validator hashes above; its image digest will be added after the r13 image is built (the image line above deliberately stays the r12 digest until then).

---

## The quality probe (perplexity)

Energy on its own cannot say whether a quantization was worth taking: a format that halves the joules and wrecks the model is not a win. So each measured run also scores the perplexity of the model it just measured, and reports `quality.delta_vs_fp16_pct` against the FP16 baseline **from the same run**.

**How it stays out of the energy figure:**
- It is a separate teacher-forcing forward pass, not the decode loop — you cannot get a perplexity out of free generation
- It runs **after `sampler.stop()`**, with the model already loaded, so not one joule of it is charged to `energy_per_token_mj`, and it adds seconds, not minutes
- If it fails (OOM, an unusual head), the report says `quality.basis: "unavailable"` with the error and the energy measurement stands unchanged

**Corpus:** The text is vendored in [`quality/`](quality/) — two public-domain excerpts, ~10.6k words — so a run needs no network and no `datasets` dependency, and every contributor scores the same bytes. Its sha256 is recorded in the report.

**Read the delta, not the absolute number.** Perplexity depends on the text and the tokenizer, so the absolute value is not comparable with published WikiText figures or across models; only FP16-vs-quantized on identical bytes is. And perplexity is a proxy for language-model damage, not a downstream-task quality guarantee. `quality/README.md` says this in more detail.

**Validator (schema 1.4-r12, carried into 1.5-r13, §4.5.5).** A measured `quality` block is graded as arithmetic, not a label: `value` must equal `exp(mean_nll)` within rounding, `delta_vs_fp16_pct` must follow from `value` and `fp16_value` (the pair is recorded together; a non-FP16 run without the pair needs a `delta_note`), `tokens_evaluated`/`windows`/`seq_len` must be positive integers, and `corpus` must carry `name`, positive integer `bytes` and a 64-char lowercase hex `sha256`. An `unavailable` block must record a non-empty `error` and carry none of the measured numeric fields.

**Overrides:**
- `--quality_text /path/to/your.txt` — use custom text (its sha256 goes into the report, so a run on other bytes can never be silently compared with one on these)
- `--quality_seq_len 2048` — change sequence length
- `--no_quality_probe` or `ECOCOMPUTE_QUALITY=0` — disable the probe entirely

---

## The power-trace sidecar

`energy.json` normally keeps only aggregates (`total_energy_j`, `avg_power_w`) — once a report is written, its measurement window can never be re-examined. That cost us a whole re-analysis once: the published bitsandbytes sessions could not be re-windowed (generation-only vs whole-process) without re-running, because the raw samples were thrown away.

`--power_trace` institutionalises the lesson:

- A second NVML sampler records the **whole run from before the model is loaded** — load, quantization, warm-up, generation, quality probe — and is dumped to `power_trace.csv` (`power_trace_fp16.csv` for the baseline run)
- The report gains a `power_trace` block listing the files, sample counts and **phase markers** (`load_start_s`, `model_ready_s`, `warmup_end_s`, `measure_start_s`, `measure_end_s`, …) on each file's trace clock
- The reported `total_energy_joules` is computed by the *same dedicated generation-window sampler as before* — enabling the sidecar changes no reported number, it only adds what you can check later

**L0 verifiability fields (schema 1.3-r7)**: the dedicated sampler's own samples are dumped to a second sidecar (`power_trace_measure.csv`, `power_trace_measure_fp16.csv`; `stream: "measure_window"`). Each file entry records `sha256` + `bytes` (integrity: same size + different digest = tampered; different size = truncated download), `sample_window` (inclusive 0-based data-row indices of the measurement window) and `integral` (`rule: "trapezoid-csv-v1"`, the exact trapezoid that produced the headline, recomputed from the CSV bytes as written on disk). Because timestamps are quantized to `%.3f` at capture, **any reader holding the ~KB CSV re-derives the reported headline bit-for-bit**: the primary sidecar rounds to `results.total_energy_joules`; the FP16 sidecar reproduces `fp16_energy_per_token_mj x tokens_generated` within the mJ-per-token storage floor (±tokens × 0.5 µJ) — try it, no GPU needed:

```bash
python3 -c "import hashlib,json; r=json.load(open('examples/accepted-trace/energy.json')); d=hashlib.sha256(open('examples/accepted-trace/power_trace_measure.csv','rb').read()).hexdigest(); print('YES' if d==r['power_trace']['files'][0]['sha256'] else 'TAMPERED')"
```

A runnable accepted/rejected pair ships in [`examples/accepted-trace/`](examples/accepted-trace/) and [`examples/rejected-tampered-trace/`](examples/rejected-tampered-trace/) (one watt digit changed → digest mismatch). The whole-run trace (`stream: "whole_run"`) keeps the phase markers but deliberately carries no integral claim: it is a second, unsynchronized stream at the same nominal pacing rate, so its window integral approximates the headline only up to sampling-phase noise (~2%).

**Threat model, stated honestly.** These fields guard against accidental corruption and arithmetic inconsistency — a truncated download, a tampered sidecar, a headline that drifted from the trace. They do not guard against a malicious author, who can re-sign any digest after editing the CSV: a self-signed hash carries no authority. Re-signing is not even necessary: the window itself is a declaration (a byte-identical CSV with a moved `sample_window` and a consistently restated headline passes both profiles). A sidecar that is absent from the report directory cannot be read, so a report-only check cannot recompute its bytes (the `dataset-eligible` profile closes that gap by requiring every listed sidecar to be present; `protocol-conformant` still grades the report on its own). What a sidecar *does* say is now graded on every stream: a sidecar without a declared digest is still parsed from disk, its sample count and achieved rate checked (§4.1.2, §7.8), and any declared `integral` is re-integrated and linked to the headline (§4.7.6/§4.7.7) whatever its `stream` label — `stream: "whole_run"` is a provenance label, not an exemption. (One bypass of this paragraph's kind is closed: until 2026-11-25, a `files[].file` path that escaped the report directory — absolute, drive-anchored, or a `..` segment — had the recompute read, and certify, a file outside the directory being validated; §4.7.5 now rejects any escaping reference before the first byte is read. The same pattern closes the provenance-relabel bypass: until 2026-12-16, a report could shrink `energy_per_token_mj` and flip `results.basis` to a non-measured label — or relabel both provenance fields — to switch off 4.2 and 4.7.7 and still read `protocol-conformant`; provenance is now two-way (§4.1.4), conformance is restricted to measured reports, and arithmetic checks on fields present are ungated. r12 closes the stream-relabel variant: a measured report with a `power_trace` block must name a full-L0 `measure_window` sidecar for every required arm (primary, plus the FP16 baseline when its comparison is claimed), so relabelling the primary sidecar as `whole_run` — or deleting `stream` or an L0 field — leaves a headline with no file that produced it and is a §4.7.2 violation (schema-valid at best); `dataset-eligible` recomputes each sidecar's sha256 and declared byte count on disk and requires the same full-L0 targets, so a missing CSV or a digest-less entry is no longer eligible. The arithmetic checks added in r12 are ungated by the declared basis label too: `avg_power_watts / throughput_tokens_per_s` must reproduce the per-token headline (§4.7.9), the thermal peak cannot sit below its start/steady/end readings (§4.6.5), `engine.model_format` cannot contradict `workload.precision` (§4.3.2), and a `quality` block must close its own arithmetic (§4.5.5). r13 adds schema-1.5 same-role dropped-sample parity against the `measure_window` sidecar (never the `whole_run` tracer), and the D1 early return keeps dry-run / no-GPU reports at their single provenance root cause without weakening measured-only checks.) External anchoring (release artifacts → archival version DOIs → signatures) is planned as a follow-up RFC. The container identity fields below are traceability, not anchoring: they say which commit produced a report, not that anyone trustworthy vouches for it. This framing is learned from [FlashProve](https://github.com/anthropics/FlashProve), whose commit / prove / verify separation shows what a trust chain needs that self-declared fields cannot supply.

**Certificates, not proofs.** The useful reading of the sidecar is *proof-carrying data*: `energy.json` plus its trace is a certificate produced by an untrusted party, and `tools/validate.py` is a small checker that re-does the producer's arithmetic inside the window the producer declares: digests, sample counts and the window integral are re-derived from bytes on disk. What stays a declaration is listed in the threat model above — the window itself, the token count, the declared sample rate, the container identity, and the measured/fallback provenance label itself (which is why conformance is reserved for measured reports and the arithmetic checks never trust that label to switch them off). That is the same shape as a proof-assistant kernel — don't trust the producer, check the artifact — and it is where formal-methods thinking earns its keep in this project. Three honest consequences:

1. **The verifier/producer split is structural, not institutional.** `validate.py` shares no code path with the measurement entry point (its only third-party dependency is `jsonschema` for the structural schema pass, and it falls back to a built-in stdlib checker — covering every assertion keyword the schema uses, refusing unknown ones — when `jsonschema` is absent; the recompute core — digests, integrals — is standard-library only), but it is still one implementation by one author. Author self-test and contributor reports pass through the *same* checker under the same assumptions — an extended self-test, not an independent verification.
2. **The logical closure is an independent re-implementation.** Extracting the validator's rule set into a language-agnostic executable specification, so a third party can recompute `integral` in any language without reading our Python, is the follow-up that would close that gap. That is worth more than importing a proof assistant, and it is future work (2.1-RFC territory), not a present claim. A second-language implementation does exist on the protocol side (`ecocompute-lite`, Go, by the same author), but it does not recompute the L0 integral — the honest state of the project is one author, two languages, one shared spec, not an independent verification.
3. **What we will not do.** No measured energy figure will be stated as a theorem or described as "formally verified": a checker proves the arithmetic self-consistency of data a tool produced, and says nothing about the physics. The existing disclaimers (`certified_benchmark_result: false`, "This is not a certified benchmark") are deliberate and stay.

With the sidecar, any reader can re-integrate the trace over a different window (e.g. whole-process including load, or decode-only) without re-running the GPU: the phase markers are the cut points. Files are plain two-column CSVs (`t_s,power_w`), one per measured run.

---

## No-GPU behaviour

If no NVIDIA GPU / NVML is present (or `--dry_run` is set), the container does **not** fabricate a measurement. It emits values derived from the **published EcoCompute dataset** (main dataset v1.2.0, Zenodo DOI `10.5281/zenodo.24709376`; the reference-curve seed rows behind the values are archived as v1.1.0, `10.5281/zenodo.19647290`), flagged `measurement_source: "ecocompute-dataset (no local GPU)"` and with an explicit note.

The same honesty guarantee holds if a GPU **is** present but NVML power telemetry is unavailable (some Turing / consumer / vGPU cards, or a driver that returns `NVML_ERROR_NOT_SUPPORTED`): the on-device path is probed first, and on failure the container falls back to the dataset path with `measurement_source: "ecocompute-dataset (on-device measurement failed)"` and `basis != "measured"` — it never labels a fallback as a real measurement, and it does not crash. A single dropped power read never aborts a run (see `results.dropped_samples`).

**Per-card reference fits.** `REFERENCE` carries per-card delta fits alongside the pooled class curves (Ada RTX 4090 for NF4/INT8, RTX 4090D for NF4; trimmed from the published `curves.json` `per_card` block). The detected NVML product name selects the card fit (longest canonical key first, so "RTX 4090 D" is not swallowed by "RTX 4090"), and the RTX 4090D is evaluated against its own measured range (0.5–3 B) rather than the pooled Ada fit; an unknown card or a precision without a per-card fit falls back to the pooled class curve, and FP16 absolute energy stays class-level. The chosen fit's measured range grades the result as `interpolated` or `extrapolated`.

---

## Scope and limitations

**Not a certified benchmark:**
- **No LoadGen.** The `scenario` field (`SingleStream` / `Offline`) is a *nominal* label derived from `batch_size`; it is **not** enforced by MLPerf LoadGen. The container runs its own warmup/iterations loop and applies **no** LoadGen timing constraints. This is a supplemental **energy methodology** container, not a certified benchmark (`certified_benchmark_result: false`). Every report carries this in `scenario_note`.
- **No accuracy target.** Only energy/throughput are reported.
- Report fields follow MLCommons-style energy-reporting conventions (`follows_mlcommons_energy_reporting_conventions: true`) but are not certified results.

**Single-report limitations:**
- A single report is n=1, no matter how high `measurement.iterations` is
- Version mismatches with the published pins (printed as a caveat) account for part of any residual
- A pass on the regression check means "this build still measures what it used to", not "this confirms the curve"

---

## Reproducible builds

`requirements.txt` pins the top-level runtime deps to exact `==` versions, and `requirements.lock.txt` pins **all** transitive dependencies (a `pip freeze` captured from the verified CUDA image). The `Dockerfile` installs from the lock so builds are deterministic — important because `bitsandbytes` NF4/INT8 kernels (and `torch`) change their numeric behaviour between releases.

**Regenerate the lock:**
```bash
docker run --rm --entrypoint pip <built-image> freeze > requirements.lock.txt
```

**Pin the image by digest** (rather than the mutable `:latest`):
```bash
ECOCOMPUTE_IMAGE=ghcr.io/hongping-zh/ecocompute-mlcube@sha256:<digest from the release page>
```

---

## Adding an inference backend

The runtime currently uses Hugging Face Transformers with bitsandbytes for quantisation. See the [backend contribution guide](docs/backends.md) for:

- The current inference path
- A proposed adapter boundary
- Validation requirements for adding engines such as llama.cpp, vLLM or TensorRT-LLM

**Backend acceptance checklist (A1–A5):**
1. Real token counts are an acceptance condition, enforced by a runner-authoritative re-tokenization cross-check (implemented in `adapters/verify.py`; today only the CI fake engine is wired through it), not a promise
2. Cross-engine runs are engine-relative (never pooled with the v1.1.0 transformers curves, same standing as `context_length != 2048`)
3. Relabelling a foreign format (e.g. GGUF Q4_K_M) as `precision: NF4/INT8` is a violation — the validator flags both a foreign `engine.name` with NF4/INT8 and any `engine.model_format` that contradicts `workload.precision` (GGUF/GGML/GPTQ/AWQ/FP8/int4/int8…, or a swapped NF4/INT8 width; `Q4_0` requires a `q4_0` artifact) under §4.3.2
4. The `engine` block (schema 1.3-r6) records what generated the tokens — required explicitly with non-empty name/version/model_format on schema 1.5 measured reports; on legacy 1.4-and-earlier reports absent means the transformers reference stack, so existing reports stay valid unchanged
5. A CPU reference fake adapter (`adapters/fake/`) plus contract tests — including a deliberately cheating adapter that must be caught — ship in CI with no GPU and no downloads; nothing in the production path loads `adapters/` yet

---

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -q
```

The suite runs the `energy_estimate` task through its real CLI and asserts that:
- Every report validates against the schema
- Parameters flow into the output
- `batch_size` selects the scenario
- The no-GPU path never labels a result as `measured`

CI (`.github/workflows/ci.yml`) runs these tests plus a full `Dockerfile.cpu` build + container run + schema check on every push/PR.

---

## Verified with MLCube CLI

The container was exercised with the official MLCommons `mlcube` CLI (v0.0.9, docker platform):

- `mlcube describe --mlcube=mlcube.yaml` — descriptor accepted; task `energy_estimate` with `inputs=[parameters_file]`, `outputs=[output_dir]`
- `mlcube run --mlcube=mlcube.cpu.yaml --task=energy_estimate` — image built from `Dockerfile.cpu`, workspace mounted, `workspace/outputs/energy.json` produced
- Parameter swap (`parameters_file=parameters/bert_bs32.yaml`) produced a distinct report (`bert-base-uncased`, `batch_size=32` → Offline scenario)
- Both reports validate against `schema/energy.schema.json`

---

## Regression check against the published curve

After a measured run, grade it against the published fit:

```bash
python3 tools/check_regression.py ecocompute-out/energy.json
# Exit codes: 0 = within the band, 1 = outside it, 2 = not gradeable
```

The band is `k * resid_std` (default `k=2`), i.e. the fit's own residual dispersion; it is **not** a confidence interval.

**Deliberate limits:**
- Refuses to grade a report whose `basis` is not `measured`: an interpolated report is derived *from* the curve, so checking it against the curve is circular
- Cannot run in CI — GitHub-hosted runners have no NVIDIA GPU. Run it on the GPU host after `quickstart.sh`

A pass means "this build still measures what it used to", not "this confirms the curve": a single report is n=1, and a version mismatch with the published pins (printed as a caveat) accounts for part of any residual.

---

## Next steps

- **[README.md](README.md)** — Overview and quick start
- **[QUICKSTART.md](QUICKSTART.md)** — Complete setup guide
- **[docs/backends.md](docs/backends.md)** — Backend contribution guide
- **[quantenergy.tech](https://quantenergy.tech)** — Interactive crossover curves and estimator API
