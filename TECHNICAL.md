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
├── paper.md / paper.bib # JOSS software paper and bibliography (archival release v1.0.0)
├── REVIEWING.md         # no-GPU review path: tests, reference validator outputs, CPU image + MLCube contract
├── requirements.txt     # top-level runtime deps, exact == pins (reference image tier)
├── requirements.lock.txt# full transitive lock (pip freeze from the verified image)
├── requirements-cu126.txt # native torch 2.7.x / CUDA 12.6 compatibility tier (bitsandbytes 0.46.0)
├── pin_matrix.json      # supported pinned-stack tiers: reference cu13 + torch2.7-cu126
├── requirements-dev.txt # pyyaml, jsonschema, pytest, nvidia-ml-py (tests only)
├── schema/energy.schema.json   # JSON Schema for the report (energy + optional quality fields)
├── quality/             # fixed public-domain text the perplexity probe scores, + its sha256
├── examples/            # sample energy.json outputs (no-GPU + measured), schema-valid
├── tests/               # pytest: schema validity, param passing, no-GPU honesty
├── tools/check_regression.py   # grade a measured report against the published curve (needs a GPU host)
├── tools/validate.py    # semantic validator: schema-valid ≠ protocol-conformant
├── tools/pin_matrix.py  # select a pin-matrix tier for the host torch/CUDA build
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
- `schema_version` — report format; `ecocompute-energy/1.4` for current runs
- `protocol_version` — the Protocol the report claims (e.g. `ecocompute-protocol/1.2`); required for `decode-only` conformance
- `benchmark` — `ecocompute-energy-methodology`
- `scenario` — `SingleStream` (batch 1) or `Offline`; a nominal label, not a certified benchmark tier
- `system_under_test` — `gpu`, `gpu_arch`, `accelerator_count`, `host`
- `workload` — `model_name`, `params_b`, `precision`, `batch_size`, `decoding`, `context_length`
- `measurement` — `method`, `sample_rate_hz`, `window`, `window_class` (`decode-only` / `legacy-generation-window`), `tokens_per_run`, `iterations`, `warmup`
- `measurement_source` — `direct-nvml` / `ecocompute-dataset`
- `results.total_energy_joules` — joules for the measurement window
- `results.tokens_generated` — total tokens generated (`tokens_per_run × iterations`)
- `results.energy_per_token_mj` — millijoules per generated token (== J per 1000 tokens)
- `results.avg_power_watts` — average power during decode
- `results.throughput_tokens_per_s` — tokens per second
- `results.basis` — `measured` / `interpolated` / `extrapolated`
- `results.vs_fp16_energy_pct` — energy delta vs FP16 baseline (negative = savings)
- `software` — `python`, `packages` (torch, transformers, bitsandbytes, …), `torch_cuda`, `nvidia_driver`, `reference_pins`; `matches_reference_pins` boolean (compared against the reference image tier in `pin_matrix.json`) and `differs_from_reference_pins`

**Optional blocks (additive):**
- `quality` — perplexity probe results: `metric`, `basis`, `value`, `fp16_value`, `delta_vs_fp16_pct`, `mean_nll`, `tokens_evaluated`, `windows`, `seq_len`, `corpus` (schema 1.1)
- `power_trace` — sidecar file metadata: `files[]` entries with `role`, `precision`, `stream`, `samples`, `sha256`, `bytes`, `sample_window`, `integral` (schema 1.3; L0 digest/integral fields schema 1.3-r7)
- `thermal` — `mode`, `basis`, `warmup_runs`, `cooldown_s`, `cooldown_converged`, `temperature_start_c` / `temperature_steady_c` / `temperature_end_c` / `temperature_peak_c`, `steady_state_reached`, `arm_order` (schema 1.3-r5)
- `engine` — inference engine identity: `name`, `version`, `backend`, `model_format`, `model_artifact`, `tokenizer` (schema 1.3-r6)
- `provenance` — `code_commit`, `image`, `dataset_doi`, `reference_values_doi`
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

See [examples/energy.measured.illustrative.json](examples/energy.measured.illustrative.json) for a synthetic complete example at `ecocompute-energy/1.4`. Below is an abridged excerpt of a real `decode-only` report — trial 1 of the archived A800 Qwen2.5-3B NF4 replication (DOI `10.5281/zenodo.25403148`); the FP16 baseline's sidecar entries and the long `*_note` prose are omitted:

```json
{
  "schema_version": "ecocompute-energy/1.4",
  "protocol_version": "ecocompute-protocol/1.2",
  "benchmark": "ecocompute-energy-methodology",
  "follows_mlcommons_energy_reporting_conventions": true,
  "certified_benchmark_result": false,
  "scenario": "SingleStream",
  "scenario_note": "Nominal label derived from batch size (1 -> SingleStream, else Offline). This is NOT enforced by MLPerf LoadGen: ...",
  "timestamp_utc": "2026-12-18T03:27:57.980565Z",
  "system_under_test": {
    "gpu": "NVIDIA A800-SXM4-80GB",
    "gpu_arch": "ampere",
    "accelerator_count": 1,
    "host": "Linux-4.18.0-147.5.2.15.h1109.eulerosv2r10.x86_64-x86_64-with-glibc2.35"
  },
  "workload": {
    "model_name": "Qwen/Qwen2.5-3B",
    "params_b": 3.0,
    "precision": "NF4",
    "batch_size": 1,
    "decoding": "greedy",
    "context_length": 2048
  },
  "measurement": {
    "method": "NVML on-device power sampling",
    "sample_rate_hz": 14.809,
    "window": "generation",
    "window_class": "decode-only",
    "window_note": "decode-only window: the prompt is prefilled once per arm before the sampler starts and each measured iteration decodes from that cached KV prefix - prefill, model load, quantization and warm-up excluded (protocol v1.2 4.4); idle power is not subtracted",
    "tokens_per_run": 256,
    "iterations": 10,
    "warmup": 2
  },
  "thermal": {
    "mode": "cold",
    "basis": "measured",
    "warmup_runs": 2,
    "cooldown_s": 2.0,
    "cooldown_converged": true,
    "temperature_start_c": 34,
    "temperature_steady_c": null,
    "temperature_end_c": 32,
    "temperature_peak_c": 34,
    "steady_state_reached": false,
    "arm_order": "randomized"
  },
  "software": {
    "python": "3.13.9",
    "packages": {
      "torch": "2.7.1",
      "transformers": "4.57.6",
      "bitsandbytes": "0.46.0",
      "accelerate": "1.14.0",
      "nvidia-ml-py": "13.610.43",
      "sentencepiece": "0.2.2"
    },
    "torch_cuda": "12.6",
    "nvidia_driver": "535.161.07",
    "reference_pins": {
      "transformers": "4.57.6",
      "bitsandbytes": "0.43.3",
      "accelerate": "1.14.0",
      "nvidia-ml-py": "13.610.43",
      "sentencepiece": "0.2.2"
    },
    "matches_reference_pins": false,
    "differs_from_reference_pins": ["bitsandbytes 0.46.0 != 0.43.3"],
    "comparability_note": "This run did not use the published pins; ..."
  },
  "provenance": {
    "tool": "https://quantenergy.tech",
    "dataset_doi": "10.5281/zenodo.24709376",
    "reference_values_doi": "10.5281/zenodo.19647290",
    "code": "https://github.com/hongping-zh/ecocompute-mlcube",
    "code_commit": "unavailable",
    "image": "unavailable"
  },
  "measurement_source": "direct-nvml",
  "results": {
    "total_energy_joules": 6662.38,
    "tokens_generated": 2560,
    "energy_per_token_mj": 2602.492,
    "avg_power_watts": 79.8,
    "throughput_tokens_per_s": 30.6,
    "basis": "measured",
    "fp16_energy_per_token_mj": 2977.943,
    "fp16_avg_power_watts": 133.9,
    "fp16_throughput_tokens_per_s": 44.9,
    "vs_fp16_energy_pct": -12.6,
    "fp16_cooldown_s": 0.0,
    "fp16_cooldown_converged": true
  },
  "quality": {
    "metric": "perplexity",
    "basis": "measured",
    "value": 5.8006,
    "fp16_value": 4.5473,
    "delta_vs_fp16_pct": 27.561,
    "mean_nll": 1.757963,
    "tokens_evaluated": 14123,
    "windows": 14,
    "seq_len": 1024,
    "corpus": {
      "name": "eval_text.txt",
      "bytes": 60600,
      "sha256": "22ac091a6383740d30f8e41ae144032c873c772db5e1c901112c1c330fdc5504"
    }
  },
  "power_trace": {
    "format": "csv",
    "columns": ["t_s", "power_w"],
    "sample_rate_hz": 14.809,
    "window": "generation",
    "l0_revision": "1.3-r7",
    "files": [
      {
        "role": "primary",
        "precision": "NF4",
        "file": "power_trace_measure.csv",
        "stream": "measure_window",
        "samples": 1242,
        "dropped_samples": 0,
        "sha256": "f5e652545e264bbe518894f1c4c4f15abe59f52576f1592a291b3585e02b4f72",
        "bytes": 17251,
        "sample_window": { "first_sample": 0, "last_sample": 1241 },
        "integral": { "rule": "trapezoid-csv-v1", "value": 6662.379847, "unit": "joules" }
      },
      {
        "role": "primary",
        "precision": "NF4",
        "file": "power_trace.csv",
        "stream": "whole_run",
        "samples": 1532,
        "dropped_samples": 0,
        "sha256": "53e91252ba50b12b4218f0a720cb615f070f83a6c5d678a53b77fdd4a080bd83",
        "bytes": 21427,
        "phases": {
          "trace_start_s": 0.0,
          "load_start_s": 0.0,
          "model_ready_s": 2.883,
          "warmup_end_s": 20.054,
          "measure_start_s": 20.054,
          "measure_end_s": 103.596,
          "quality_start_s": 103.604,
          "quality_end_s": 104.497,
          "trace_end_s": 104.498
        }
      }
    ]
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
Every `power_trace` file entry may now carry `sha256` + `bytes` (sidecar digest and size, distinguishing a truncated download from a tampered file), `sample_window` (window indices: 0-based data rows, both ends inclusive) and `integral` (`rule: "trapezoid-csv-v1"`, `value` in joules). Two changes of substance: **(1)** the dedicated measurement-window sampler (generation-window with per-iteration prefill in r12 and earlier; decode-only in the r13 container and on `main` after r12) dumps its *own* CSV (`power_trace_measure*.csv`, `stream: "measure_window"`) — timestamps are quantized to `%.3f` at capture, so `round(integral.value, 3) == results.total_energy_joules` **exactly**, re-derivable by any reader bit-for-bit; **(2)** the whole-run trace (`stream: "whole_run"`) keeps phase markers and a digest but makes **no** integral claim — it is a second, unsynchronized stream at the same nominal pacing rate, and integrating its window slice reproduces the headline only up to sampling-phase noise (~2%), not exactly. Reports carry `power_trace.l0_revision: "1.3-r7"` as the decidable production stamp; `files[].window` is renamed `sample_window` (three-way name collision with `power_trace.window` and `measurement.window`). Additive — older reports remain valid; the validator gained clause 4.7 (cross-field coherence of the L0 fields), and since the recompute extension also clauses 4.7.5–4.7.8: when `tools/validate.py` runs in the directory holding the sidecars it re-derives the sha256 over raw bytes (classifying truncated vs tampered from the declared `bytes`), re-integrates the in-window rows with the same expression order, and cross-checks each `integral.value` against its own arm's headline — `results.total_energy_joules` for the primary sidecar, `fp16_energy_per_token_mj x tokens_generated` (mJ-quantization floor included) for the FP16 baseline sidecar. An FP16 window whose `tokens_generated` or `fp16_energy_per_token_mj` is missing or non-positive is flagged unverifiable rather than skipped, and at most one `fp16_baseline` measure-window file is permitted per report; alongside, the stored arithmetics `tokens_generated == tokens_per_run x iterations` (4.3.2) and `vs_fp16_energy_pct == (energy_per_token_mj / fp16_energy_per_token_mj - 1) x 100` (4.2.1, within its one-decimal storage floor) must hold.

---

## Context length and measurement-window comparability

The published v1.1.0 baseline anchors used the **legacy generation-window**
protocol: a nominal ~20-token prompt (regardless of the recorded
`context_length`, prior to PR #22) was re-prefilled in every one of the 10
iterations, and the sampler window covered that prefill, so prefill energy was
amortized into the reported mJ/token. The r12 container and quickstart assets
(and earlier releases) still carry that behavior.

The `schema-1.4-r14` container and quickstart assets — and current `main` —
measure **decode-only**: the prompt is tiled or truncated to `context_length`
(2048 by default, clamped to the model's maximum positions) and prefilled once
per arm *outside* the power-sampler window, then each measured iteration
decodes 256 tokens from the cached KV prefix with the cache rewound to the
prompt length. The prefill logits yield the first greedy token; 255 cached
forward passes complete the 256-token iteration. Both arms of a run use the same window.
`measurement.window_note` describes the window, and on current `main` the
machine-readable `measurement.window_class` is `decode-only` or
`legacy-generation-window` (Protocol v1.2 §4.4); the validator requires the
field for a measured report. The r13 container predates
the field and states decode-only in `window_note` only.

A 2048-token decode-only run is therefore **not directly comparable** with the
v1.1.0 legacy anchors either: both the prompt length and the measurement
window differ. Refresh reference curves under the decode-only protocol before
treating any ΔE% as a drop-in replacement for the v1.1.0 numbers.

**Core submission** (2048-token decode-only protocol class):
- `context_length = 2048`
- `engine` absent or `engine.name = transformers`
- decode-only window with a once-per-arm prefill (`measurement.window_class: "decode-only"`; see `measurement.window_note`)

**Exploratory / separate comparability class:**
- `context_length ≠ 2048`, **or** `engine.name` other than `transformers` (schema 1.3-r6), **or** a legacy generation-window report (`measurement.window_class: "legacy-generation-window"`; including the v1.1.0 anchors and r12-and-earlier container runs, which re-prefilled in every iteration; the r13 container measures decode-only but predates the class field)
- Not directly comparable with the v1.1.0 anchors or with 2048-token decode-only runs; plotted and analyzed separately. Cross-engine runs pair against their own engine-internal FP16 baseline (see [docs/backends.md](docs/backends.md), A3).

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

Those are Protocol v1.1 MUSTs — plus the Protocol v1.2 §4.4 window-class MUST for measured reports — checked by the semantic validator:

```bash
python3 tools/validate.py ecocompute-out/energy.json
# or via the entrypoint alias:
python3 entrypoint.py validate ecocompute-out/energy.json --profile v1.1-core
```

**Three verdicts, deliberately distinct:**

| Verdict | Meaning |
|---|---|
| `schema-valid` | Structure passes `energy.schema.json` — and nothing more |
| `protocol-conformant` | Schema-valid **plus** every Protocol v1.1 MUST and the Protocol v1.2 window-class MUST (v1.1-core profile) |
| `dataset-eligible` | Protocol-conformant plus reportability extras (every declared power-trace sidecar present next to the report, its sha256 and declared byte count recomputed on disk, a complete full-L0 `measure_window` sidecar for each required arm, achieved sample rate, `basis: measured`, reference transformers engine); replication counts and review stay dataset-level |

**The certificate boundary:** `protocol-conformant` is open only to a measured report. `results.basis: "measured"` and `measurement_source: "direct-nvml"` require each other (§4.1.4), and a dataset-derived fallback — honest and schema-valid as it is — is never protocol-conformant. The checks that protect field-level claims (the 4.2 same-session baseline and the 4.7.7 headline chain) key off a measured provenance claim or the fields the report actually carries, never the self-declared `basis` label alone, so relabelling `basis` to `interpolated` cannot switch arithmetic off.

### Schema 1.3-r9 / r10 / r11 (2026-12)
r9 (2026-12-14) added `thermal.cooldown_converged`, the optional provenance DOIs (`dataset_doi`, `reference_values_doi`), and the 4.7.7 headline-chain / 4.1.2 achieved-rate validator checks; the container's sampler now paces to a deadline and declares the ACHIEVED rate. r10 (2026-12-14) makes that declaration fractional (no integer rounding into or below the 10 Hz floor), samples the thermal peak during the window instead of taking max(first, last), records the FP16 baseline arm's cooldown in `results`, and makes `quickstart.sh` propagate the container's exit code (3 is a valid report with a failed arm, not a retry). r11 (2026-12-15) is a patch release with no schema change: a randomized measured arm whose enforced cooldown could not run (`cooldown_converged: null`, `cooldown_s: 0`, disclosed in `thermal.note`) is accepted by the validator as the honest "no wait ran" state (an absent key, or `false` — a wait that ran and timed out — still violates 4.6.2), the container records that state as `null` instead of `false` when the idle-reference probe reads no power or `--cooldown_max_s 0`, reports an already-idle card as converged instead of as a no-cooldown deviation, and `tools/check_regression.py` returns the constant `A` for a null `Nstar` (degenerate ampere/NF4 fit). Additive: `schema_version` stays `ecocompute-energy/1.3`; pre-r11 reports remain valid.

### Schema 1.4-r12 (2026-12-16)
The r12 release (tag 1.4-r12) collects the post-r11 `main` work and the r12 tightening. **Schema:** `schema_version` enum gains `ecocompute-energy/1.4` and the conditional rules accept 1.3 and 1.4 (1.3 reports remain valid); `sample_rate_hz` (measurement and power_trace) is formally a fractional number — the type relaxation was on `main` after r11 without a version bump, and 1.4 makes it a released change; the validator, not the schema, enforces the 10 Hz floor. **Post-r11 container/CI fixes:** the image ships `tools/validate.py` so `entrypoint.py validate` works inside the image without `ModuleNotFoundError`; the built-in schema checker (used when `jsonschema` is absent, as in the production image) covers `pattern`, `minLength`, `allOf` and `if`/`then`/`else` and refuses unknown assertion keywords instead of passing them; the Docker base image is CUDA 13.0.3 on Ubuntu 24.04, matching the cu13 lock; `doctor.py` reports an empty NVML device list as a message instead of crashing; `quickstart.sh` takes `ECOCOMPUTE_BATCH_SIZE`, defaults to the digest-pinned image, and the one-liner wrapper pins that digest; the validator grades the timestamps and any declared integral of every readable sidecar regardless of `stream`, reads digest-less sidecars that sit next to the report, and `dataset-eligible` requires each listed sidecar to exist. **Validator r12:** the basis-relabel bypass is closed — measured provenance is two-way (`results.basis: measured` ⇔ `measurement_source: direct-nvml`), protocol conformance is restricted to measured reports, and the 4.2 baseline / 4.7.7 headline-chain checks stay active when their fields are present whatever the basis label says; a measured report with a `power_trace` block must name a full-L0 `stream: "measure_window"` sidecar per required arm (primary, plus the FP16 baseline when its comparison is claimed) — relabelling the stream to `whole_run` or deleting `stream`/an L0 field is schema-valid at best (§4.7.2); `dataset-eligible` recomputes each sidecar's sha256 and declared byte count on disk and requires the same full-L0 targets; the weak checks are graded without regard to the basis label — §4.7.9 power/throughput consistency, §4.6.5 thermal-peak sanity, §4.3.2 `engine.model_format` against `workload.precision`, and §4.5.5 quality-block arithmetic/provenance. **No-GPU reference:** `REFERENCE` gains per-card delta fits for Ada RTX 4090 (NF4, INT8) and RTX 4090D (NF4), matched against the NVML product name and used ahead of the pooled class curve (FP16 absolute energy stays class-level). **Docs:** repeat-run copy is corrected — each arm may wait up to 240 s of enforced cooldown, so a warm run takes several minutes, not "~2 minutes". The r12 image and release assets predate the decode-only window (2026-12-16): they re-prefilled the prompt in every iteration and included that prefill in the reported energy. The r13 release moves the published image and quickstart assets to the decode-only window (see below).

### Schema 1.4-r13 (2026-12-17)
Patch release over r12 (tag 1.4-r13): **no schema change** — `schema_version` stays `ecocompute-energy/1.4` and `schema/energy.schema.json` is byte-identical to r12 (`094bec15…`). **Measurement window:** the published image and quickstart assets move to the decode-only window — the prompt is tiled or truncated to `context_length` (2048 default) and prefilled once per arm outside the power-sampler window; each measured iteration decodes 256 tokens from a cached KV prefix rewound to the prompt length. The r12 and earlier containers/assets remain legacy generation-window runs (per-iteration prefill inside the window) and are a separate comparability class. **Container:** `--gpu_arch` defaults to `auto` when omitted; the NVML active-device handle prefers torch's logical `cuda:0` UUID over NVML index 0 (issue #52 follow-up); native setup selects a documented pin-matrix tier (`cu13-reference` or `torch2.7-cu126`, bitsandbytes 0.46.0) and flags non-reference stacks in `software.differs_from_reference_pins`; timestamps use `datetime.now(timezone.utc)`. **Validator:** the 4.1.2 achieved-rate floor is strict — sidecar timestamps implying less than 10.0 Hz are flagged without the r12 5% tolerance; the stdlib schema checker is covered by parity tests against the entrypoint's copy on the shipped fixture and keyword mutants. **Packaging/CI:** `run.sh` is bash 3.2-portable (no associative arrays or case-conversion expansions); `quickstart.sh` updates an existing checkout in place; external GitHub Actions are pinned by commit SHA and workflows declare read-only top-level permissions. **Release pin note:** the r13 tag tree (`98c0ae0`) still carries the r12 image digest and `main` as quickstart's default ref; follow-up commit `ff45355` pinned the r13 digest and supplied the uploaded release assets, and the published tag is not moved.

### Schema 1.4-r14 (2026-12-17): machine-readable window class and protocol_version

The r14 release keeps `schema_version` at `ecocompute-energy/1.4` and is additive: `measurement.window_class` is a string enum, `legacy-generation-window` or `decode-only` (Protocol v1.2 §4.4), and top-level `protocol_version` is an optional string matching `ecocompute-protocol/MAJOR.MINOR`. **Container:** measured runs write `decode-only`; the no-GPU reference path writes `legacy-generation-window`, and both `reference_estimate()` and `measurement.window_note` say explicitly that the values come from the legacy generation-window curves. Every report from r14 and current `main` also writes `protocol_version: "ecocompute-protocol/1.2"`. The decode loop no longer runs an extra forward pass: the prefill logits seed the first greedy token, so a 256-token decode performs 255 cached forward passes and the recorded generated count is exact (an unrecognised KV-cache type raises `TypeError`). **Validator:** a measured report that omits `window_class` is schema-valid but not protocol-conformant; a value outside the enum is schema-invalid. The class cannot be inferred from `window_note`. A measured `decode-only` report must also declare `protocol_version` `ecocompute-protocol/1.2` or later (Protocol v1.2 §4.4.5); missing or older is a protocol violation, a malformed value is schema-invalid, and legacy v1.1 reports may omit the field. **Regression tool:** `tools/check_regression.py` grades only reports declaring `legacy-generation-window` and `window: "generation"`; a `decode-only` or unclassified report is skipped with exit code 2 rather than compared against anchors fitted under another window. **Release pin integrity:** `quickstart.sh` defaults `ECOMPUTE_REF` to `schema-1.4-r14` (matching its r14 digest-pinned image), and its `--help` header plus `QUICKSTART.md` name that digest instead of the stale r12 `b8b1e857…`; `tools/check_release_pins.py` additionally checks active digest agreement across `quickstart.sh`/`run.sh`, every digest prefix in current-facing docs, the default ref, and (when fetched) the local tag tree. The published r13 tag tree (`98c0ae0`) is an explicit documented historical exception: it still carries the r12 digest and `main` ref, while follow-up commit `ff45355` pinned the r13 digest and supplied the uploaded `quickstart.sh` and `run-v7/run.sh` assets; the tag is not moved. `CONTRIBUTING.md` now requires verifying the tag tree and uploading assets from the same recorded commit. The r13 image/release assets predate the `window_class` and `protocol_version` fields (their measured reports carry only the prose note). `--prefetch` prints the estimator response’s `window_class` and warns that a legacy generation-window site prediction is not directly comparable with the container’s decode-only measurement. **Archival release v1.0.0 (2026-12-19).** The plain-version release `v1.0.0` is the archival release cited by the JOSS submission (`paper.md`; `CITATION.cff`). It has **no runtime change** from `schema-1.4-r14`: container code, the schema and validator hashes below, and the pinned image digest are identical; a `v*` tag-triggered image build is a distinct manifest with the same runtime. Its Zenodo version DOI is `10.5281/zenodo.25402564` (concept DOI `10.5281/zenodo.23974825`), recorded in `CITATION.cff`, `README.md`, `NOTICE` and `paper.md`/`paper.bib`. The `schema-1.4-r14` software release itself is archived on Zenodo as `10.5281/zenodo.25322789`; the Protocol v1.2 text is archived on Zenodo at `10.5281/zenodo.25410365` (concept `10.5281/zenodo.25410364`; the rendered copy stays at quantenergy.tech/spec/ecocompute-protocol-v1.2.html).

**Exit codes** (CI-friendly):
- `0` — conformant/eligible
- `1` — schema-valid but violating (violations listed with the protocol clause number)
- `2` — schema-invalid
- `3` — cannot read the report
- `5` — (entrypoint `energy_estimate`/`run` only) the written report failed schema validation
- `64` — usage error

**Honest failure states pass:** `steady_state_reached: false` and `thermal.basis: "unavailable"` are valid reports of reality, not violations — only fabrication that breaks arithmetic self-consistency fails. A fallback report (`results.basis` other than `measured`) is schema-valid at best, never protocol-conformant. A self-consistent fabrication (a moved window, a zero-or-negative headline on a whole-run record, a declared-but-not-achieved rate) is out of this checker's reach; see the threat model below.

**Protocol v1.1 MUSTs checked:**
- Measured provenance for conformance: `results.basis: measured` and `measurement_source: direct-nvml` are mutually required; a non-measured report is schema-valid at best (§4.1.4)
- NVML method for measured reports (§4.1.1)
- Achieved rate ≥ 10 Hz (§4.1.2), judged strictly from the sidecar timestamps (no tolerance)
- 256 tokens / 10 iterations / greedy decoding (§4.3.2)
- Measurement window stated with the prompt prefill outside it in the r13 container and on current `main` (decode-only window in `measurement.window_note`; §4.4.1)
- Machine-readable window class for measured reports (Protocol v1.2 §4.4): `measurement.window_class` must be `decode-only` or `legacy-generation-window`; a missing class is a protocol violation (fails closed), an unknown value is schema-invalid, and prose in `window_note` is never a substitute
- Protocol version on decode-only reports (Protocol v1.2 §4.4.5): `protocol_version` must be `ecocompute-protocol/1.2` or later when `window_class` is `decode-only`; a missing or older version is a protocol violation, a malformed value is schema-invalid, and legacy v1.1 reports may omit it
- FP16-baseline rule covers every non-FP16 precision, keyed off a measured provenance claim or direct-nvml source so relabelling `basis` cannot switch it off (§4.2.1)
- Headline chain `total_energy_joules = energy_per_token_mj × tokens_generated / 1000` whenever those fields are present, whatever the basis label; a measured report must carry all three (§4.7.7)
- Measured thermal blocks need warm-up + cooldown + start/end/peak temperatures with the steady temperature excused only by the honest `steady_state_reached: false` (§4.6.1/4.6.4)
- Arm order recorded as randomized/counterbalanced or a disclosed deviation (§4.6.2)
- Cooldown records on a randomized measured arm: `cooldown_s` and `cooldown_converged` present; `false` is a timed-out wait, `null` with `cooldown_s: 0` is a disclosed "no wait ran" (§4.6.2)
- Full-L0 evidence target when a `power_trace` block is present: a measured report must carry a complete `stream: "measure_window"` sidecar (`sha256`, `bytes`, `sample_window`, `integral`) for every required arm — `primary`, plus `fp16_baseline` when an FP16 comparison is claimed; relabelling `stream` to `whole_run` or dropping an L0 field is schema-valid at best, and any partial L0 claim must carry all four fields (§4.7.2)
- Power/throughput consistency: when `avg_power_watts`, `throughput_tokens_per_s` and `energy_per_token_mj` are present (or the `fp16_*` baseline triple), `avg_power_watts / throughput_tokens_per_s × 1000` must reproduce the stored per-token energy within stored rounding, whatever the basis label (§4.7.9)
- Thermal peak sanity: `thermal.temperature_peak_c` cannot be below any recorded start, steady or end reading, whatever `thermal.basis` says (§4.6.5)
- No format relabelling: an `engine.model_format` naming a foreign quantized family (GGUF/GGML/GPTQ/AWQ/FP8/int4/int8/…) or the other bitsandbytes width while `workload.precision` is NF4/INT8 is a violation; `Q4_0` requires an artifact naming `q4_0` (§4.3.2)
- Quality-block arithmetic: a measured `quality.value` must equal `exp(mean_nll)` within rounding, `delta_vs_fp16_pct` must follow from `value` and `fp16_value` (recorded together), counts and corpus identity (`name`/`bytes`/`sha256`) must be present; an `unavailable` block must record `error` and carry no measured numbers (§4.5.5)
- Conformance is defined against schema 1.2+ (§4.5.2)

**Provenance container identity (optional).** `provenance.code_commit` and `provenance.image` record the commit and image reference the producing container was built from, injected as Docker build args (`ECOMPUTE_CODE_COMMIT` / `ECOMPUTE_IMAGE_REF` → ENV, read by the entrypoint). A bare local run records `"unavailable"` honestly. These fields are **traceability, not endorsement**: whoever runs the build stamps the values, anyone can rebuild an image with arbitrary strings, and the validator (clause 5.4) checks only their shape — a non-empty string, never the truth. Schema-wise they are optional typed properties of the provenance object.

**Pinned artifacts** (sha256 over the LF-normalized committed repository bytes, not a CRLF working-tree checkout; the schema and validator hashes below are the `schema-1.4-r14` release artifacts, unchanged in the `v1.0.0` archival release; the image is built by CI from the release commit and its digest is pinned in the follow-up release commit):
- Report schema SHA-256: `026f2ca8e4d1c837c43be13f028298531583a8bd2a0f85eefeae94e618c57408` (additive `measurement.window_class` enum and top-level `protocol_version` pattern; r13 release: `094bec15…`, unchanged from r12)
- `tools/validate.py` SHA-256: `db0763afe1998f5ba9ae9cde423c62c347845ffffc44039aa8b112863fc9c07f` (requires `measurement.window_class` for measured reports and `protocol_version` 1.2+ on decode-only reports; r13 release: `e45dc4fb…`, strict 10 Hz floor retained)
- Container image: `ghcr.io/hongping-zh/ecocompute-mlcube@sha256:04667168955463e3e0d6cb078c741e1e6956c8f0c258326fc9581b3b45d6529e` — CI-built from the `schema-1.4-r14` release commit `eb59786` (run 50018242479; the smoke test pulled and validated the built image) and pinned in the tagged follow-up commit (tag `schema-1.4-r14` points at that follow-up commit). A tag-triggered build from the follow-up commit is a distinct manifest (`:0.1.0`, `:sha-<follow-up>`) with identical runtime code, schema and validator; the pinned digest is the one recorded here. Historical images: r13 `ghcr.io/hongping-zh/ecocompute-mlcube@sha256:7a121484b95a912f5e03bcb298ebeda776dc4b531b7cbe87f448b48dcf49fb7d`, built from `98c0ae0`; r12 `ghcr.io/hongping-zh/ecocompute-mlcube@sha256:b8b1e8571e59343a9b503fa26ccc1bdd58c4c8d0e19210b6cb0e35724de91f3e`, built from `b47a367`

The schema hash changed additively since r7: the two optional #55 `results` fields, then the r9 additions — `thermal.cooldown_converged` (the 4.6.2 honest timeout record) and the optional `provenance.dataset_doi` / `provenance.reference_values_doi` DOIs. The r12 release moved the hash to `094bec15…`: `schema_version` gains `ecocompute-energy/1.4` (the conditional rules accept 1.3 and 1.4), and the `sample_rate_hz` widening from integer to fractional number — present on `main` after r11 without a version bump — is now a released 1.4 change. The validator, not the schema, enforces the 10 Hz floor, so a slow host yields an honest, schema-valid, protocol-nonconformant report rather than a mislabelled schema failure. 1.3 reports remain valid. The validator hash history: r8 shipped the two-arm 4.7.7 fix; r9 adds the 4.7.7 headline-chain and 4.1.2 achieved-sample-rate checks (issue #52, see CHANGELOG); r10 adds the 4.6.2 cooldown-record checks (primary and baseline arm), the positive-headline requirement on measured reports, and the seed-note requirement for randomized arms; r11 accepts an explicit `cooldown_converged: null` with `cooldown_s: 0` and a note that discloses the missing cooldown, and flags a null with a positive wait; r12 adds the built-in stdlib schema checker (so the validator runs without `jsonschema`, as in the production image), closes the basis-relabel bypass (measured provenance is two-way, conformance requires a measured report, and the 4.2/4.7.7 checks key off a measured claim or the fields present), requires full-L0 measure-window sidecar targets per required arm when a `power_trace` block is present (§4.7.2), recomputes sidecar sha256 and declared byte count on disk and requires the same L0 targets at `dataset-eligible`, and grades §4.7.9 power/throughput consistency, §4.6.5 thermal-peak sanity, §4.3.2 `engine.model_format` against `workload.precision`, and §4.5.5 quality-block arithmetic. r13 (schema unchanged) removes the r12 5% achieved-rate tolerance so the 4.1.2 10 Hz floor is strict, and adds parity tests locking the stdlib schema checker to the entrypoint copy. The `schema-1.3-r11` release's `SHA256SUMS` / `SHA256SUMS.all` pin the r11 release schema (`8546a969…`, unchanged from r10) and the r11 release validator (`cf4110ae…`), alongside that release's `quickstart.sh`; those r11 assets predate the post-r11 fixes above. The r12 release's `SHA256SUMS.all` pins the r12 schema (`094bec15…`) and r12 validator (`df5b2d55…`) alongside that release's `quickstart.sh` (`SHA256SUMS` covers `quickstart.sh`). The r13 release's `SHA256SUMS.all` pins the unchanged schema (`094bec15…`) and the r13 validator (`e45dc4fb…`, strict 10 Hz floor) alongside that release's `quickstart.sh`. The `schema-1.4-r14` release's `SHA256SUMS.all` pins the schema (`026f2ca8…`) and validator (`db0763af…`) alongside that release's `quickstart.sh`. Post-r13, the schema adds the optional `protocol_version` pattern and the validator requires `ecocompute-protocol/1.2` or later on a measured `decode-only` report.

---

## The quality probe (perplexity)

Energy on its own cannot say whether a quantization was worth taking: a format that halves the joules and wrecks the model is not a win. So each measured run also scores the perplexity of the model it just measured, and reports `quality.delta_vs_fp16_pct` against the FP16 baseline **from the same run**.

**How it stays out of the energy figure:**
- It is a separate teacher-forcing forward pass, not the decode loop — you cannot get a perplexity out of free generation
- It runs **after `sampler.stop()`**, with the model already loaded, so not one joule of it is charged to `energy_per_token_mj`, and it adds seconds, not minutes
- If it fails (OOM, an unusual head), the report says `quality.basis: "unavailable"` with the error and the energy measurement stands unchanged

**Corpus:** The text is vendored in [`quality/`](quality/) — two public-domain excerpts, ~10.6k words — so a run needs no network and no `datasets` dependency, and every contributor scores the same bytes. Its sha256 is recorded in the report.

**Read the delta, not the absolute number.** Perplexity depends on the text and the tokenizer, so the absolute value is not comparable with published WikiText figures or across models; only FP16-vs-quantized on identical bytes is. And perplexity is a proxy for language-model damage, not a downstream-task quality guarantee. `quality/README.md` says this in more detail.

**Validator (schema 1.4-r12, §4.5.5).** A measured `quality` block is graded as arithmetic, not a label: `value` must equal `exp(mean_nll)` within rounding, `delta_vs_fp16_pct` must follow from `value` and `fp16_value` (the pair is recorded together; a non-FP16 run without the pair needs a `delta_note`), `tokens_evaluated`/`windows`/`seq_len` must be positive integers, and `corpus` must carry `name`, positive integer `bytes` and a 64-char lowercase hex `sha256`. An `unavailable` block must record a non-empty `error` and carry none of the measured numeric fields.

**Overrides:**
- `--quality_text /path/to/your.txt` — use custom text (its sha256 goes into the report, so a run on other bytes can never be silently compared with one on these)
- `--quality_seq_len 2048` — change sequence length
- `--no_quality_probe` or `ECOCOMPUTE_QUALITY=0` — disable the probe entirely

---

## The power-trace sidecar

`energy.json` normally keeps only aggregates (`results.total_energy_joules`, `results.avg_power_watts`) — once a report is written, its measurement window can never be re-examined. That cost us a whole re-analysis once: the published bitsandbytes sessions could not be re-windowed (generation-only vs whole-process) without re-running, because the raw samples were thrown away.

`--power_trace` institutionalises the lesson:

- A second NVML sampler records the **whole run from before the model is loaded** — load, quantization, warm-up, generation, quality probe — and is dumped to `power_trace.csv` (`power_trace_fp16.csv` for the baseline run)
- The report gains a `power_trace` block listing the files, sample counts and **phase markers** (`load_start_s`, `model_ready_s`, `warmup_end_s`, `measure_start_s`, `measure_end_s`, …) on each file's trace clock
- The reported `total_energy_joules` is computed by the *same dedicated measurement-window sampler as before* (decode-only in the r13 container and on `main` after r12; generation-window with per-iteration prefill in r12 and earlier) — enabling the sidecar changes no reported number, it only adds what you can check later

**L0 verifiability fields (schema 1.3-r7)**: the dedicated sampler's own samples are dumped to a second sidecar (`power_trace_measure.csv`, `power_trace_measure_fp16.csv`; `stream: "measure_window"`). Each file entry records `sha256` + `bytes` (integrity: same size + different digest = tampered; different size = truncated download), `sample_window` (inclusive 0-based data-row indices of the measurement window) and `integral` (`rule: "trapezoid-csv-v1"`, the exact trapezoid that produced the headline, recomputed from the CSV bytes as written on disk). Because timestamps are quantized to `%.3f` at capture, **any reader holding the ~KB CSV re-derives the reported headline bit-for-bit**: the primary sidecar rounds to `results.total_energy_joules`; the FP16 sidecar reproduces `fp16_energy_per_token_mj x tokens_generated` within the mJ-per-token storage floor (±tokens × 0.5 µJ) — try it, no GPU needed:

```bash
python3 -c "import hashlib,json; r=json.load(open('examples/accepted-trace/energy.json')); d=hashlib.sha256(open('examples/accepted-trace/power_trace_measure.csv','rb').read()).hexdigest(); print('YES' if d==r['power_trace']['files'][0]['sha256'] else 'TAMPERED')"
```

A runnable accepted/rejected pair ships in [`examples/accepted-trace/`](examples/accepted-trace/) and [`examples/rejected-tampered-trace/`](examples/rejected-tampered-trace/) (one watt digit changed → digest mismatch). The whole-run trace (`stream: "whole_run"`) keeps the phase markers but deliberately carries no integral claim: it is a second, unsynchronized stream at the same nominal pacing rate, so its window integral approximates the headline only up to sampling-phase noise (~2%).

**Threat model, stated honestly.** These fields guard against accidental corruption and arithmetic inconsistency — a truncated download, a tampered sidecar, a headline that drifted from the trace. They do not guard against a malicious author, who can re-sign any digest after editing the CSV: a self-signed hash carries no authority. Re-signing is not even necessary: the window itself is a declaration (a byte-identical CSV with a moved `sample_window` and a consistently restated headline passes both profiles). A sidecar that is absent from the report directory cannot be read, so a report-only check cannot recompute its bytes (the `dataset-eligible` profile closes that gap by requiring every listed sidecar to be present; `protocol-conformant` still grades the report on its own). What a sidecar *does* say is now graded on every stream: a sidecar without a declared digest is still parsed from disk, its sample count and achieved rate checked (§4.1.2, §7.8), and any declared `integral` is re-integrated and linked to the headline (§4.7.6/§4.7.7) whatever its `stream` label — `stream: "whole_run"` is a provenance label, not an exemption. (One bypass of this paragraph's kind is closed: until 2026-11-25, a `files[].file` path that escaped the report directory — absolute, drive-anchored, or a `..` segment — had the recompute read, and certify, a file outside the directory being validated; §4.7.5 now rejects any escaping reference before the first byte is read. The same pattern closes the provenance-relabel bypass: until 2026-12-16, a report could shrink `energy_per_token_mj` and flip `results.basis` to a non-measured label — or relabel both provenance fields — to switch off 4.2 and 4.7.7 and still read `protocol-conformant`; provenance is now two-way (§4.1.4), conformance is restricted to measured reports, and arithmetic checks on fields present are ungated. r12 closes the stream-relabel variant: a measured report with a `power_trace` block must name a full-L0 `measure_window` sidecar for every required arm (primary, plus the FP16 baseline when its comparison is claimed), so relabelling the primary sidecar as `whole_run` — or deleting `stream` or an L0 field — leaves a headline with no file that produced it and is a §4.7.2 violation (schema-valid at best); `dataset-eligible` recomputes each sidecar's sha256 and declared byte count on disk and requires the same full-L0 targets, so a missing CSV or a digest-less entry is no longer eligible. The arithmetic checks added in r12 are ungated by the declared basis label too: `avg_power_watts / throughput_tokens_per_s` must reproduce the per-token headline (§4.7.9), the thermal peak cannot sit below its start/steady/end readings (§4.6.5), `engine.model_format` cannot contradict `workload.precision` (§4.3.2), and a `quality` block must close its own arithmetic (§4.5.5).) External anchoring (release artifacts → archival version DOIs → signatures) is planned as a follow-up RFC. The container identity fields below are traceability, not anchoring: they say which commit produced a report, not that anyone trustworthy vouches for it. This framing is learned from [FlashProve](https://github.com/anthropics/FlashProve), whose commit / prove / verify separation shows what a trust chain needs that self-declared fields cannot supply.

**Certificates, not proofs.** The useful reading of the sidecar is *proof-carrying data*: `energy.json` plus its trace is a certificate produced by an untrusted party, and `tools/validate.py` is a small checker that re-does the producer's arithmetic inside the window the producer declares: digests, sample counts and the window integral are re-derived from bytes on disk. What stays a declaration is listed in the threat model above — the window itself, the token count, the declared sample rate, the container identity, and the measured/fallback provenance label itself (which is why conformance is reserved for measured reports and the arithmetic checks never trust that label to switch them off). That is the same shape as a proof-assistant kernel — don't trust the producer, check the artifact — and it is where formal-methods thinking earns its keep in this project. Three honest consequences:

1. **The verifier/producer split is structural, not institutional.** `validate.py` shares no code path with the measurement entry point (its only third-party dependency is `jsonschema` for the structural schema pass, and it falls back to a built-in stdlib checker — covering every assertion keyword the schema uses, refusing unknown ones — when `jsonschema` is absent; the recompute core — digests, integrals — is standard-library only), but it is still one implementation by one author. Author self-test and contributor reports pass through the *same* checker under the same assumptions — an extended self-test, not an independent verification.
2. **The logical closure is an independent re-implementation.** Extracting the validator's rule set into a language-agnostic executable specification, so a third party can recompute `integral` in any language without reading our Python, is the follow-up that would close that gap. That is worth more than importing a proof assistant, and it is future work (2.1-RFC territory), not a present claim. A second-language implementation does exist on the protocol side (`ecocompute-lite`, Go, by the same author), but it does not recompute the L0 integral — the honest state of the project is one author, two languages, one shared spec, not an independent verification.
3. **What we will not do.** No measured energy figure will be stated as a theorem or described as "formally verified": a checker proves the arithmetic self-consistency of data a tool produced, and says nothing about the physics. The existing disclaimers (`certified_benchmark_result: false`, "This is not a certified benchmark") are deliberate and stay.

With the sidecar, any reader can re-integrate the trace over a different window (e.g. whole-process including load, or decode-only; the r13 measure window is decode-only, while r12 and earlier also include the per-iteration prefill) without re-running the GPU: the phase markers are the cut points. Files are plain two-column CSVs (`t_s,power_w`), one per measured run.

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

**Pin matrix (`pin_matrix.json`).** Supported stacks are listed in
[`pin_matrix.json`](pin_matrix.json); native setup selects the tier matching
the host's actual torch/CUDA build via [`tools/pin_matrix.py`](tools/pin_matrix.py):

| Tier | Host torch / CUDA | bitsandbytes | Requirements file | Role |
|---|---|---|---|---|
| `cu13-reference` | 2.13.x / CUDA 13.0 | 0.43.3 | `requirements.txt` (lock: `requirements.lock.txt`) | Published Docker image reference stack |
| `torch2.7-cu126` | 2.7.x / CUDA 12.6 | 0.46.0 | `requirements-cu126.txt` | Documented native compatibility tier (e.g. A800; issue #52) |

The `torch2.7-cu126` tier keeps `transformers`, `accelerate`, `nvidia-ml-py`,
`pyyaml` and `sentencepiece` on the reference pins and changes only
bitsandbytes to 0.46.0, whose wheels include the cuda126 kernels that 0.43.3
lacks (issue #52: no `libbitsandbytes_cuda126.so` / missing `triton.ops` on
torch 2.7.1+cu126). It is **not** the reference stack: a report from it still
carries `software.matches_reference_pins: false` and
`software.differs_from_reference_pins: ["bitsandbytes 0.46.0 != 0.43.3"]`, so
`vs_fp16_energy_pct` is a separate comparability class, not directly
comparable with image runs. Hosts outside the matrix keep the previous
behavior (reference pins minus torch, then the bitsandbytes preflight).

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
2. Cross-engine runs are engine-relative (never pooled with the v1.1.0 transformers curves, same standing as `context_length != 2048` and legacy generation-window reports)
3. Relabelling a foreign format (e.g. GGUF Q4_K_M) as `precision: NF4/INT8` is a violation — the validator flags both a foreign `engine.name` with NF4/INT8 and any `engine.model_format` that contradicts `workload.precision` (GGUF/GGML/GPTQ/AWQ/FP8/int4/int8…, or a swapped NF4/INT8 width; `Q4_0` requires a `q4_0` artifact) under §4.3.2
4. The `engine` block (schema 1.3-r6) records what generated the tokens — absent means the transformers reference stack, so every existing report stays valid unchanged
5. A CPU reference fake adapter (`adapters/fake/`) plus contract tests — including a deliberately cheating adapter that must be caught — ship in CI with no GPU and no downloads; nothing in the production path loads `adapters/` yet

---

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -q
```

The suite is CPU-only (366 tests on `v1.0.0`; no GPU, no Docker, no network) and asserts that:
- Every report validates against the schema
- Parameters flow into the output
- `batch_size` selects the scenario
- The no-GPU path never labels a result as `measured`

CI (`.github/workflows/ci.yml`) runs these tests plus a full `Dockerfile.cpu` build + container run + schema check on every push/PR, and a separate `mlcube-contract` job drives the CPU image through the real `mlcube` CLI. `REVIEWING.md` documents the no-GPU review path with the expected output and exit code of each command.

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
