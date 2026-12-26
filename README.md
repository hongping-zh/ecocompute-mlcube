# Does quantization actually save energy? Measure it on your GPU.

**EcoCompute** is an open-source [MLCube](https://mlcommons.org/en/mlcube/) container plus 360+ measured configurations across 4 GPU architectures (Turing, Ampere, Ada, Blackwell; mostly n = 2, direct NVML). See where YOUR measurement falls on the published crossover curve — or verify a shipped record in 30 seconds on CPU.

**[▶ Try the 30-second CPU demo — no GPU needed](#30-second-demo--no-gpu)**

⭐ **If this saves you a quantization mistake — or catches one — [star the repo](https://github.com/hongping-zh/ecocompute-mlcube).** Stars are how the next person finds it.

[![CI](https://github.com/hongping-zh/ecocompute-mlcube/actions/workflows/ci.yml/badge.svg)](https://github.com/hongping-zh/ecocompute-mlcube/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ecocompute-mlcube.svg)](https://pypi.org/project/ecocompute-mlcube/)
[![Release](https://img.shields.io/github/v/release/hongping-zh/ecocompute-mlcube)](https://github.com/hongping-zh/ecocompute-mlcube/releases/latest)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23974825.svg)](https://doi.org/10.5281/zenodo.23974825)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Proof, not promises:**
✅ [3 community contributors · 7 runs on RTX 3050 Ti, V100S and A800 — external-layer observations, including the first decode-only-layer replication](#acknowledgments) ·
✅ [Listed in the GSF awesome-green-software curated list (AI — Energy)](https://github.com/Green-Software-Foundation/awesome-green-software) ·
✅ [Findings reflected in the Hugging Face Optimum docs](https://huggingface.co/docs/optimum/concept_guides/quantization) (based on dataset v1.1.0) ·
✅ [Dataset on Hugging Face](https://huggingface.co/datasets/hongpingzhang/ecocompute-energy-efficiency) ·
✅ [Schema lineage from the public MLCommons discussion (#2558)](https://github.com/mlcommons/inference/issues/2558)

![The quantization energy crossover curve](assets/crossover_curve.png)

*NF4 / INT8 / FP8 energy per token relative to FP16 at batch size 1, measured across 4 GPU architectures. Curves above the dashed baseline mean quantization **costs** energy — the crossover where they drop below it moves with model size, hardware, and library version. Data: [EcoCompute Benchmark Dataset v1.2.0](https://doi.org/10.5281/zenodo.24709376).*

Challenges "quantize everything = green" with real measurements — see [What we found](#what-we-found).

> **Free Colab T4 note (§4.6.2):** free-T4 runs are directional only — once the CUDA context is active the T4 idles at about 27 W, so the forced cooldown cannot reach the protocol’s idle target and the report records `cooldown_converged: false` (below `protocol-conformant`); session-to-session throughput also varies by ~5%. Background: [27 watts on an empty T4](https://quantenergy.tech/blog/cooldown-line-27-watts.html) · verification record [#50](https://github.com/hongping-zh/ecocompute-mlcube/issues/50).

---

## 30-second demo — no GPU

CPU only, no GPU, no Docker, no model download. Python 3.10+ is the only requirement — the same tools are on PyPI, so there is nothing to clone:

```bash
pipx run ecocompute-mlcube demo     # or: uvx ecocompute-mlcube demo — or: pip install ecocompute-mlcube
```

(The PyPI distribution is `ecocompute-mlcube`; the installed command is `ecocompute`, with `ecocompute-mlcube` as an alias.)

Prefer a checkout? From a clone of this repo (`jsonschema` optional — a bundled stdlib checker covers the shipped schema):

```bash
git clone --depth 1 https://github.com/hongping-zh/ecocompute-mlcube
cd ecocompute-mlcube
python tools/demo.py
```

`demo` runs the validator over the two shipped example reports and shows the §4.7.5/§4.7.6 re-computation clauses firing on exactly the tampered one — the same re-computation the software paper's *Validation and testing* section describes.

The same package carries `ecocompute validate REPORT` (the Protocol v1.2 verdict ladder) and `ecocompute doctor` (or `python tools/doctor.py` in a checkout) — the plain-language prerequisite check before a real measurement. It tells you exactly why a measurement cannot run yet, with fixable messages ("NVML bindings not installed — `pip install nvidia-ml-py`", "MIG is enabled — samples are per MIG instance, not comparable with whole-GPU runs").

Ready to measure on your own GPU? [3-command quickstart](#quick-start--3-commands) · [free Colab T4](https://colab.research.google.com/github/hongping-zh/quant-energy/blob/main/notebooks/ecocompute-measure.ipynb) (directional only — free-T4 runs record `cooldown_converged: false`, see the note above).

---

## What is this?

A **supplemental energy-methodology container** for LLM inference. It measures the *energy* of one configuration — `(GPU × model × precision × batch)` — with direct on-device **NVML** power sampling, and writes an `energy.json` report whose fields align with **MLCommons-style inference energy reporting**.

**This is not a certified benchmark.** It's a reproducible measurement tool that packages the same inputs as the EcoCompute [`/v1/estimate`](https://quantenergy.tech) API as a portable [MLCube](https://mlcommons.org/en/mlcube/)-compatible container.

Every report the CLI emits is machine-checked against the EcoCompute Protocol v1.2 (archived on Zenodo, DOI `10.5281/zenodo.25410365`) (`tools/validate.py`, verdict ladder: `schema-valid` → `protocol-conformant` → `dataset-eligible`; the validator's core profile keeps the compatibility name `v1.1-core` and checks every Protocol v1.1 MUST plus the Protocol v1.2 additions — see [REVIEWING.md](REVIEWING.md#profile-names-versus-version-numbers)). Since [#29](https://github.com/hongping-zh/ecocompute-mlcube/issues/29) the container's own measured reports reach `protocol-conformant` — the validator's rules and the tool's output are in lockstep. Protocol conformance is reserved for measured reports: `results.basis: "measured"` and `measurement_source: "direct-nvml"` require each other, and the 4.2 / 4.7.7 arithmetic checks stay on whenever their fields are present, regardless of the declared `basis`. That lockstep is an author self-test, not an independent verification — the same validator, by the same author, checks our reports and yours; an independently implemented checker is the follow-up that would tell them apart (see [TECHNICAL.md](TECHNICAL.md), "Certificates, not proofs"). A reusable [GitHub Action](.github/actions/validate-report/action.yml) wraps the same check for replication repos: three lines in your workflow validate `energy.json`, no Docker and no GPU required.

The differential method in one picture: [interactive isometric diagram](https://quantenergy.tech/bench/) — two measurement arms and a chart recorder plotting live power (self-contained page, works offline).

---

## Quick start — 3 commands

```bash
# 1. Download the script from a tag-pinned, checksummed release
curl -fsSLO https://github.com/hongping-zh/ecocompute-mlcube/releases/download/schema-1.4-r14/quickstart.sh
curl -fsSLO https://github.com/hongping-zh/ecocompute-mlcube/releases/download/schema-1.4-r14/SHA256SUMS

# 2. Verify checksum
sha256sum -c SHA256SUMS

# 3. Run (auto-detects Docker vs native)
bash quickstart.sh
```

**What you get:**
- `ecocompute-out/energy.json` — your measurement (NVML energy, throughput, perplexity)
- A link to overlay your point on the published crossover curve at [quantenergy.tech](https://quantenergy.tech/?tab=run)
- Supply-chain guarantees: script pinned to the release tag and checksum-verified (re-uploads of a release asset are recorded in the release notes; same-release `SHA256SUMS` detects transfer damage, not a publisher replacing both files), non-root container, image pinned by digest; SBOM release asset (a CycloneDX `sbom.cdx.json` ships with r3, r6–r14 and the archival `v1.0.0`; r1, r2, r4 and r5 did not — regenerate per release, see CONTRIBUTING)

**Pin matrix:** native hosts whose torch/CUDA build cannot load the reference bitsandbytes get a documented tier from [`pin_matrix.json`](pin_matrix.json) — torch 2.7.x + CUDA 12.6 uses bitsandbytes 0.46.0 ([`requirements-cu126.txt`](requirements-cu126.txt)); it is not the image reference stack and reports still flag `software.differs_from_reference_pins`.

**Measurement window (2026-12-17):** the released `schema-1.4-r14` image and quickstart assets measure decode-only — the prompt is tiled or truncated to `context_length` (2048 tokens) and prefilled once per arm before the power sampler starts, then each measured iteration decodes 256 tokens from the cached KV prefix. The r13 image and quickstart assets also measure decode-only, but their decode loop is off by one token and their reports predate the Protocol v1.2 fields below; r12 and earlier container/quickstart assets still re-prefill every iteration, and the v1.1.0 anchors are legacy generation-window runs. No legacy class is directly comparable with a 2048-token decode-only run, so decode-only submissions are a separate class until reference curves are refreshed (see [TECHNICAL.md](TECHNICAL.md), "Context length and measurement-window comparability").

**Machine-readable window class (Protocol v1.2, schema 1.4):** every measured report produced by the `schema-1.4-r14` release and current `main` declares `measurement.window_class` as `decode-only` or `legacy-generation-window`, and `tools/validate.py` requires the field for a measured report — a missing class fails closed, and the free-text `window_note` cannot classify a report. The release and current `main` also write top-level `protocol_version: "ecocompute-protocol/1.2"`, and the validator requires a measured `decode-only` report to declare `ecocompute-protocol/1.2` or later (Protocol v1.2 §4.4.5); legacy v1.1 reports may omit the field. The no-GPU reference path writes `legacy-generation-window` and says so in `measurement.window_note`; `tools/check_regression.py` grades only `legacy-generation-window` reports against the published curves and skips any other report (decode-only, or one that does not declare the class) with exit code 2. The r13 image and quickstart assets predate these fields: they measure decode-only and state it in `window_note` only, so under the current validator their reports fail Protocol v1.2 §4.4.4 — schema-valid at best, never protocol-conformant — until rerun with the `schema-1.4-r14` release or current `main`. The normative text is the [Protocol v1.2 site edition](https://quantenergy.tech/spec/ecocompute-protocol-v1.2.html) (the archived Protocol v1.1 remains the historical reference for legacy generation-window reports).

**Release pin note (r13):** the published r13 tag tree (`98c0ae0`) still carries the r12 image digest and `main` as quickstart's native-checkout default; follow-up commit `ff45355` pinned the r13 digest and supplied the uploaded `quickstart.sh` / `run-v7/run.sh` assets (their native fallback default also remained `main`). The published tag is not moved. Current `main` defaults `ECOCOMPUTE_REF` to `schema-1.4-r14`, and the `schema-1.4-r14` tag tree carries the same pins as `main`. The `schema-1.4-r14` image digest was CI-built from release commit `eb59786` and pinned in the tagged follow-up commit; a tag-triggered build from that commit is a distinct manifest with identical runtime code, schema and validator. `tools/check_release_pins.py` records the r13 tag tree as a documented historical exception and verifies every later tag against its pins, and `CONTRIBUTING.md` requires future tags to match their pins before assets are published.

**Exit codes — a measurement is distinguishable from a fallback:** `0` measured (or `--dry_run`), `3` measured but an arm failed (e.g. the FP16 baseline did not fit — the report stands and discloses it as `results.fp16_baseline_error`), `4` no on-device measurement (the report is built from published reference values; pass `--dry_run` to request that deliberately), `5` the written report failed schema validation.

**Time:** ~57 minutes first run (image and model downloads), several minutes on repeat runs with warm caches — two measured arms, each preceded by an enforced cooldown of up to 240 s (no downloads).

No GPU handy? Start with the [30-second CPU demo](#30-second-demo--no-gpu).

👉 **[Full quickstart guide →](QUICKSTART.md)**

### Batch > 1 (Offline scenario)

The default run is batch 1 (SingleStream). For Offline runs, pass `--batch_size 32` to the entrypoint, or set `ECOCOMPUTE_BATCH_SIZE=32` for `quickstart.sh` (the current release asset supports it; the r11 asset predates that variable), or swap in the ready-made parameter set:

```bash
# quickstart.sh from a checkout of this repository
ECOCOMPUTE_BATCH_SIZE=32 bash quickstart.sh

# or the entrypoint directly (native checkout)
python3 entrypoint.py energy_estimate --model Qwen/Qwen2.5-3B-Instruct --params_b 3 \
  --precision NF4 --batch_size 32 --gpu_arch auto --output_dir ./ecocompute-out

# or the container directly (pinned image)
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -v "$PWD/ecocompute-out:/workspace/outputs" \
  -v "$HOME/.cache/ecocompute-hf:/workspace/models/.hf" \
  -e HOME=/workspace/models/.hf -e HF_HOME=/workspace/models/.hf \
  ghcr.io/hongping-zh/ecocompute-mlcube@sha256:04667168955463e3e0d6cb078c741e1e6956c8f0c258326fc9581b3b45d6529e \
  energy_estimate --model Qwen/Qwen2.5-3B-Instruct --params_b 3 \
  --precision NF4 --batch_size 32 --output_dir /workspace/outputs

# or a ready-made parameter file (native checkout)
python3 entrypoint.py run --parameters_file workspace/parameters/bert_bs32.yaml \
  --output_dir ./ecocompute-out
```

Two things change in `energy.json`: `scenario` becomes `Offline`, and the report gains a `tokens_per_run_note` — `tokens_per_run` counts **per sequence**, so each decode iteration generates `tokens_per_run × batch_size` tokens in total (`tokens_generated` records that total; `energy_per_token_mj` is amortized over it).

**Protocol status (deliberate):** batch sizes other than 1 are a protocol §4.8 MAY, labelled separately. `tools/validate.py --profile v1.1-core` will flag `batch_size != 1` (§3.1) — an Offline report can be schema-valid and honest, but it does not qualify for the v1.1-core profile. That is by design, not a gap: the core profile is the comparability floor, Offline runs are supplemental. `v1.1-core` is the validator's core-profile name, not a protocol version: under Protocol v1.2 it checks every v1.1 core MUST plus the v1.2 window-class and `protocol_version` rules (see [REVIEWING.md](REVIEWING.md#profile-names-versus-version-numbers)).

---

## Why this matters

### The problem
Most "green AI" claims rest on throughput or memory savings, not energy. A quantization that halves joules but wrecks model quality isn't a win — but without measuring both, you can't tell.

### What we found
- **NF4 crossover is hardware-dependent**: saves energy at 7B on Ada, costs energy at 3B on Blackwell (with bitsandbytes 0.45). On Blackwell the source matters: **fitted ≈4.8B (old stack, bitsandbytes 0.45 — those anchors are superseded as current-stack evidence) vs raw ≈1.8B (bitsandbytes 0.50.2 re-test, not fitted into the curve)** — even the library version moves the crossing.
- **INT8 often costs energy**: +55% to +256% on consumer GPUs, with negligible perplexity damage. The problem is speed, not accuracy.
- **FP8 is two different failures**: weight-only degrades with size (+187% to +816%), dynamic-activation degrades the other way (+323% to +83%). Saying "FP8 energy" without naming the code path is meaningless.

### What you can do
1. **Run your own measurement** — 3 commands, any NVIDIA GPU
2. **Compare with published data** — overlay your point on the crossover curve
3. **Submit your replication** — agree or disagree, publish at [quantenergy.tech/replications](https://quantenergy.tech/replications/#submit)

---

## Who uses this?

- **Researchers** validating energy claims before deployment
- **MLOps teams** comparing quantization strategies on their hardware
- **Sustainability auditors** checking "green AI" marketing against measurements
- **Contributors** extending the dataset with community runs on hardware we don't own (external observations)

**Real-world example:** A contributor ran TinyLlama-1.1B NF4 on an RTX 3050 Ti Laptop. The perplexity matched our RTX 4090 measurement to four decimals; the energy number did not — and that contrast is the reason this project exists. → [Submission](https://github.com/hongping-zh/ecocompute-mlcube/issues/15)

Listed in the Green Software Foundation's [awesome-green-software](https://github.com/Green-Software-Foundation/awesome-green-software) catalog (AI — Energy).

---

## Want the decision, not the measurement?

Ask **Watt** — a WorkBuddy expert built on the same measured dataset this container produces. Give it a GPU, a model size and an accuracy target, and it answers whether NF4/INT8 will raise or lower your inference energy, with a provenance label (`measured` / `interpolated` / `estimated`), a confidence rating and the boundary conditions. It says "no data" rather than guessing.

→ **[Ask Watt in WorkBuddy](https://quantenergy.tech/watt/)**

---

## Documentation

| Document | What's in it |
|---|---|
| **[QUICKSTART.md](QUICKSTART.md)** | Complete setup guide, Docker vs native, AutoDL/vast.ai, common overrides, running from source |
| **[REVIEWING.md](REVIEWING.md)** | No-GPU review and audit path for reviewers: 366 CPU tests, reference validator outputs, CPU image + MLCube contract, what cannot be verified without a GPU |
| **[TECHNICAL.md](TECHNICAL.md)** | JSON schema, validation, protocol conformance, backend contribution guide, reproducible builds |
| **[docs/backends.md](docs/backends.md)** | How to add llama.cpp, vLLM, or TensorRT-LLM as inference engines (interface defined; only the CI fake engine is wired today) |
| **[CONTRIBUTING.md](CONTRIBUTING.md)** | Ways to contribute (replications, bugs, code, protocol/dataset), development setup, PR process, and the three-tier authorship policy |
| **[GPU 能耗测量入门 (Tutorials, 中文) →](https://cloud.tencent.com/developer/column/109571)** | Hands-on article series: from reading watts to a reproducible measurement protocol — continuously updated |

---

## Provenance

- **Tool**: https://quantenergy.tech
- **Paper** (SSRN #6854700): *Weight-Only Quantization Does Not Always Save Energy…* (preprint)
- **Software paper (JOSS submission)**: [paper.md](paper.md), bibliography [paper.bib](paper.bib); citation metadata in [CITATION.cff](CITATION.cff)
- **Version names**: software release `v1.0.0` ↔ tag `schema-1.4-r14` (same runtime: container code, schema and validator hashes, pinned image digest) · report schema `ecocompute-energy/1.4` · Protocol v1.2 (`ecocompute-protocol/1.2`; DOI `10.5281/zenodo.25410365`, concept `10.5281/zenodo.25410364`, archived 2026-12-19) · validator profile `v1.1-core` (compatibility name of the core conformance profile)
- **Software (this repo) DOI**: concept DOI `10.5281/zenodo.23974825` always resolves to the latest version; version `v1.0.0` (the archival release of the `schema-1.4-r14` runtime) is `10.5281/zenodo.25402564`; the `schema-1.4-r14` version record is `10.5281/zenodo.25322789` (earlier: r7, `10.5281/zenodo.24707137`)
- **Protocol v1.2 DOI**: `10.5281/zenodo.25410365` (concept `10.5281/zenodo.25410364`; archived 2026-12-19) — the normative specification implemented by this container
- **Main dataset (concept) DOI**: `10.5281/zenodo.19647289` (always resolves to the latest version — currently v1.2.0)
- **Dataset v1.2.0 (current)**: `10.5281/zenodo.24709376` (measurement-basis labels, per-run records and table/figure scripts)
- **Dataset v1.1.0 (previous version)**: `10.5281/zenodo.19647290` (source of no-GPU reference values)
- **L0 records deposit**: `10.5281/zenodo.24709161` (version `10.5281/zenodo.24709162`) — the full retro-fitted L0 record set and its source-trace manifest live in the deposit; this repo keeps only the illustrative example pair (`examples/accepted-trace/` vs `examples/rejected-tampered-trace/`)
- **RTX 4090 (Ada) deep dive DOI**: `10.5281/zenodo.22037483` (three sessions; the 2026-08-19 one pairs energy with perplexity)
- **RTX 5090 (Blackwell) deep dive DOI**: `10.5281/zenodo.22855133` (four precisions, cross-restart repeatability)
- **Code**: https://github.com/hongping-zh/ecocompute-mlcube (this repository)
- **Schema lineage**: the energy-report schema was shaped through public engagement with the MLCommons community on standardizing inference energy metrics ([MLPerf Inference #2558](https://github.com/mlcommons/inference/issues/2558)) — the phase-recording (`measurement.window`) and thermal-state fields in schema 1.3 came out of that exchange. The 1.3-r7 L0 verifiability fields on power-trace sidecars (`sha256`/`bytes`/`sample_window`/`integral`) shipped with the r6 release; the 1.3-r7 tag adds Q4_0 precision and the §4.7.5 co-location gate. The dedicated sampler's own CSV re-derives the reported energy exactly, after the documented `%.3f` timestamp rounding (the whole-run stream reproduces its window only up to sampling-phase noise, ~2%) — see [TECHNICAL.md](TECHNICAL.md) and the runnable pair in `examples/accepted-trace/` vs `examples/rejected-tampered-trace/`. The 1.4-r12 release makes the schema version bump formal (`ecocompute-energy/1.4`: `sample_rate_hz` is a fractional number; 1.3 reports stay valid) and tightens verification: a measured report with a `power_trace` block must carry a full-L0 `measure_window` sidecar per arm (relabelling `stream` to `whole_run` or dropping an L0 field is schema-valid at best), `dataset-eligible` recomputes each sidecar's sha256 and byte count on disk and requires those L0 targets, and the validator grades power/throughput consistency, thermal-peak sanity, `engine.model_format` against the precision label, and the `quality` block. The r13 release keeps schema 1.4 unchanged and moves the published image and quickstart to the decode-only measurement window, with the strict 10 Hz achieved-rate check and the parity-tested stdlib schema checker — see [CHANGELOG.md](CHANGELOG.md). On current `main` after r13, schema 1.4 adds the optional but validator-required `measurement.window_class` field (`decode-only` / `legacy-generation-window`), the estimator reports the class, and `tools/check_regression.py` refuses to compare across classes. The `schema-1.4-r14` release carries this Protocol v1.2 change and is archived on Zenodo (`10.5281/zenodo.25322789`); the archival `v1.0.0` release has the same runtime and is the version cited by the JOSS submission.

---

## Acknowledgments

- **@gkgo** — first community replication submission (external observation, 2026-08): TinyLlama-1.1B NF4 on RTX 3050 Ti Laptop. [Submission →](https://github.com/hongping-zh/ecocompute-mlcube/issues/15)
- **@OliverYanghoo** — first Volta-generation community runs (external observations, 2026-11): three measurements on Tesla V100S-PCIE-32GB — TinyLlama-1.1B ([#42](https://github.com/hongping-zh/ecocompute-mlcube/issues/42)), Qwen2.5-3B ([#43](https://github.com/hongping-zh/ecocompute-mlcube/issues/43)), Qwen2.5-7B ([#44](https://github.com/hongping-zh/ecocompute-mlcube/issues/44)) — plus the V100S card-name regex bug report behind the `gpu_arch auto` fix. The reports are schema 1.3, legacy generation-window; re-graded by the current `schema-1.4-r14` validator they are `schema-valid` with one Protocol v1.2 gap — `measurement.window_class` (§4.4.4), a field schema 1.3 did not have — so they are not `protocol-conformant` under the current validator. Acknowledgment-only listing, at his request.
- **@bochencs** — first decode-only-layer replication and first community runs on an NVIDIA A800-SXM4-80GB (community observations contributed 2026-12, archived in the separate external layer): three `protocol-conformant`, `dataset-eligible` `schema-1.4-r14` trials of Qwen2.5-3B NF4 vs FP16 in the decode-only window (`ecocompute-protocol/1.2`), paired −12.6 / −14.2 / −12.0% (mean −12.9%, SD 1.15 pp); native `torch2.7-cu126` tier with bitsandbytes 0.46.0 against the reference pin 0.43.3 (`matches_reference_pins: false`, disclosed), full bundle with power-trace sidecars archived under [quant-energy/data/replications](https://github.com/hongping-zh/quant-energy/tree/main/data/replications/2026-12-18-bochencs-a800-qwen25-3b-nf4-r14), plus the diagnosis of the CUDA-context idle-reference caveat (§4.6.2). Author on the JOSS paper (Bo Chen, The University of Hong Kong), at their choice. [Submission →](https://github.com/hongping-zh/ecocompute-mlcube/issues/52#issuecomment-7838556412)
- **@amarjithkumar2007-wq** — AMD GPU (ROCm) detection and fallback (PR #20); context_length applied in measurement path (PR #22); mock-tested ROCm power/temperature telemetry sampler (PR #31); end-to-end verification of the free Colab T4 notebook path ([#50](https://github.com/hongping-zh/ecocompute-mlcube/issues/50): three runs on a free T4) and the CUDA-context idle measurement (~9.5 W → ~27 W once the context exists) that drove the notebook's context-active idle reference (`site-2026-12-19`, `site-2026-12-19b`) — now co-author on the container's software record.
- **@yesheng-oss** — backend contribution guide (PR #21): documents how to add llama.cpp, vLLM, or TensorRT-LLM.

**How contributions are recognized**: three tiers — acknowledgment (the default), dataset contributor, author — and the authorship thresholds (two PRs of substance, or one protocol-conformant data submission accepted into the dataset) are defined in the [authorship policy](CONTRIBUTING.md#authorship-policy). Meeting a threshold makes you eligible, not listed: which tier you occupy is always the contributor's choice.

---

## Part of the EcoCompute ecosystem

- **[ecocompute-mlcube](https://github.com/hongping-zh/ecocompute-mlcube)** — Measure energy on YOUR GPU *(this repo)*
- **[quant-energy](https://github.com/hongping-zh/quant-energy)** — Interactive curves + API (deploys [quantenergy.tech](https://quantenergy.tech))
- **[ecocompute-ai](https://github.com/hongping-zh/ecocompute-ai)** — RTX 5090 benchmark suite
- **[ecocompute-action](https://github.com/hongping-zh/hongping-zh-ecocompute-action)** — CI audit for LLM energy waste

→ **[quantenergy.tech](https://quantenergy.tech)** for the full dataset

---

## Citation

If you use EcoCompute in your work, cite the software ([CITATION.cff](CITATION.cff)) and the dataset you compare against:

```bibtex
@software{zhang2026ecocompute,
  author  = {Zhang, Hongping and Sah, Amarjith},
  title   = {EcoCompute MLCube: a reproducible energy-measurement container for quantized LLM inference},
  version = {1.0.0},
  year    = {2026},
  doi     = {10.5281/zenodo.25402564},
  url     = {https://github.com/hongping-zh/ecocompute-mlcube}
}
```

Dataset: *EcoCompute Benchmark Dataset v1.2.0*, DOI `10.5281/zenodo.24709376` · Protocol: *EcoCompute Protocol v1.2*, DOI `10.5281/zenodo.25410365`. More records in [Provenance](#provenance).

## License

The software in this repository is licensed under the [Apache License 2.0](LICENSE) © 2026 Hongping Zhang — see [`NOTICE`](NOTICE). The EcoCompute datasets are licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): the main dataset (v1.2.0, DOI `10.5281/zenodo.24709376`) and the decode-only layer (v1.0.0, DOI `10.5281/zenodo.25403148`).

---

## Trademarks

MLCOMMONS, MLPERF, and MLCUBE are trademarks of **MLCommons Association**. This project references them **nominatively** only, to describe the energy-reporting methodology and the container format; it does **not** indicate any MLCommons endorsement, certification, or a certified benchmark result.

