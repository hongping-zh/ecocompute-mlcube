---
title: 'EcoCompute MLCube: a reproducible energy-measurement container for quantized LLM inference'
tags:
  - Python
  - energy efficiency
  - quantization
  - large language models
  - GPU profiling
  - reproducibility
  - benchmarking
authors:
  - name: Hongping Zhang
    orcid: 0009-0000-2529-4613
    affiliation: 1
    corresponding: true
  - name: Bo Chen
    affiliation: 2
  - name: Amarjith Sah
    orcid: 0009-0004-8059-7245
    affiliation: 3
affiliations:
  - name: Independent Researcher, Changsha, Hunan, China
    index: 1
  - name: The University of Hong Kong, Hong Kong SAR, China
    index: 2
  - name: AVN Institute of Engineering and Technology, Hyderabad, India
    index: 3
date: 26 December 2026
bibliography: paper.bib
---

# Summary

EcoCompute MLCube is an open-source measurement harness, packaged as an MLCube [@mlcube] container, that measures the energy cost of one large language model (LLM) inference configuration — a GPU, a model, a numerical precision and a batch size — on the user's own hardware, and writes a schema-validated `energy.json` report [@ecocompute_mlcube]. It samples GPU power through the NVIDIA Management Library (NVML) [@nvidia_nvml] on a deadline-paced schedule with headroom above the protocol's 10 Hz floor, records the achieved rate, and integrates energy over a declared measurement window.

Three design ideas distinguish it. First, a two-arm differential protocol: the requested precision and a same-session FP16 baseline run in randomized or counterbalanced order, each preceded by warm-up and an enforced cooldown, recording software stack and thermal state. Second, machine-readable measurement windows: the default Protocol v1.2 window class is `decode-only` — the prompt is prefilled once outside the sampler, then ten iterations of 256-token greedy decoding are measured — and every measured report must declare its window class and protocol version [@ecocompute_protocol_v12]. Third, L0 verifiability: a measured report can carry a raw power-trace sidecar that the bundled validator re-hashes and re-integrates against the reported headline energy; a report without consistent anchors is schema-valid at best, never protocol-conformant.

It also ships the executable form of the EcoCompute Protocol: a versioned JSON Schema, a semantic validator with three verdicts (`schema-valid`, `protocol-conformant`, `dataset-eligible`), a release-pin checker, and a no-GPU reference path that never fabricates a measurement.

# Statement of need

Low-precision formats such as 8-bit integers [@dettmers2022bitsandbytes] and 4-bit NormalFloat (NF4) [@dettmers2023qlora] are routine ways to fit and serve LLMs. Energy claims for quantization ("half the memory, so less energy") are nevertheless rarely measured directly. Energy per generated token is not determined by throughput or memory: it moves with GPU generation, model size, kernel implementation and library version, and the "green AI" literature has long argued for systematic energy reporting [@strubell2019energy; @schwartz2020green; @patterson2021carbon; @henderson2020towards].

A practitioner asking whether quantizing a model saves energy on a given card needs an instrument: a scriptable procedure that controls the confounders of a single-GPU comparison (thermal drift, arm ordering, warm-up, loaded packages), states which slice of inference it measured, and emits evidence others can re-check. Its users range from researchers checking a claim before adopting it to external contributors replicating runs on hardware the maintainers do not own.

# State of the field

System-level trackers such as CodeCarbon [@codecarbon] and the experiment-impact-tracker [@henderson2020towards] estimate the footprint of a process or cluster, not the differential energy of a precision change on one GPU. MLPerf Inference [@reddi2020mlperf] standardizes throughput and latency, and MLPerf Power [@tschand2025mlperfpower] adds audited energy efficiency, but both centre on benchmark tasks and formal submission review. ML.ENERGY [@chung2025mlenergy] and studies such as [@samsi2023from] measure serving energy but ship no report contract binding a published number to a raw trace, nor a validator separating schema validity, protocol conformance and dataset eligibility. EcoCompute builds on the MLCube contract and MLCommons-style energy-reporting fields.

# Software design

**Packaging.** `mlcube.yaml` declares a single MLCube task, `energy_estimate`; `Dockerfile.cpu` provides a GPU-less build for verifying the MLCube contract. The production image (CUDA 13.0.3) is pinned by digest, runs as a non-root user, installs from an exact lock (torch 2.13.0, bitsandbytes 0.43.3) and ships a CycloneDX SBOM. Native hosts select a compatibility tier from `pin_matrix.json`; reports from such stacks set `software.differs_from_reference_pins`.

**Measurement and honest fallback.** One invocation loads the model through transformers [@wolf2020transformers] with bitsandbytes kernels, warms up, and runs both arms. In the default `decode-only` window the prompt is prefilled once per arm before sampling; the sampler paces at 1.5× the requested rate on an absolute-deadline schedule and declares the achieved rate from its timestamps. The report records throughput, thermal state, a perplexity `quality` block and provenance. Without NVML, on `--dry_run`, or on an AMD/ROCm device (detected and reported as unavailable), it never fabricates a measurement: it writes a report labelled `interpolated` from published dataset values and exits 4. Exit 3 means a measured report was written but one arm failed (disclosed in the report).

**Schema and validator.** The JSON Schema checks structure only; `tools/validate.py` encodes the protocol MUSTs as executable checks: `basis: measured` if and only if `measurement_source: direct-nvml`; a quantized measured report must carry a same-session FP16 baseline; decoding, warm-up, arm order, thermal block and software versions must be recorded; a measured report must declare `measurement.window_class`, and a `decode-only` report must declare `protocol_version` `ecocompute-protocol/1.2` or later; the L0 clauses recompute a sidecar's digest, byte count, sample count and integral. Two profiles are offered: `v1.1-core` (a compatibility name, checking every Protocol v1.1 MUST plus the v1.2 additions) and `dataset-eligible`, which re-hashes sidecars on disk.

**Version naming.** Four identifiers coexist: the report format (`ecocompute-energy/1.4`); the protocol (`ecocompute-protocol/1.2` [@ecocompute_protocol_v12]; v1.1 [@ecocompute_protocol] remains the historical citation for legacy reports); the release, where archived `v1.0.0` [@ecocompute_mlcube] shares the runtime — container, schema and validator hashes, image digest — of tag `schema-1.4-r14`; and the validator's `v1.1-core` profile name.

**Extensibility and community loop.** `docs/backends.md` defines an engine-adapter interface for llama.cpp, vLLM or TensorRT-LLM. AMD/ROCm detection and a mock-tested telemetry sampler are included, not yet wired into measurement pending real-hardware validation. The contribution loop is run, validate, submit, archive; a reusable GitHub Action runs the validator in a contributor's CI with no Docker and no GPU.

# Validation and testing

The repository ships 366 automated tests (pytest, CPU-only) that drive the real `energy_estimate` command line, assert no-GPU honesty, exercise the validator's MUST rules, and check packaging invariants (pin agreement, bash portability, CRLF guards, SHA-pinned CI actions). CI runs the suite, linters and the release-pin checker, and drives the container through the official `mlcube` CLI.

L0 verifiability is demonstrated by a runnable pair: `python tools/demo.py` validates an intact example report against a copy with one watt value changed in its sidecar CSV — the tampered one gains two violations, a SHA-256 mismatch and a re-integrated energy of 1749.855 J against a declared 1724.855 J. Container-measured reports from a healthy run reach `protocol-conformant`. The companion dataset [@ecocompute_dataset] holds 360+ measured configurations across four GPU architectures. Community contributions — seven observations from two external contributors and co-author Bo Chen (RTX 3050 Ti Laptop, Tesla V100S, NVIDIA A800-SXM4-80GB) — form a separate external layer. The A800 Qwen2.5-3B replication, three `dataset-eligible` `decode-only` trials, is archived as the decode-only layer v1.0.0 [@ecocompute_layer]. These replications demonstrate portability, not a research claim.

The validator is written by the same author as the container, so conformance is an author self-test, not independent verification; L0 evidence makes tampering evident but cannot prove a trace was not wholly fabricated. The 10 Hz floor is graded from the timestamps with zero tolerance: a nominal 10 Hz run whose last sample lands 1 ms late achieves 9.998 Hz and is flagged non-conformant; the 1.5× pacing headroom keeps healthy runs above the floor but does not remove this boundary. Decode-only and legacy generation-window reports are separate comparability classes that the validator refuses to pool: the published dataset and reference curves [@ecocompute_dataset] are legacy generation-window runs (prefill inside every measured iteration), while the released container defaults to decode-only (a 2048-token prompt prefilled once per arm, 256 tokens per iteration), so dataset numbers cannot be recomputed with today's container. Every measured report must declare `window_class` (never inferred from prose), and the regression tool skips a decode-only or class-less report (exit 2) rather than score it against the legacy curves; decode-only reference curves must be measured first. Power covers what NVML exposes for the GPU, not host CPU, DRAM or power-supply losses.

# Research impact statement

EcoCompute MLCube is the measurement tool behind the EcoCompute dataset [@ecocompute_dataset] (dataset v1.1.0 values are reflected in the [Hugging Face Optimum documentation](https://huggingface.co/docs/optimum/concept_guides/quantization)). Its schema lineage follows the public MLCommons energy-metrics discussion [@mlcommons_inference_2558], and the project is listed in the Green Software Foundation's [awesome-green-software catalogue](https://github.com/Green-Software-Foundation/awesome-green-software). Earlier measurement records were analysed in an author preprint [@zhang2026ssrn] — a user of the instrument, not its purpose: the software exists so independent groups can reproduce or refute such numbers on their own hardware.

# Author contributions

After the corresponding author, authors are listed alphabetically. **Hongping Zhang** (corresponding author): conceptualization, methodology, software (container, schema, validator, tooling), validation, writing — original draft, release management. **Bo Chen**: independent validation — `decode-only` replication on an NVIDIA A800-SXM4-80GB (three `dataset-eligible` trials), diagnosis of the CUDA-context idle-reference caveat in the thermal protocol, review and editing. **Amarjith Sah**: software — AMD/ROCm detection and fallback, context-length handling in the measurement path, mock-tested ROCm telemetry sampler (not yet wired), review and editing.

# AI usage disclosure

**Hongping Zhang** (corresponding author) used generative-AI tools in five roles, with the full inventory, counts and verification commands archived in the repository (`docs/ai-usage.md`): a software-engineering agent (Devin, Cognition) produced 14 pull requests / 32 commits (July–August 2026; quickstart, preflight checks, regression tool), each manually reviewed and merged, with all merged code paths re-audited before submission; an AI coding assistant (WorkBuddy, Tencent) produced four commits in the December 2026 release window (decode off-by-one fix, window-class warning, release-pin enforcement, a run.sh comment correction), committed under an explicit local `Coding Helper` author identity and verified by the full test suite, CI and release-pin checks before tagging; conversational AI assistants supported design discussions (advisory only — all design decisions and their rationale are recorded in the repository) and first drafts of documentation and manuscript passages, every sentence reviewed and edited by the author; in-editor code completion assisted routine coding — the measurement core (NVML sampling, trapezoidal integration, window definition) was human-designed; machine translation drafted selected manuscript passages, proofread by the author. No energy or performance number in the dataset or the paper originates from AI output.

**Amarjith Sah** used generative-AI assistants (Claude for PRs #20, #22 and #23; Instinct for PR #31) to draft code, tests and pull-request text for his contributions; output was checked with the project's mock-based test suite, and the corresponding author reproduced the mutation checks independently before merging. All AMD-side validation remains mock-only pending real-device validation.

**Bo Chen's statement is pending and will be inserted before submission.**

All responses in the review thread will be written by the authors; AI tools will be used for translation assistance only.

# Acknowledgements

We thank `@gkgo` (first community replication, TinyLlama-1.1B NF4 on an RTX 3050 Ti Laptop), `@OliverYanghoo` (three Tesla V100S-PCIE-32GB legacy generation-window runs and the card-name report behind the `gpu_arch auto` fix; acknowledged at their request), and `@yesheng-oss` (backend contribution guide). This work received no external funding. The authors declare no competing interests.

# References
