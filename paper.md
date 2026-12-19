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
date: 19 December 2026
bibliography: paper.bib
---

# Summary

EcoCompute MLCube is an open-source measurement harness, packaged as an MLCube [@mlcube] container, that measures the energy cost of one large language model (LLM) inference configuration — a GPU, a model, a numerical precision and a batch size — on the user's own hardware, and writes a schema-validated `energy.json` report [@ecocompute_mlcube]. It samples GPU power through the NVIDIA Management Library (NVML) [@nvidia_nvml] at an achieved rate of at least 10 Hz and integrates energy over a declared measurement window.

Three design ideas distinguish it. First, a two-arm differential protocol: the requested precision (NF4, INT8 or FP16) and a same-session FP16 baseline run in randomized or counterbalanced order, each preceded by warm-up and an enforced cooldown, recording software stack and thermal state. Second, machine-readable measurement windows: the default Protocol v1.2 window class is `decode-only` — the prompt is prefilled once outside the sampler, then ten iterations of 256-token greedy decoding are measured — and a measured report must declare its window class and protocol version [@ecocompute_protocol_v12]. Third, L0 verifiability: a measured report can carry a raw power-trace sidecar (CSV samples with SHA-256 digest, byte count, window indices and integration rule) that the bundled validator re-hashes and re-integrates by the trapezoid rule against the reported headline energy. A report without consistent anchors is schema-valid at best, never protocol-conformant.

It also ships the executable form of the EcoCompute Protocol [@ecocompute_protocol]: a versioned JSON Schema (`ecocompute-energy/1.4`), a semantic validator with three verdicts (`schema-valid`, `protocol-conformant`, `dataset-eligible`), a release-pin checker, and a no-GPU reference path that never fabricates a measurement.

# Statement of need

Low-precision formats such as 8-bit integers [@dettmers2022bitsandbytes] and 4-bit NormalFloat (NF4) [@dettmers2023qlora] are routine ways to fit and serve LLMs. Energy claims for quantization ("half the memory, so less energy") are nevertheless rarely measured directly. Energy per generated token is not determined by throughput or memory: it moves with GPU generation, model size, kernel implementation and library version, and the "green AI" literature has long argued for systematic energy reporting [@strubell2019energy; @schwartz2020green; @patterson2021carbon; @henderson2020towards].

A practitioner asking whether quantizing a model saves energy on a given card needs an instrument: a scriptable procedure that controls the confounders of a single-GPU comparison (thermal drift, arm ordering, warm-up, loaded packages), states which slice of inference (prefill or decode) it measured, and emits evidence others can re-check. EcoCompute MLCube is that instrument. Its users are researchers checking a claim before adopting it, engineers comparing precisions on their own hardware, auditors wanting re-computable evidence, and external contributors replicating runs on hardware the maintainers do not own.

# State of the field

System-level trackers such as CodeCarbon [@codecarbon] and the experiment-impact-tracker [@henderson2020towards] estimate the footprint of a process or cluster, not the differential energy of a precision change on one GPU. MLPerf Inference [@reddi2020mlperf] standardizes throughput and latency, and MLPerf Power [@tschand2025mlperfpower] adds audited energy efficiency, but both centre on benchmark tasks and formal submission review. ML.ENERGY [@chung2025mlenergy] and studies such as [@samsi2023from] measure serving energy but ship no report contract binding a published number to a raw trace, nor a validator separating schema validity, protocol conformance and dataset eligibility. A quantization-specific differential mode would not fill that gap: a single-command, digest-pinned container whose output is auditable clause by clause, with a validated path for outside replications. EcoCompute builds on the MLCube contract [@mlcube] and MLCommons-style energy-reporting fields, with schema lineage from the MLCommons Inference energy-metrics discussion [@mlcommons_inference_2558].

# Software design

**Packaging.** `mlcube.yaml` declares a single MLCube [@mlcube] task, `energy_estimate`, with one file input (`parameters_file`) and one directory output; `Dockerfile.cpu` and `mlcube.cpu.yaml` provide a GPU-less build for verifying the MLCube contract. The production image (CUDA 13.0.3, Ubuntu 24.04, Python 3.12) is pinned by digest, runs as a non-root user, installs from an exact lock (torch 2.13.0, transformers 4.57.6, bitsandbytes 0.43.3) and ships a CycloneDX SBOM. Native hosts select a compatibility tier from `pin_matrix.json` (e.g. torch 2.7.x with CUDA 12.6 and bitsandbytes 0.46.0); reports from such stacks set `software.differs_from_reference_pins`.

**Measurement and honest fallback.** One invocation loads the model through transformers [@wolf2020transformers] with bitsandbytes kernels, warms up, and runs both arms. In the default `decode-only` window the prompt is tiled or truncated to `context_length` (2048 tokens) and prefilled once per arm before sampling; the sampler paces above the 10 Hz floor and declares the achieved rate. The report records throughput, thermal state (including whether the cooldown converged), a perplexity `quality` block, package versions and provenance (image reference and code commit). A `power_trace` CSV can be written for the whole run and, for the measurement window, as a full-L0 record (`sha256`, `bytes`, `sample_window`, `integral`, rule `trapezoid-csv-v1`), with timestamps quantized at capture so file and headline agree. Without NVML, on `--dry_run`, or on an AMD/ROCm device (detected and reported as unavailable), it never fabricates a measurement: it writes a report labelled `interpolated` from published dataset values and exits 4. Exit 3 means a measured report was written but one arm failed (disclosed in the report); 5 means its own schema check failed.

**Schema and validator.** The JSON Schema checks structure only; `tools/validate.py` encodes the protocol MUSTs as executable checks: `basis: measured` if and only if `measurement_source: direct-nvml`; a quantized measured report must carry a same-session FP16 baseline; greedy decoding, warm-up, arm order, thermal block and software versions must be recorded; a measured report must declare `measurement.window_class`, and a `decode-only` report must declare `protocol_version` `ecocompute-protocol/1.2` or later; the L0 clauses recompute a sidecar's digest, byte count, sample count and integral against the declared values. The validator offers two profiles: `v1.1-core` (a compatibility name), checking every Protocol v1.1 MUST plus the Protocol v1.2 additions, and `dataset-eligible`, adding dataset-side requirements and re-hashing sidecars on disk.

**Version naming.** Four identifiers coexist: the report format (`schema_version: ecocompute-energy/1.4`); the protocol (`ecocompute-protocol/1.2`, archived on Zenodo [@ecocompute_protocol_v12]; v1.1 [@ecocompute_protocol] remains the historical citation for legacy generation-window reports); the release, where archived `v1.0.0` [@ecocompute_mlcube] shares the runtime — container code, schema and validator hashes, pinned image digest — of tag `schema-1.4-r14`; and the validator's `v1.1-core` profile name. This paper cites `v1.0.0` (DOI `10.5281/zenodo.25402564`).

**Extensibility and community loop.** `docs/backends.md` defines an engine-adapter interface for llama.cpp, vLLM or TensorRT-LLM. AMD/ROCm detection and a mock-tested telemetry sampler are included, not yet wired into measurement pending real-hardware validation. The contribution loop is run, validate, submit, archive; a reusable GitHub Action runs the validator in a contributor's CI with no Docker and no GPU.

# Validation and testing

The repository ships 366 automated tests (pytest, CPU-only) that drive the real `energy_estimate` command line, assert no-GPU honesty, exercise the validator's MUST rules, compare the built-in standard-library schema checker against `jsonschema` on fixtures and keyword mutants, and check packaging invariants (pin agreement across scripts and docs, bash portability, CRLF guards, SHA-pinned CI actions). CI runs the suite, linters and the release-pin checker, builds `Dockerfile.cpu` (its report is schema-valid, not measured, and exits 4), and drives the container through the official `mlcube` CLI to test parameter-file mounting with a sentinel input and a counter-proof.

L0 verifiability is demonstrated by a runnable pair. `python tools/demo.py` validates an intact example report against a copy with one watt value changed in its sidecar CSV: the intact report passes the digest and integral clauses silently; the tampered one gains two violations — a SHA-256 mismatch and a re-integrated energy of 1749.855 J against a declared 1724.855 J. Container-measured reports reach `protocol-conformant`, and the companion dataset [@ecocompute_dataset] holds 360+ measured configurations across four GPU architectures, including seven external observations from three contributors (RTX 3050 Ti Laptop, Tesla V100S, NVIDIA A800-SXM4-80GB); the A800 Qwen2.5-3B replication comprises three `dataset-eligible` `decode-only` trials. These replications demonstrate portability, not a research claim.

The validator is written by the same author as the container, so conformance is an author self-test, not independent verification; schema and validator are small enough for an independent implementation. L0 evidence makes tampering evident but cannot prove a trace was not wholly fabricated (no hardware attestation). Decode-only and legacy generation-window reports are separate comparability classes that the validator and regression tool refuse to pool. Power covers what NVML exposes for the GPU, not host CPU, DRAM or power-supply losses.

# Research impact statement

EcoCompute MLCube is the measurement tool behind the EcoCompute dataset [@ecocompute_dataset] (dataset v1.1.0 values are reflected in the [Hugging Face Optimum documentation](https://huggingface.co/docs/optimum/concept_guides/quantization)). Its schema lineage follows the public MLCommons energy-metrics discussion [@mlcommons_inference_2558], and the project is listed in the Green Software Foundation's [awesome-green-software catalogue](https://github.com/Green-Software-Foundation/awesome-green-software). Earlier measurement records were analysed in an author preprint [@zhang2026ssrn] — a user of the instrument, not its purpose: the software exists so independent groups can reproduce or refute such numbers on their own hardware.

# Author contributions

After the corresponding author, authors are listed alphabetically. **Hongping Zhang** (corresponding author): conceptualization, methodology, software (container, schema, validator, tooling), validation, writing — original draft, release management. **Bo Chen**: independent validation — external `decode-only` replication on an NVIDIA A800-SXM4-80GB (three `dataset-eligible` trials), diagnosis of the CUDA-context idle-reference caveat in the thermal protocol, review and editing. **Amarjith Sah**: software — AMD/ROCm detection and fallback, context-length handling in the measurement path, mock-tested ROCm telemetry sampler (not yet wired), review and editing.

# AI usage disclosure

Amarjith Sah used generative-AI assistants (Claude and an AI assistant) to draft code, tests and pull-request text for their contributions; the output was checked against the project's mock-based test suite and by running the tests. All AMD-side validation of that work remains mock-only pending real-device validation.

> **Draft note — remove before submission.** JOSS requires one AI-usage disclosure covering all authors. Add Hongping Zhang's and Bo Chen's statements here: tools, models and versions used (if any), where they were used, and how the output was checked — or "no generative-AI tools were used".

# Acknowledgements

We thank `@gkgo` (first community replication, TinyLlama-1.1B NF4 on an RTX 3050 Ti Laptop), `@OliverYanghoo` (three protocol-conformant Tesla V100S-PCIE-32GB runs and the card-name report behind the `gpu_arch auto` fix; acknowledged at their request), and `@yesheng-oss` (backend contribution guide). This work received no external funding. The authors declare no competing interests.

# References
