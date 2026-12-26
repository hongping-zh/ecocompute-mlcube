# Quick Start Guide

Complete setup instructions for running EcoCompute energy measurements.

---

## Table of Contents

- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Running your first measurement](#running-your-first-measurement)
- [Docker vs native mode](#docker-vs-native-mode)
- [Common configurations](#common-configurations)
- [Running on rented GPUs (AutoDL, vast.ai)](#running-on-rented-gpus)
- [Running from source](#running-from-source)
- [Understanding the output](#understanding-the-output)
- [Comparing with published data](#comparing-with-published-data)
- [Troubleshooting](#troubleshooting)

---

## Prerequisites

**Hardware:**
- NVIDIA GPU with NVML support (Turing, Ampere, Ada, Hopper, Blackwell architectures)
- Minimum 8 GB VRAM for 1.1B models, 24 GB for 7B models

**Software:**
- Docker (recommended) OR Python 3.10+ with CUDA toolkit
- ~10 GB disk space for container image
- ~2 GB for model download (first run only)

**Network:**
- Access to Hugging Face (for model download)
- Access to GitHub Container Registry (for Docker image)
- Optional: access to quantenergy.tech (for curve overlay)

**Free Colab T4?** The [Colab notebook](https://colab.research.google.com/github/hongping-zh/quant-energy/blob/main/notebooks/ecocompute-measure.ipynb) needs no local GPU, but on a free T4 the forced cooldown before the second arm falls short of the protocol’s idle target (the CUDA context alone lifts the idle floor to about 27 W), so its report is written and `schema-valid` with `cooldown_converged: false` — **not protocol-conformant** — and session-to-session throughput varies by roughly 5%; treat the numbers as directional only. Background: [27 watts on an empty T4](https://quantenergy.tech/blog/cooldown-line-27-watts.html) · record [#50](https://github.com/hongping-zh/ecocompute-mlcube/issues/50).

---

## Installation

### Method 1: Quickstart script (recommended)

Download the script from a tag-pinned, checksummed release, verify checksum, then run:

```bash
# Download
curl -fsSLO https://github.com/hongping-zh/ecocompute-mlcube/releases/download/schema-1.4-r14/quickstart.sh
curl -fsSLO https://github.com/hongping-zh/ecocompute-mlcube/releases/download/schema-1.4-r14/SHA256SUMS

# Verify
sha256sum -c SHA256SUMS

# Preview what will happen (no execution)
bash quickstart.sh --dry-run

# Run
bash quickstart.sh
```

**Supply-chain properties:**
- Script and `SHA256SUMS` are release assets pinned by the release tag; the checksum detects transfer damage, and any asset re-upload is recorded in the release notes (the digest hard-coded in the `run.sh` stub is the stronger pin)
- Container image published with digest (no `:latest` drift)
- SBOM (CycloneDX) ships as release asset
- Container runs as non-root user (`ecocompute`)
- `ECOCOMPUTE_READONLY=1` adds `--read-only` + tmpfs `/tmp`

**Release pin note (r13):** the published r13 tag tree (`98c0ae0`) still carries the r12 image digest and `main` as quickstart's default checkout ref; the uploaded r13 `quickstart.sh` / `run-v7/run.sh` assets came from follow-up commit `ff45355`, which pins the r13 image digest. The tag is not moved. Current `main` defaults `ECOCOMPUTE_REF` to `schema-1.4-r14`, and the `schema-1.4-r14` tag tree carries the same pins as `main`; `tools/check_release_pins.py` records r13 as a documented historical exception and checks every later tag against its pins, and future releases must align the tag tree with their pins before assets are published.

### Method 2: Docker directly

```bash
mkdir -p out
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -v "$PWD/out:/workspace/outputs" \
  ghcr.io/hongping-zh/ecocompute-mlcube@sha256:04667168955463e3e0d6cb078c741e1e6956c8f0c258326fc9581b3b45d6529e \
  energy_estimate \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --params_b 1.1 \
  --precision NF4 --gpu_arch auto --output_dir /workspace/outputs --share
```

### Method 3: MLCube CLI

```bash
pip install "pip<24.1"  # mlcube 0.0.9 pins omegaconf==2.1.0, whose metadata pip>=24.1 rejects
pip install "mlcube==0.0.9" "mlcube-docker==0.0.9"
mlcube run --mlcube=. --task=energy_estimate --platform=docker
```

---

## Running your first measurement

The quickstart measures **NF4 and its own FP16 baseline** on TinyLlama-1.1B:

1. Loads the model (~2 GB download, cached for subsequent runs)
2. Runs FP16 baseline: 10 decode iterations after 2 warmups
3. Runs NF4 quantized: same protocol
4. Scores perplexity on fixed text (~10.6k words, vendored in `quality/`)
5. Writes `ecocompute-out/energy.json`
6. Prints a link to overlay your point on the published curve

**What you get:** a schema 1.4 report (the same `ecocompute-energy/1.4` shape every current run writes). Abridged excerpt — trial 1 of the archived A800 Qwen2.5-3B NF4 decode-only replication (DOI `10.5281/zenodo.25403148`); your values depend on your GPU and model:

```json
{
  "schema_version": "ecocompute-energy/1.4",
  "protocol_version": "ecocompute-protocol/1.2",
  "measurement_source": "direct-nvml",
  "measurement": {
    "window_class": "decode-only",
    "tokens_per_run": 256,
    "iterations": 10,
    "warmup": 2
  },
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
    "vs_fp16_energy_pct": -12.6
  },
  "quality": {
    "metric": "perplexity",
    "basis": "measured",
    "value": 5.8006,
    "fp16_value": 4.5473,
    "delta_vs_fp16_pct": 27.561
  }
}
```

**Time:**
- First run: ~57 minutes (downloads dominate: the container image plus the ~2 GB model)
- Repeat runs: several minutes (all cached; two measured arms, each preceded by an enforced cooldown of up to 240 s — the wait ends as soon as the card returns to idle)

**Exit codes:** the report is always written; the exit code tells scripts what it is. `0` measured (or `--dry_run`), `3` measured but an arm failed — e.g. the FP16 baseline OOM'd on a 16 GB card; the primary measurement stands and the report discloses the gap as `results.fp16_baseline_error` (no vs-FP16 is claimed), `4` no on-device measurement (published reference values; pass `--dry_run` if that is what you meant), `5` the written report failed schema validation. A mid-run NVML outage (five consecutive failed reads, ≈0.33 s at the 15 Hz pacing) fails the whole arm rather than reporting a truncated integral as `measured`.

---

## Docker vs native mode

The quickstart script auto-detects which mode to use:

| Mode | When | What it does |
|---|---|---|
| **docker** | Docker daemon responds | Pulls the digest-pinned image (`ghcr.io/…/ecocompute-mlcube@sha256:04667168…`; override with `ECOCOMPUTE_IMAGE`), runs with `--gpus all`; nothing installed on host |
| **native** | No usable Docker (rented GPU instances are themselves containers) | Clones repo, installs into venv, reuses host's CUDA PyTorch; keeps checkout/venv/model cache on data disk |

**Force a mode:**
```bash
ECOCOMPUTE_MODE=docker bash quickstart.sh
ECOCOMPUTE_MODE=native bash quickstart.sh
```

Both paths run the same `entrypoint.py` and fix dependencies from `requirements.txt`; native setup selects a documented tier from `pin_matrix.json` for the host torch/CUDA build (`requirements-cu126.txt` for torch 2.7.x + CUDA 12.6, issue #52) and reports any deviation from the image pins via `software.differs_from_reference_pins`.

---

## Common configurations

### Change model and precision

```bash
ECOCOMPUTE_PRECISION=INT8 \
ECOCOMPUTE_MODEL=Qwen/Qwen2.5-3B ECOCOMPUTE_PARAMS_B=3 \
  bash quickstart.sh
```

### Prefetch prediction from website

```bash
ECOCOMPUTE_PREFETCH=1 bash quickstart.sh
```

Before measuring, asks the site estimator (`/v1/estimate`) for predicted energy delta vs FP16 and prints it, so you can eyeball prediction vs. your measured result. Offline/timeout → silently skipped.

### Skip perplexity probe

```bash
ECOCOMPUTE_QUALITY=0 bash quickstart.sh
```

### Enable power-trace sidecar (schema 1.3)

With the quickstart wrapper:

```bash
ECOCOMPUTE_POWER_TRACE=1 bash quickstart.sh
```

Or call the entrypoint directly:

```bash
python3 entrypoint.py energy_estimate \
    --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --precision NF4 --gpu_arch auto --params_b 1.1 \
    --output_dir workspace/outputs --power_trace --share
```

Records raw NVML samples of the whole run (load, quantization, warmup, generation, quality probe) to `power_trace.csv`. The reported `total_energy_joules` is unchanged; the sidecar lets you re-integrate over a different window post hoc.

---

## Running on rented GPUs

### AutoDL

AutoDL instances are themselves containers and cannot nest Docker. Use native mode:

```bash
# Setup (creates venv, installs deps)
bash autodl/00_setup.sh

# Run measurement
bash quickstart.sh
```

**Python version:** AutoDL's default Python 3.8 is too old. Point `ECO_PYTHON` at a ≥3.10 interpreter:

```bash
rm -rf /root/autodl-tmp/ecocompute/venv
ECO_PYTHON=/root/miniconda3/envs/eco310/bin/python \
  SKIP_DOWNLOAD=1 bash autodl/00_setup.sh
```

**bitsandbytes CUDA mismatch:** If torch is from a newer CUDA line, the pinned bitsandbytes looks for a `libbitsandbytes_cudaXXX.so` it doesn't ship. Setup runs a real 4-bit kernel as preflight check, and on failure upgrades bitsandbytes (one small wheel from the index you're already using). If that doesn't work, it falls back to reinstalling torch from the cu121 index (~2.5 GB).

On torch 2.7.x hosts built for CUDA 12.6, setup selects the documented `torch2.7-cu126` tier from [`pin_matrix.json`](pin_matrix.json) instead of trying the reference bitsandbytes: it installs `requirements-cu126.txt` (bitsandbytes 0.46.0, all other non-torch pins equal to the reference). Any upgrade still leaves the published pins, so the report carries `software.differs_from_reference_pins` and `vs_fp16` is not directly comparable with image runs. It is also not the **fit stack**: the published ada curve was fit on bitsandbytes 0.45.5, this image pins 0.43.3, the cu126 tier pins 0.46.0, and other upgraded hosts can land on anything ≥0.45. The overlay page and `tools/check_regression.py` therefore compare any non-fit stack for **direction only** (quantized cheaper vs costlier), not magnitude.

**The downgrade can come back silently.** Any later `pip install -r requirements.lock.txt` (or dependency resolution that touches bitsandbytes) re-pins 0.43.3 — and on a torch ≥ 2.13 / CUDA 13 host that version has no matching binary. The container does **not** error out: it falls back to dataset-derived reference values and still writes a schema-valid `energy.json`. This exact sequence happened on 2026-11-07: two arms of a batch ran on fallback before anyone noticed. Two habits close the trap:

```bash
# 1. Fingerprint check — old 0.43.x ships only cuda12x binaries:
ls "$(python -c 'import bitsandbytes,os;print(os.path.dirname(bitsandbytes.__file__))')"/lib/*.so | grep -c cuda13
# 0 means the 4-bit kernel can't load on a CUDA-13 torch; fix:
pip install --upgrade "bitsandbytes>=0.45"

# 2. After every run batch, check the source field — schema-valid ≠ measured:
grep -h measurement_source ecocompute-out*/energy.json
# direct-nvml = your measurement; ecocompute-dataset = fallback, investigate before using
```

**Model download location:** Set `HF_HOME` to avoid filling the system disk:

```bash
export HF_HOME=/root/autodl-tmp/ecocompute/hf
```

### vast.ai

Same as AutoDL: use native mode, ensure Python ≥3.10, set `HF_HOME` to data disk.

---

## Running from source

No GPU needed for a smoke test — the container falls back to a dataset-derived reference report (clearly flagged, never a fabricated measurement).

```bash
git clone https://github.com/hongping-zh/ecocompute-mlcube.git
cd ecocompute-mlcube

# 1. Run the task directly (writes workspace/outputs/energy.json)
python3 entrypoint.py energy_estimate --dry_run \
    --parameters_file workspace/parameters/energy_params.yaml \
    --output_dir workspace/outputs
cat workspace/outputs/energy.json

# 2. Or via the official MLCube CLI + Docker (no GPU)
pip install "pip<24.1"  # required by mlcube 0.0.9's pinned omegaconf==2.1.0
pip install "mlcube==0.0.9" "mlcube-docker==0.0.9"
mlcube run --mlcube=mlcube.cpu.yaml --task=energy_estimate --platform=docker

# 3. Real measurement on an NVIDIA GPU
mlcube run --mlcube=. --task=energy_estimate --platform=docker
```

**AMD GPUs (ROCm):** On-device power telemetry is NVML-based and therefore NVIDIA-only. On a ROCm host the entrypoint detects the AMD device, says so clearly, and reports energy values as `unavailable` rather than borrowing an NVIDIA fitted curve. Native ROCm power telemetry (rocm-smi / rocprof) is tracked in [#27](https://github.com/hongping-zh/ecocompute-mlcube/issues/27).

A ROCm build of PyTorch on NVIDIA hardware (the hip-nvcc case) is still measured: the entrypoint cross-checks the NVML device name against torch's device before declaring an AMD host.

---

## Understanding the output

### Key fields in `energy.json`

| Field | Meaning |
|---|---|
| `schema_version` / `protocol_version` | Report schema (`ecocompute-energy/1.4`) and protocol (`ecocompute-protocol/1.2`) the report follows |
| `measurement_source` | `direct-nvml` for an on-device measurement; `ecocompute-dataset …` for the no-GPU fallback |
| `measurement.window_class` | `decode-only` in the `schema-1.4-r14` image and on current `main` (prefill happens once outside the window); `legacy-generation-window` on r12 and earlier images (per-iteration prefill included) |
| `results.total_energy_joules` | Total joules for the measurement window |
| `results.tokens_generated` | Total tokens generated (2560 by default: 256 tokens × 10 iterations) |
| `results.energy_per_token_mj` | Millijoules per generated token (== J per 1000 tokens) |
| `results.avg_power_watts` | Average power during decode |
| `results.throughput_tokens_per_s` | Tokens per second |
| `results.basis` | `measured` / `interpolated` / `extrapolated` |
| `results.fp16_energy_per_token_mj` | The same-session FP16 baseline arm, in millijoules per generated token |
| `results.vs_fp16_energy_pct` | Energy delta vs the FP16 baseline (negative = quantization saves energy) |
| `results.fp16_avg_power_watts` / `results.fp16_throughput_tokens_per_s` | The FP16 arm's own power and throughput; the delta can be re-derived from them |
| `quality.value` | Perplexity of the quantized model on the fixed vendored text |
| `quality.fp16_value` | Perplexity of the FP16 baseline |
| `quality.delta_vs_fp16_pct` | Perplexity delta (positive = quantization hurts quality) |
| `software.matches_reference_pins` | Whether versions match the published image pins |
| `software.differs_from_reference_pins` | Packages that differ from the image pins (the `torch2.7-cu126` tier reports `bitsandbytes 0.46.0 != 0.43.3`) |

**Window note:** the `schema-1.4-r14` image and current `main` prefill the 2048-token prompt once per arm outside the power sampler and then run 10 iterations of 256-token KV-cached decode (the r13 image also measured decode-only, with an off-by-one decode loop). The v1.1.0 anchors and r12-and-earlier assets are legacy generation-window runs (per-iteration prefill included); they are not directly comparable with decode-only runs (see [TECHNICAL.md](TECHNICAL.md), "Context length and measurement-window comparability").

### What "basis" means

- **`measured`**: Real hardware measurement via NVML
- **`interpolated`**: Derived from published dataset (no-GPU fallback)
- **`extrapolated`**: Outside the range of published data

Only `basis: measured` reports can be compared with the published crossover curves.

### What "measurement_source" means

- **`direct-nvml`**: On-device power telemetry
- **`ecocompute-dataset (no local GPU)`**: No NVIDIA GPU present, fell back to dataset
- **`ecocompute-dataset (on-device measurement failed)`**: GPU present but NVML failed

---

## Comparing with published data

### Online overlay

After a measured run, the quickstart prints a link like:

```
https://quantenergy.tech/?tab=run&overlay=<base64url>
```

Opening it restores your marker on the crossover curve entirely in the browser. **Nothing is uploaded and no server stores anything** — the overlay point is encoded in the URL itself. The link carries your bitsandbytes/torch versions, so the page can tell a same-stack point (compared with the curve's band) from a cross-stack one (direction only, not scored).

### Regression check

Grade your measurement against the published fit:

```bash
python3 tools/check_regression.py ecocompute-out/energy.json
# Exit codes: 0 = within the band, 1 = outside it (or the effect's direction
# flips across stacks), 2 = not gradeable
```

The band is `k * resid_std` (default `k=2`), i.e. the fit's own residual dispersion; it is **not** a confidence interval.

The magnitude is only graded when your run's bitsandbytes version matches the stack the curve was fit on (published per curve in `curves.json`). Quantization kernels move between releases, so a point from another stack — including this image's own pins when they differ from the fit stack — is compared for **direction only**: "quantized is cheaper than FP16" (or not) travels, the distance from the curve does not, and the check exits 2 instead of scoring it.

**Deliberate limits:**
- Refuses to grade a report whose `basis` is not `measured` (checking an interpolated report against the curve is circular)
- Cannot run in CI (GitHub-hosted runners have no NVIDIA GPU)

A pass means "this build still measures what it used to", not "this confirms the curve": a single report is n=1, and a version mismatch with the published pins (printed as a caveat) accounts for part of any residual.

### Submit your replication

Publish your result (agreeing or disagreeing) at [quantenergy.tech/replications](https://quantenergy.tech/replications/#submit).

---

## Troubleshooting

### "No kernel image is available"

Your torch version doesn't have kernels for your GPU architecture. Common on RTX 5090 (Blackwell, sm_120) with older torch.

**Fix:** Install torch with CUDA 12.8+:

```bash
pip install torch --force-reinstall --index-url https://download.pytorch.org/whl/cu128
```

### "libbitsandbytes_cudaXXX.so not found"

bitsandbytes version doesn't match your torch's CUDA line.

**Fix:** Upgrade bitsandbytes:

```bash
pip install bitsandbytes --upgrade
```

The quickstart does this automatically as a preflight check.

### Model download fails or is slow

Hugging Face hub can be slow in some regions.

**Fix:** Set `HF_HOME` to a fast disk and use a mirror:

```bash
export HF_HOME=/path/to/fast/disk/hf
export HF_ENDPOINT=https://hf-mirror.com
```

### Out of memory (OOM)

7B models need ~24 GB VRAM in FP16, ~4 GB in NF4.

**Fix:** Use a smaller model or enable CPU offloading:

```bash
ECOCOMPUTE_MODEL=TinyLlama/TinyLlama-1.1B-Chat-v1.0 bash quickstart.sh
```

### NVML power telemetry unavailable

Some consumer GPUs or vGPU configurations don't expose power reads.

**Fix:** The container automatically falls back to the dataset path with `basis != "measured"`. A single dropped power read never aborts a run (see `results.dropped_samples`).

### Report came back as a reference estimate (you expected a measurement)

Symptom: `measurement_source: "ecocompute-dataset"` and `basis != "measured"` on a host that has a working GPU.

**Cause 1 — bitsandbytes silently downgraded** (the common one on rented CUDA-13 hosts): a later `pip install -r requirements.lock.txt` re-pinned bitsandbytes 0.43.3, which ships no `cuda13x` binary, so the 4-bit kernel cannot load. The container treats that as "quantization unavailable" and falls back — no error, a valid-looking report. Check the fingerprint (`ls .../bitsandbytes/lib/*.so` — only `cuda121`–`cuda125` entries means 0.43.x) and `pip install --upgrade "bitsandbytes>=0.45"`, then re-run. Documented above in the [AutoDL section](#autodl); this exact failure hid two runs of a six-arm batch on 2026-11-07.

**Cause 2 — NVML genuinely unavailable:** see the previous entry.

**The discipline:** "file exists + schema-valid" does not mean "measured". Check `measurement_source` after every batch — this is also what the cold–steady experiment write-up tells practitioners to do.

### Report says "not directly comparable with image runs"

Your run used different package versions than the published pins (common on rented GPUs with lagging mirrors).

**What it means:** Your measurement is still real (`basis: measured`), but `vs_fp16_energy_pct` cannot be compared with the published curves without accounting for the version difference.

**What to do:** Check `software.differs_from_reference_pins` in the report to see which packages differ.

---

## Next steps

- **[TECHNICAL.md](TECHNICAL.md)** — JSON schema, validation, protocol conformance, reproducible builds
- **[docs/backends.md](docs/backends.md)** — How to add llama.cpp, vLLM, or TensorRT-LLM as inference engines (interface defined; only the CI fake engine is wired today)
- **[quantenergy.tech](https://quantenergy.tech)** — Interactive crossover curves and estimator API
- **[Ask Watt](https://quantenergy.tech/watt/)** — Get a decision, not a measurement
