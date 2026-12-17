#!/usr/bin/env bash
# EcoCompute one-liner wrapper.
#
# Usage:
#   curl -sSL https://quantenergy.tech/run.sh | bash -s -- --model qwen2.5-3b --precision nf4
#
# This script is a thin parameter-mapping layer over the real quickstart.sh
# from the ecocompute-mlcube release. It:
#   1. Parses --model and --precision
#   2. Maps model shorthand to HuggingFace model ID + params_b
#   3. Downloads quickstart.sh + SHA256SUMS from a pinned release
#   4. Verifies the checksum
#   5. Executes quickstart.sh with the right environment variables
#
# The release is pinned by tag; quickstart.sh and SHA256SUMS are fetched from
# that same release, so the checksum detects transfer damage, not a publisher
# replacing both files. Releases have been re-uploaded before and each
# re-upload is recorded in the release notes; the container image is pinned by
# digest below.
# Run with --dry-run to see what would happen without executing anything.
set -euo pipefail

RELEASE="schema-1.4-r14"
BASE_URL="https://github.com/hongping-zh/ecocompute-mlcube/releases/download/${RELEASE}"
# The published quickstart.sh defaults to the r14 image pinned by digest.
# Pin the same digest here (r14 image, CI-built from release commit eb59786)
# so the one-liner runs exactly the reviewed image; ECOCOMPUTE_IMAGE still wins.
IMAGE="${ECOCOMPUTE_IMAGE:-ghcr.io/hongping-zh/ecocompute-mlcube@sha256:04667168955463e3e0d6cb078c741e1e6956c8f0c258326fc9581b3b45d6529e}"

# ----------------------------------------------------------------- defaults --
MODEL_SHORT=""
PRECISION="NF4"
DRY_RUN=0

# --------------------------------------------------------------- model map --
# No bash 4-only syntax (associative arrays or case-conversion parameter
# expansions): macOS ships bash 3.2 as /bin/bash and `curl ... | bash` runs
# this script with it. Maps shorthand names to "hf_id params_b".
lookup_model() {
  case "$1" in
    tinyllama-1.1b|tinyllama) echo "TinyLlama/TinyLlama-1.1B-Chat-v1.0 1.1" ;;
    qwen2-1.5b) echo "Qwen/Qwen2-1.5B-Instruct 1.5" ;;
    qwen2.5-1.5b) echo "Qwen/Qwen2.5-1.5B-Instruct 1.5" ;;
    qwen2.5-3b|qwen2.5-3b-instruct) echo "Qwen/Qwen2.5-3B-Instruct 3" ;;
    qwen2.5-7b) echo "Qwen/Qwen2.5-7B-Instruct 7" ;;
    phi-3-mini|phi-3) echo "microsoft/Phi-3-mini-4k-instruct 3.8" ;;
    yi-1.5-6b|yi-6b) echo "01-ai/Yi-1.5-6B-Chat 6" ;;
    mistral-7b|mistral) echo "mistralai/Mistral-7B-Instruct-v0.2 7" ;;
    *) return 1 ;;
  esac
}

KNOWN_MODELS="mistral
mistral-7b
phi-3
phi-3-mini
qwen2-1.5b
qwen2.5-1.5b
qwen2.5-3b
qwen2.5-3b-instruct
qwen2.5-7b
tinyllama
tinyllama-1.1b
yi-1.5-6b
yi-6b"

# ------------------------------------------------------------ argument parse --
show_help() {
  cat <<'EOF'
EcoCompute one-liner: measure LLM quantization energy on your GPU.

Usage:
  curl -sSL https://quantenergy.tech/run.sh | bash -s -- [OPTIONS]

Options:
  --model NAME        Model to measure (default: tinyllama-1.1b)
                      Known models: tinyllama-1.1b, qwen2.5-3b, qwen2.5-7b,
                      phi-3-mini, yi-1.5-6b, mistral-7b
                      Or pass a full HuggingFace ID with --model-id.
  --model-id ID       Full HuggingFace model ID (e.g. Qwen/Qwen2.5-3B-Instruct)
  --params-b N        Model size in billions (required with --model-id)
  --precision MODE    NF4 or INT8 (default: NF4; FP16 is always measured too)
  --dry-run           Print what would happen, execute nothing
  --help              Show this message

Examples:
  # Measure Qwen2.5-3B with NF4 (the crossover region)
  curl -sSL https://quantenergy.tech/run.sh | bash -s -- --model qwen2.5-3b --precision nf4

  # Measure a custom model
  curl -sSL https://quantenergy.tech/run.sh | bash -s -- \
    --model-id Qwen/Qwen2.5-7B-Instruct --params-b 7 --precision nf4

  # See what would happen without running
  curl -sSL https://quantenergy.tech/run.sh | bash -s -- --model qwen2.5-3b --dry-run

What it does:
  Downloads the ecocompute-mlcube container (or installs natively if Docker is
  unavailable), measures the energy of one (GPU x model x precision) config
  against its own FP16 baseline via NVML power sampling, and writes a
  schema-validated energy.json. With warm caches a run takes several minutes:
  two measured arms, each preceded by an enforced cooldown of up to 240 s
  (the first run also downloads the image and the model).

  Output goes to ./ecocompute-out/energy.json. Nothing is uploaded anywhere.
EOF
  exit 0
}

MODEL_ID=""
PARAMS_B=""

while [ $# -gt 0 ]; do
  case "$1" in
    --model)
      [ $# -ge 2 ] || { echo "[error] --model requires a value" >&2; exit 1; }
      MODEL_SHORT="$(printf '%s' "$2" | tr '[:upper:]' '[:lower:]')"
      shift 2 ;;
    --model-id)
      [ $# -ge 2 ] || { echo "[error] --model-id requires a value" >&2; exit 1; }
      MODEL_ID="$2"
      shift 2 ;;
    --params-b)
      [ $# -ge 2 ] || { echo "[error] --params-b requires a value" >&2; exit 1; }
      PARAMS_B="$2"
      shift 2 ;;
    --precision)
      [ $# -ge 2 ] || { echo "[error] --precision requires a value" >&2; exit 1; }
      PRECISION="$(printf '%s' "$2" | tr '[:lower:]' '[:upper:]')"
      shift 2 ;;
    --dry-run|--dry_run)
      DRY_RUN=1
      shift ;;
    -h|--help)
      show_help ;;
    *)
      echo "[error] unknown option: $1 (use --help for usage)" >&2
      exit 1 ;;
  esac
done

# --------------------------------------------------------- resolve model id --
if [ -n "$MODEL_ID" ]; then
  # Explicit model ID provided
  [ -n "$PARAMS_B" ] || { echo "[error] --model-id requires --params-b" >&2; exit 1; }
elif [ -n "$MODEL_SHORT" ]; then
  # Look up shorthand
  if MAPPED="$(lookup_model "$MODEL_SHORT")"; then
    MODEL_ID="${MAPPED% *}"
    PARAMS_B="${MAPPED##* }"
  else
    # Maybe they passed a full HF ID directly via --model
    case "$MODEL_SHORT" in
      */*)
        echo "[error] --model '$MODEL_SHORT' looks like a full HuggingFace ID. Use --model-id instead, and provide --params-b." >&2
        exit 1 ;;
    esac
    echo "[error] unknown model '$MODEL_SHORT'. Known models:" >&2
    printf '%s\n' "$KNOWN_MODELS" | while IFS= read -r k; do echo "  $k"; done >&2
    echo "Or use --model-id with a full HuggingFace ID + --params-b." >&2
    exit 1
  fi
else
  # Default
  MODEL_ID="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
  PARAMS_B="1.1"
fi

# Validate precision
case "$PRECISION" in
  NF4|INT8) ;;
  *)
    echo "[error] --precision must be NF4 or INT8 (got '$PRECISION')" >&2
    exit 1 ;;
esac

# ------------------------------------------------------------------ banner --
echo ""
echo "  EcoCompute energy measurement"
echo "  ─────────────────────────────"
echo "  Model:     $MODEL_ID"
echo "  Size:      ${PARAMS_B}B parameters"
echo "  Precision: $PRECISION (plus FP16 baseline)"
echo "  Release:   $RELEASE (tag-pinned; image digest pinned, quickstart checksum-verified)"
echo ""

if [ "$DRY_RUN" = "1" ]; then
  echo "  [dry-run] Would download quickstart.sh from:"
  echo "    $BASE_URL/quickstart.sh"
  echo "  [dry-run] Would verify checksum against:"
  echo "    $BASE_URL/SHA256SUMS"
  echo "  [dry-run] Would execute:"
  echo "    ECOCOMPUTE_MODEL='$MODEL_ID' ECOCOMPUTE_PARAMS_B='$PARAMS_B' \\"
  echo "    ECOCOMPUTE_PRECISION='$PRECISION' \\"
  echo "    ECOCOMPUTE_IMAGE='$IMAGE' bash quickstart.sh"
  echo ""
  echo "  [dry-run] Exiting without executing anything."
  exit 0
fi

# --------------------------------------------------------- download + verify --
TMPDIR=$(mktemp -d)
trap 'rm -rf "$TMPDIR"' EXIT

echo "  Downloading quickstart.sh from release $RELEASE ..."
curl -fsSLO --output-dir "$TMPDIR" "$BASE_URL/quickstart.sh"
curl -fsSLO --output-dir "$TMPDIR" "$BASE_URL/SHA256SUMS"

echo "  Verifying checksum ..."
(cd "$TMPDIR" && sha256sum -c SHA256SUMS) || {
  echo "[error] checksum verification failed — the download may be corrupted." >&2
  echo "[error] this should not happen; if it does, please report it." >&2
  exit 1
}

echo "  Checksum OK. Starting measurement ..."
echo ""

# -------------------------------------------------------------------- exec --
export ECOCOMPUTE_MODEL="$MODEL_ID"
export ECOCOMPUTE_PARAMS_B="$PARAMS_B"
export ECOCOMPUTE_PRECISION="$PRECISION"
export ECOCOMPUTE_IMAGE="$IMAGE"

exec bash "$TMPDIR/quickstart.sh"
