#!/usr/bin/env bash
# ===========================================================================
# 00_setup.sh — one-time environment setup on an AutoDL RTX 4090D instance.
#
#   bash autodl/00_setup.sh              # set up env + pre-download models
#   SKIP_DOWNLOAD=1 bash autodl/00_setup.sh   # env only, download lazily later
#
# What it does:
#   1. enables AutoDL academic acceleration + the hf-mirror.com HF endpoint,
#   2. checks the NVIDIA driver is visible (nvidia-smi),
#   3. creates a venv on the data disk that REUSES AutoDL's preinstalled,
#      CUDA-matched PyTorch (via --system-site-packages) so we don't fight the
#      driver; installs torch from the cu121 wheel index only if none is found,
#   4. installs transformers / accelerate / bitsandbytes / nvidia-ml-py etc.,
#   5. (optional) pre-downloads every model in autodl/models.txt into the
#      HF cache on the data disk.
# ===========================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/env.sh"

eco_enable_turbo
eco_print_config

echo
echo "=== [1/5] NVIDIA driver ==================================================="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || nvidia-smi
else
  echo "!! nvidia-smi not found. On AutoDL this means the instance has no GPU"
  echo "!! attached, or the driver isn't loaded. A real measurement needs a GPU;"
  echo "!! you can still run everything in --dry_run mode (dataset reference)."
fi

echo
echo "=== [2/5] Python venv (data disk) ========================================"
PY="${ECO_PYTHON:-python3}"
if [ -n "${ECO_PYTHON:-}" ] && ! command -v "$PY" >/dev/null 2>&1 && [ ! -x "$PY" ]; then
  echo "!! ECO_PYTHON=$PY not found. Refusing to silently fall back to python3:"
  echo "!! that is how a run ends up on the wrong interpreter and misses the pins."
  exit 1
fi
py_version() { "$1" -c 'import sys; print("%d.%d" % sys.version_info[:2])'; }

if [ ! -d "$VENV_DIR" ]; then
  # --system-site-packages: reuse AutoDL's preinstalled CUDA PyTorch.
  "$PY" -m venv --system-site-packages "$VENV_DIR"
  echo "[setup] created venv at $VENV_DIR (python $(py_version "$VENV_DIR/bin/python"))"
elif [ -n "${ECO_PYTHON:-}" ] \
     && [ "$(py_version "$VENV_DIR/bin/python")" != "$(py_version "$PY")" ]; then
  # An existing venv keeps its interpreter forever, so honouring ECO_PYTHON here
  # would be a lie: the run would silently continue on the old python.
  echo "!! $VENV_DIR is python $(py_version "$VENV_DIR/bin/python"), but"
  echo "!! ECO_PYTHON=$PY is python $(py_version "$PY"). A venv cannot change"
  echo "!! interpreter — delete it first (this also reinstalls torch):"
  echo "!!   rm -rf $VENV_DIR"
  echo "!!   ECO_PYTHON=$PY SKIP_DOWNLOAD=1 bash $HERE/00_setup.sh"
  echo "!! or set ECO_RECREATE_VENV=1 to have this script do it."
  if [ "${ECO_RECREATE_VENV:-0}" != "1" ]; then
    exit 1
  fi
  echo "[setup] ECO_RECREATE_VENV=1 — recreating the venv"
  rm -rf "$VENV_DIR"
  "$PY" -m venv --system-site-packages "$VENV_DIR"
else
  echo "[setup] reusing existing venv at $VENV_DIR (python $(py_version "$VENV_DIR/bin/python"))"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip wheel setuptools

echo
echo "=== [3/5] PyTorch (CUDA) ================================================="
if python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "[setup] usable CUDA PyTorch already present:"
  python -c "import torch; print('   torch', torch.__version__, 'cuda', torch.version.cuda, 'device', torch.cuda.get_device_name(0))"
else
  echo "[setup] no CUDA-enabled torch found — installing torch"
  # Only torch is needed (entrypoint.py doesn't use torchvision/torchaudio);
  # skipping them saves ~1GB of disk and download time.
  #
  # Prefer the configured index (a domestic mirror on AutoDL, see env.sh): the
  # linux wheels on PyPI are CUDA builds too, and download.pytorch.org from
  # China is the single slowest step of a first run - it dominated a measured
  # 57-minute end-to-end run. Fall back to the cu121 index if that fails or
  # yields a CPU-only build.
  #
  # ECO_TORCH_INDEX forces an index (e.g. https://download.pytorch.org/whl/cu121)
  # when you already know which CUDA line the pinned bitsandbytes needs; step 4b
  # detects and repairs a mismatch otherwise.
  if [ -n "${ECO_TORCH_INDEX:-}" ]; then
    python -m pip install --index-url "$ECO_TORCH_INDEX" torch || true
  else
    python -m pip install torch || true
  fi
  if ! python -c "import torch,sys; sys.exit(0 if torch.version.cuda else 1)" 2>/dev/null; then
    echo "[setup] no CUDA build from the default index — falling back to download.pytorch.org/cu121"
    python -m pip install --index-url https://download.pytorch.org/whl/cu121 --force-reinstall torch
  fi
fi

echo
echo "=== [4/5] Runtime deps ==================================================="
# Use the pins of the matching pin-matrix tier (reference image requirements.txt,
# or a documented compatibility tier such as requirements-cu126.txt) minus torch,
# which has to match the host driver: bitsandbytes' NF4/INT8 kernels change
# between releases, so an unpinned install here would make results from this
# path and from the image not comparable. Fall back to ranges if the pins cannot
# resolve against the host's torch.
EXTRAS=("hf_transfer>=0.1.6" "huggingface_hub[cli]>=0.24")
REQ="$REPO_DIR/requirements.txt"
PINNED="$TMPDIR/requirements.no-torch.txt"
PINS_OK=0
TORCH_VERSION="$(python -c 'import torch; print(torch.__version__)' 2>/dev/null || true)"
TORCH_CU="$(python -c 'import torch; print(torch.version.cuda or "cpu")' 2>/dev/null || true)"

# Pick the pin-matrix tier matching the host's actual torch/CUDA build. The
# reference tier is the published image stack; torch 2.7.x + CUDA 12.6 is the
# documented native tier with bitsandbytes 0.46.0 (issue #52), installed
# directly instead of letting a reference bitsandbytes fail its preflight.
PIN_TIER=""
if [ -f "$REPO_DIR/tools/pin_matrix.py" ] && [ -n "$TORCH_VERSION" ] && [ -n "$TORCH_CU" ]; then
  PIN_TIER="$(python "$REPO_DIR/tools/pin_matrix.py" select \
    --torch-version "$TORCH_VERSION" --torch-cuda "$TORCH_CU" 2>/dev/null || true)"
fi
if [ -n "$PIN_TIER" ]; then
  echo "[setup] host torch $TORCH_VERSION / CUDA $TORCH_CU matches pin-matrix tier '$PIN_TIER'"
  python "$REPO_DIR/tools/pin_matrix.py" pins --tier "$PIN_TIER" --without-torch > "$PINNED"
  if [ "$PIN_TIER" != "cu13-reference" ]; then
    echo "[setup] documented compatibility stack, not the image reference stack:"
    echo "[setup] reports will carry software.differs_from_reference_pins, so vs_fp16 is not directly comparable with image runs"
  fi
elif [ -f "$REQ" ] && grep -v '^[[:space:]]*#' "$REQ" | grep -v '^torch==' > "$PINNED"; then
  echo "[setup] host torch $TORCH_VERSION / CUDA $TORCH_CU is not in the pin matrix; trying the reference pins minus torch"
fi
if [ -s "$PINNED" ]; then
  if python -m pip install -r "$PINNED" "${EXTRAS[@]}"; then
    PINS_OK=1
  # A domestic mirror can lag behind PyPI by weeks; retry upstream once before
  # giving up on the pins, unless the interpreter is simply too old for them.
  elif python -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' \
       && [ "${PIP_INDEX_URL:-}" != "" ]; then
    echo "[setup] pins not available on $PIP_INDEX_URL — retrying upstream PyPI"
    python -m pip install --index-url https://pypi.org/simple \
      -r "$PINNED" "${EXTRAS[@]}" && PINS_OK=1
  fi
fi
if [ "$PINS_OK" = "1" ]; then
  if [ -n "$PIN_TIER" ]; then
    echo "[setup] installed the pin-matrix tier '$PIN_TIER' pins (torch excluded)"
  else
    echo "[setup] installed the reference pins (requirements.txt, torch excluded)"
  fi
else
  echo "!! could not install the pinned dependencies — falling back to version ranges."
  echo "!! results stay valid and are still real measurements, but the quantization"
  echo "!! kernels may differ from the image's, so vs_fp16 is not directly comparable."
  echo "!! energy.json records the versions actually used (software.packages)."
  if ! python -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)'; then
    PYV="$(python -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
    echo "!! reason: this venv is Python $PYV; the pinned transformers needs >= 3.9."
    echo "!! to match the image, recreate the venv on a >= 3.9 interpreter you have:"
    echo "!!   rm -rf $VENV_DIR"
    echo "!!   ECO_PYTHON=python3.10 bash $HERE/00_setup.sh"
    echo "!! (that also has to reinstall torch — the preinstalled one is $PYV-only.)"
  fi
  python -m pip install \
    "transformers>=4.44" \
    "accelerate>=0.33" \
    "bitsandbytes>=0.43.3" \
    "nvidia-ml-py>=12.560" \
    "sentencepiece>=0.2.0" \
    "pyyaml>=6.0.1" \
    "${EXTRAS[@]}"
fi
echo
echo "=== [4b/5] bitsandbytes GPU backend ======================================"
# The pinned bitsandbytes ships kernels for the CUDA version the image is built
# on (12.x). A torch wheel from a newer CUDA line makes it load a .so it does
# not contain, and quantization then fails *after* the model download with a
# confusing import error. Exercise a real 4-bit kernel here instead.
bnb_gpu_check() {
  python - <<'PY'
import sys
try:                                     # 2 = not a bitsandbytes problem
    import torch
except Exception as e:
    print("   torch unusable: %s" % e)
    sys.exit(2)
if not torch.cuda.is_available():
    print("   no CUDA device visible to torch")
    sys.exit(2)
try:
    import bitsandbytes as bnb
    x = torch.randn(64, 64, device="cuda", dtype=torch.float16)
    bnb.functional.quantize_4bit(x)
except Exception as e:
    print("   %s: %s" % (type(e).__name__, str(e).splitlines()[0]))
    sys.exit(1)
print("   ok: 4-bit kernel ran on the GPU")
PY
}
TORCH_CU="${TORCH_CU:-unknown}"   # recorded before the pin-matrix selection above
BNB_STATUS=0
bnb_gpu_check || BNB_STATUS=$?
if [ "$BNB_STATUS" = "0" ]; then
  echo "[setup] bitsandbytes GPU backend usable (torch CUDA $TORCH_CU)"
elif [ "$BNB_STATUS" = "2" ]; then
  echo "!! torch cannot see a GPU — a measurement is not possible on this host."
else
  BNB_V="$(python -c 'import importlib.metadata as m; print(m.version("bitsandbytes"))' 2>/dev/null || echo '?')"
  echo "!! bitsandbytes $BNB_V has no kernel for this torch build (CUDA $TORCH_CU)."
  BNB_FIXED=0

  # Two ways out, and the order matters on rented boxes. Moving bitsandbytes
  # forward is one small wheel from the index that is already configured (and
  # reachable, which download.pytorch.org often is not from such hosts); moving
  # torch back to cu121 is a ~2.5 GB download from an index that may time out,
  # and it caps torch at 2.5.1 because that is the last cu121 build published.
  # So try the small, reachable fix first and say plainly what it costs: the
  # report then carries software.differs_from_reference_pins, and vs_fp16 is not
  # directly comparable with image runs. ECO_KEEP_PINS=1 skips it for anyone who
  # would rather have no measurement than an unpinned one.
  if [ "${ECO_KEEP_PINS:-0}" != "1" ]; then
    echo "[setup] trying the cheap fix first: a bitsandbytes with kernels for CUDA $TORCH_CU"
    echo "[setup] (this leaves the published pins — the report will flag it, and vs_fp16"
    echo "[setup]  will not be directly comparable with image runs. ECO_KEEP_PINS=1 to skip.)"
    if python -m pip install --upgrade "bitsandbytes>=0.45" && bnb_gpu_check; then
      BNB_FIXED=1
      echo "[setup] fixed: bitsandbytes $(python -c 'import importlib.metadata as m; print(m.version("bitsandbytes"))' 2>/dev/null || echo '?') runs 4-bit kernels on this torch"
    else
      echo "!! that did not help; falling back to moving torch onto the cu121 line."
    fi
  fi

  if [ "$BNB_FIXED" != "1" ]; then
    # The image's torch pin does not exist on the cu121 index (it stops at
    # 2.5.1), so ask for the pin only if it is actually available there and let
    # the unpinned install pick the newest cu121 build otherwise.
    TORCH_PIN="$(grep -E '^torch==' "$REQ" 2>/dev/null | head -1 | cut -d= -f3-)"
    TORCH_SPEC="torch"
    if [ -n "$TORCH_PIN" ] && python -m pip download --no-deps --dest "$TMPDIR/torchprobe" \
         --index-url https://download.pytorch.org/whl/cu121 "torch==$TORCH_PIN" >/dev/null 2>&1; then
      TORCH_SPEC="torch==$TORCH_PIN"
    elif [ -n "$TORCH_PIN" ]; then
      echo "[setup] torch==$TORCH_PIN is not published on the cu121 index; taking its newest cu121 build instead"
    fi
    echo "[setup] reinstalling $TORCH_SPEC from the cu121 index (fallback for older AutoDL drivers; the production image uses CUDA 13.0)"
    python -m pip install --index-url https://download.pytorch.org/whl/cu121 \
      --force-reinstall "$TORCH_SPEC" || true
    if bnb_gpu_check; then
      BNB_FIXED=1
      echo "[setup] fixed: bitsandbytes GPU backend usable after the cu121 torch"
    fi
  fi

  if [ "$BNB_FIXED" != "1" ]; then
    echo "!! still unusable. The run will complete, but the measurement will fail and"
    echo "!! the report will be dataset-derived (basis != measured) — do not publish it"
    echo "!! as a measurement. Options: install a bitsandbytes built for CUDA $TORCH_CU"
    echo "!! (loses pin comparability), or use the Docker image on a host that has one."
  fi
fi

echo "[setup] installed:"
python - <<'PY'
import importlib.metadata as m
for p in ("torch","transformers","accelerate","bitsandbytes","nvidia-ml-py","sentencepiece"):
    try: print(f"   {p:16s} {m.version(p)}")
    except Exception as e: print(f"   {p:16s} MISSING ({e})")
PY

echo
echo "=== [5/5] Pre-download models ==========================================="
if [ "${SKIP_DOWNLOAD:-0}" = "1" ]; then
  echo "[setup] SKIP_DOWNLOAD=1 — models will download on first use."
else
  while read -r model params _rest; do
    case "$model" in ""|\#*) continue;; esac
    echo "[setup] fetching $model -> $HF_HOME"
    huggingface-cli download "$model" \
      --exclude "*.pth" "*.onnx" "*.gguf" "*.msgpack" "*.h5" \
      >/dev/null 2>&1 && echo "   ok $model" \
      || echo "   !! download failed for $model (will retry lazily at run time)"
  done < "$MODELS_FILE"
fi

echo
echo "[setup] DONE. Next:  bash autodl/01_verify.sh"
