# EcoCompute energy-methodology MLCube — production image (multi-stage).
# Stage 1 (builder) installs pinned deps into an isolated venv so the runtime
# image is reproducible and lean; Stage 2 copies only that venv.
#
# The base image carries the CUDA 13 runtime the lock is built for:
# requirements.lock.txt pins cuda-toolkit 13.0.3.0, nvidia-cudnn-cu13 and the
# cu13 wheels of torch 2.13.0, so a CUDA 12.x base would contradict the
# installed stack. Ubuntu 24.04 also supplies the Python 3.12 interpreter the
# wheels target.
ARG CUDA_IMAGE=nvidia/cuda:13.0.3-cudnn-runtime-ubuntu24.04
# Build-time identity carried into the runtime stage and read by
# entrypoint.py for the report provenance block (the registry tag is
# a moving label; these fields are what a report can be traced by).
ARG ECOMPUTE_CODE_COMMIT=unavailable
ARG ECOMPUTE_IMAGE_REF=unavailable

# ---------------------------------------------------------------- builder --
FROM ${CUDA_IMAGE} AS builder
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-pip && \
    rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"
# Install the fully-pinned lock for reproducible, deterministic builds.
COPY requirements.lock.txt /tmp/requirements.lock.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /tmp/requirements.lock.txt

# ---------------------------------------------------------------- runtime --
FROM ${CUDA_IMAGE} AS runtime
# Re-declare to receive the global ARG values into this stage.
ARG ECOMPUTE_CODE_COMMIT=unavailable
ARG ECOMPUTE_IMAGE_REF=unavailable
ENV ECOMPUTE_CODE_COMMIT=${ECOMPUTE_CODE_COMMIT} \
    ECOMPUTE_IMAGE_REF=${ECOMPUTE_IMAGE_REF}
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:${PATH}" \
    HF_HOME=/workspace/models/.hf
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 ca-certificates && \
    rm -rf /var/lib/apt/lists/*
COPY --from=builder /opt/venv /opt/venv

WORKDIR /workspace
COPY entrypoint.py /workspace/entrypoint.py
COPY adapters /workspace/adapters
COPY workspace/parameters /workspace/parameters
# Shipped so every run can self-check its report before claiming schema validity.
COPY schema /workspace/schema
# The standalone protocol validator behind `ecocompute validate` (and the
# entrypoint's `validate` subcommand): stdlib-only when jsonschema is absent,
# which is the case in this image, so it grades reports without extra installs.
COPY tools /workspace/tools
COPY pin_matrix.json /workspace/pin_matrix.json
# The perplexity probe's fixed evaluation text: vendored so a run needs no network
# and every contributor scores the same bytes.
COPY quality /workspace/quality

# ------------------------------------------------------------------ non-root --
# The image runs as an unprivileged user. Runtime writable locations (outputs,
# HF cache) are group-writable so an arbitrary `docker run --user UID:GID`
# (what quickstart.sh always passes) keeps working regardless of the host uid.
# Let useradd pick the first free uid: Ubuntu 24.04 already ships `ubuntu` at
# uid 1000, so forcing that uid fails the build ("UID 1000 is not unique").
RUN useradd --create-home --user-group ecocompute \
 && mkdir -p /workspace/outputs /workspace/models/.hf \
 && chmod 0777 /workspace/outputs /workspace/models /workspace/models/.hf
USER ecocompute

ENTRYPOINT ["python3", "/workspace/entrypoint.py"]
CMD ["energy_estimate"]
