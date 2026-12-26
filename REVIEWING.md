# Reviewing EcoCompute MLCube without a GPU

This guide is for reviewers (for example of the Journal of Open Source Software
submission) and auditors working on a machine **without an NVIDIA GPU and
without Docker**. Everything below runs on CPU in a few minutes; the on-GPU
measurement itself cannot be re-executed without a GPU, and
[What cannot be verified without a GPU](#what-cannot-be-verified-without-a-gpu)
lists the shipped evidence that stands in for it.

Requirements: Python 3.10 or newer and `pip`. No GPU, no Docker, no model
download, no network device. The commands were last run against `v1.0.0`
(runtime identical to tag `schema-1.4-r14`) on a GPU-less Windows host with
Python 3.13.3.

> On Windows with a non-UTF-8 console code page, prefix the commands with
> `set PYTHONUTF8=1` (PowerShell: `$env:PYTHONUTF8=1`) so the schema and test
> fixtures are read as UTF-8.

## 1. Automated test suite (366 tests, CPU only)

```bash
pip install -r requirements-dev.txt
python -m pytest -q tests
```

Expected: `366 passed` (about 1–2 minutes; the count was 101.66 s on the
reference host). The suite drives the real `energy_estimate` command line,
asserts the no-GPU path never labels a result as `measured`, exercises every
validator rule, checks the container's built-in standard-library schema checker
against `jsonschema` on fixtures and keyword mutants, and enforces the packaging
invariants (release-pin agreement, bash 3.2 portability, CRLF guards,
SHA-pinned CI actions, pin-matrix selection, mock ROCm telemetry).

| test module | tests | focus |
|---|---:|---|
| `tests/test_energy.py` | 173 | CLI, report shape, window/thermal/quality semantics, no-GPU honesty |
| `tests/test_validate.py` | 99 | validator MUST rules, L0 re-computation, profiles, exit codes |
| `tests/test_fake_adapter.py` | 17 | engine-adapter interface with the CI fake engine |
| `tests/test_rocm_telemetry.py` | 16 | mock-tested `rocm-smi` power/temperature parsing (not wired into measurement) |
| `tests/test_packaging.py` | 15 | release pins, tag tree, workflow SHA pins, doc/command consistency |
| `tests/test_doctor_demo.py` | 9 | `tools/doctor.py` and `tools/demo.py` |
| `tests/test_pin_matrix.py` | 7 | `pin_matrix.json` tier selection |
| `tests/test_reference_sync.py` | 8 | no-GPU reference values stay in sync with the published dataset |
| `tests/test_report_decomposition.py` | 7 | integrator / report decomposition |
| `tests/test_schema_parity.py` | 15 | stdlib schema checker ↔ `jsonschema` parity |

## 2. The L0 verifiability story in seconds

```bash
python tools/demo.py
```

Expected output (exit code 0):

```
== EcoCompute demo (CPU only, no GPU / torch / model download) ==
Two shipped reports, one validator run each: does the sidecar
re-computation separate an intact record from a tampered one?

[accepted-trace]  expected: intact sidecar: digest + re-integration quiet
  verdict: schema-valid (6 violations)
  4.7.5/4.7.6 quiet: sidecar bytes hash to the declared digest and
  the trapezoid re-integration matches the declared headline
  -> PASS

[rejected-tampered-trace]  expected: tampered sidecar: 4.7.5/4.7.6 must fire
  verdict: schema-valid (8 violations)
  4.7.5 FIRED: power_trace.files[0] (power_trace_measure.csv): recomputed sha256 1e4b21a2bd17aba6... does not match
  4.7.6 FIRED: power_trace.files[0] (power_trace_measure.csv): re-integrated the in-window sidecar rows to 1749.855
  -> PASS

demo result: both cases behaved as documented (exit 0)
```

The two example reports (`examples/accepted-trace/` and
`examples/rejected-tampered-trace/`) differ by one watt value in the sidecar
CSV. Both declare `measurement.window_class: legacy-generation-window` and are
illustrative: both exit 1 for the same six non-L0 protocol violations; the
tampered one adds exactly the two L0 violations — `§4.7.5`
(SHA-256 of the sidecar no longer matches the declared digest) and `§4.7.6`
(declared integral 1724.855 J vs 1749.855 J re-integrated from the CSV by
`trapezoid-csv-v1`).

## 3. Validator: reference outputs and exit codes

```bash
# A conformant measured fixture at the strictest profile: exit 0
python tools/validate.py tests/fixtures/conformant-v1.1.json --profile dataset-eligible

# A real no-GPU report (dataset-derived fallback): schema-valid at best, exit 1
python tools/validate.py examples/energy.no-gpu.json --profile v1.1-core

# The L0 example pair: 6 vs 8 violations, both exit 1
python tools/validate.py examples/accepted-trace/energy.json
python tools/validate.py examples/rejected-tampered-trace/energy.json
```

Expected results:

| report | profile | schema-valid | protocol violations | verdict | exit |
|---|---|---:|---:|---|---:|
| `tests/fixtures/conformant-v1.1.json` | `dataset-eligible` | yes (`ecocompute-energy/1.4`) | 0 | `dataset-eligible` | 0 |
| `examples/energy.no-gpu.json` | `v1.1-core` | yes (`ecocompute-energy/1.0`) | 7 | `schema-valid` | 1 |
| `examples/accepted-trace/energy.json` | `v1.1-core` (default) | yes (`ecocompute-energy/1.3`) | 6 (L0 clauses quiet) | `schema-valid` | 1 |
| `examples/rejected-tampered-trace/energy.json` | `v1.1-core` (default) | yes (`ecocompute-energy/1.3`) | 8 (+ `§4.7.5`, `§4.7.6`) | `schema-valid` | 1 |

The `dataset-eligible` run prints two notes: `n >= 2` is checked at dataset
level, and maintainer review precedes release into the dataset. Validator exit
codes: `0` conformant/eligible, `1` schema-valid but violating, `2`
schema-invalid, `3` unreadable/unparsable input, `64` usage error.

The no-GPU violations on `energy.no-gpu.json` are the honest ones: schema 1.0
predates the conformance floor (`§4.5.2`), `basis: interpolated` is not a
measured report (`§4.1.4`), and the legacy example lacks the recorded stack,
decoding, warm-up, window, and arm-order blocks. The accepted/tampered pair
declares `window_class: legacy-generation-window`, so its six non-L0
violations are the illustrative ones (`§4.2.1`, `§4.3.2` ×2, `§4.5.1` ×2,
`§4.6.2`). Reports measured by the `v1.0.0` container from a healthy run
declare those fields and reach `protocol-conformant`.

### Profile names versus version numbers

The validator has two profiles: `v1.1-core` and `dataset-eligible`. The name
`v1.1-core` is a compatibility name: it is the core conformance profile and
checks **every Protocol v1.1 MUST plus the Protocol v1.2 additions** (a
measured report must declare `measurement.window_class`; a `decode-only`
report must declare `protocol_version` `ecocompute-protocol/1.2` or later).
`dataset-eligible` checks everything `v1.1-core` does and adds the
dataset-side requirements (for example, re-hashing every sidecar on disk).

## 4. Reproduce the no-GPU reference report

```bash
python entrypoint.py energy_estimate --dry_run \
    --parameters_file workspace/parameters/energy_params.yaml \
    --output_dir workspace/outputs
```

Expected: `[ecocompute-mlcube] wrote workspace/outputs/energy.json
(source=ecocompute-dataset (no local GPU))`, `schema: valid
(ecocompute-energy/1.4, checked with jsonschema)`, exit code 0. Without
`--dry_run` on a GPU-less host the same report is written and the exit code is
4 — "no on-device measurement" — never 0. `python tools/doctor.py` explains why
a real measurement cannot run here. On a GPU-less host it ends with
`doctor summary: NOT READY - no usable GPU (message above)` and exit code 1
(`requirements-dev.txt` includes `nvidia-ml-py`, so the bindings import and
the failure comes from NVML init; without `pynvml` installed the summary is
`doctor summary: NOT READY - fix the NVML bindings first ...` instead, also
exit code 1). Either summary is the expected diagnosis, not a failure of the
tool.

## 5. CPU container and MLCube contract (needs Docker; verified in CI)

CI runs these steps on every push (`.github/workflows/ci.yml`, jobs
`cpu-image` and `mlcube-contract`), so a reviewer with Docker can repeat them
verbatim. The commands below use the tag `ecocompute/mlcube-energy:cpu-verify`,
which is the tag `mlcube.cpu.yaml` and the `mlcube-contract` job expect; the
`cpu-image` job builds the same `Dockerfile.cpu` image under the tag
`ecocompute/mlcube-energy:cpu`.

```bash
# 1. Build the slim CPU image (python:3.10-slim + pyyaml, no torch)
docker build -f Dockerfile.cpu -t ecocompute/mlcube-energy:cpu-verify \
  --build-arg ECOMPUTE_CODE_COMMIT="$(git rev-parse HEAD)" \
  --build-arg ECOMPUTE_IMAGE_REF=ecocompute/mlcube-energy:cpu-verify .
mkdir -p out
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/out:/workspace/outputs" \
  ecocompute/mlcube-energy:cpu-verify energy_estimate \
  --gpu_arch ada --params_b 1.1 --output_dir /workspace/outputs
echo "exit: $?"   # expected: 4 (no on-device measurement)
```

The `cpu-image` job asserts that `out/energy.json` has
`certified_benchmark_result: false` and `results.basis != "measured"`, and
validates it against `schema/energy.schema.json` (it does not assert
`measurement_source` or the absence of a `quality` block — those assertions
belong to the `mlcube-contract` job below).

The `mlcube-contract` job builds `ecocompute/mlcube-energy:cpu-verify` and
drives that image through the official MLCommons `mlcube` CLI (v0.0.9 on
Python 3.10; `pip install "pip<24.1"` first):

```bash
mlcube run --mlcube=mlcube.cpu.yaml --platform=docker --task=energy_estimate
```

Expected: exit 4; the info log shows `workspace/parameters:/mlcube_io0`,
`workspace/outputs:/mlcube_io1` and `--parameters_file=/mlcube_io0/energy_params.yaml`;
`params_b == 1.1` proves the mounted parameter file was actually read (the job
also shows the counter-proof: a missing parameter file yields `params_b: null`).
The job also asserts `certified_benchmark_result: false`, `results.basis !=
"measured"`, `measurement_source` starting with `ecocompute-dataset`, no
`quality` block, and provenance (`code_commit` equal to the CI commit, `image`
equal to `ecocompute/mlcube-energy:cpu-verify`).

## 6. Release-pin integrity check

```bash
python tools/check_release_pins.py
```

Expected on `v1.0.0`: `release pins agree on schema-1.4-r14: 36 reference(s)
across 7 file(s)` (exit 0). The check fails if `quickstart.sh`, `run.sh`,
`README.md`, `QUICKSTART.md`, `SECURITY.md`, `.zenodo.json` and `TECHNICAL.md`
disagree about the release tag, if the active image digest differs between
`quickstart.sh` and `run.sh` or from any digest prefix in the current-facing
docs, or if the fetched tag tree does not carry the same pins.

## 7. Reusable validator Action

`.github/actions/validate-report/action.yml` runs the same `tools/validate.py`
in a caller's workflow (the profile input accepts `v1.1-core` or
`dataset-eligible`; pin the action and `validator-ref` to a tag or commit for
reproducible CI). Its checkout and setup-python steps are themselves pinned
by commit SHA, like the repository's workflows. `tools/validate.py` needs at
most `jsonschema>=4.0`; without it, the built-in standard-library schema
checker is used.

## What cannot be verified without a GPU

A reviewer without an NVIDIA GPU cannot re-execute an on-GPU measurement, so
cannot independently confirm on real hardware: NVML board-power sampling and
its achieved-rate floor, the enforced thermal cooldown, the decode-only
prefill-inside/outside-window split, or wall-clock throughput. The following
shipped evidence is meant to cover that gap:

- **Deterministic, digest-pinned artifacts.** `schema/energy.schema.json`
  (sha256 `026f2ca8e4d1c837c43be13f028298531583a8bd2a0f85eefeae94e618c57408`),
  `tools/validate.py` (sha256 `db0763afe1998f5ba9ae9cde423c62c347845ffffc44039aa8b112863fc9c07f`)
  and the production image pinned by digest
  (`ghcr.io/hongping-zh/ecocompute-mlcube@sha256:04667168955463e3e0d6cb078c741e1e6956c8f0c258326fc9581b3b45d6529e`),
  with a CycloneDX SBOM and `SHA256SUMS` release assets.
- **L0-verifiable records.** The example pair above, and the archived measured
  records in the EcoCompute dataset (Zenodo `10.5281/zenodo.24709376` for
  v1.2.0; L0 records deposit `10.5281/zenodo.24709161`), whose power-trace
  sidecars anyone can re-hash and re-integrate.
- **External replications.** Seven community runs by two external contributors
  and co-author Bo Chen on an RTX 3050 Ti Laptop, a Tesla V100S and an NVIDIA
  A800-SXM4-80GB — the last being three `dataset-eligible` `decode-only`
  `schema-1.4-r14` trials of
  Qwen2.5-3B NF4 versus FP16, archived with sidecars under
  `quant-energy/data/replications/`.

Limits of that evidence are stated in `TECHNICAL.md` ("Certificates, not
proofs"): the validator is written by the same author as the container, and L0
re-computation makes tampering evident but does not prove a trace was not
wholly fabricated.

## Release provenance: main versus `schema-1.4-r14`

Archived `v1.0.0` has the same runtime as tag `schema-1.4-r14`. To confirm
that `origin/main` has not drifted from the released code:

```bash
git fetch --tags origin
git diff --name-only schema-1.4-r14 origin/main
sha256sum schema/energy.schema.json tools/validate.py
```

At the time of writing the diff lists 50 files. None of the measurement,
schema or validator code has changed:

- **Schema and validator: identical.** `schema/energy.schema.json`,
  `tools/validate.py`, `adapters/`, `Dockerfile`, `Dockerfile.cpu`,
  `requirements.txt`, `requirements-cu126.txt`, `requirements.lock.txt`,
  `mlcube.yaml` and `mlcube.cpu.yaml` are byte-identical to `schema-1.4-r14`,
  and the two LF-normalized `sha256sum` values equal the digests listed above
  (`026f2ca8…` and `db0763af…`). The bundled PyPI copies under
  `pypi/src/ecocompute/_bundle/` are synced from those same files.
- **Runtime files that differ do so in text only.** `entrypoint.py` changes
  one string: `provenance.code` now writes
  `https://github.com/hongping-zh/ecocompute-mlcube` (was the old
  `ecocompute-ai` repository). `quickstart.sh` and `autodl/00_setup.sh` raise
  the interpreter warning floor from Python 3.9 to 3.10 (the pinned stack's
  `requires-python`). No measurement, sampling or report logic is touched.
- **Examples, fixtures, tools and tests: text only.** The four
  `examples/*.json` reports and two `tests/fixtures/*.json` fixtures change
  the same `provenance.code` URL (the accepted/tampered pair also declares
  `measurement.window_class: legacy-generation-window`); `tools/demo.py`
  (docstring wording) and `tools/doctor.py` (one PyPI hint line) carry
  text-only changes; `tests/test_packaging.py` extends the SHA-pin check to
  the composite action's `uses:` steps. No runtime code is touched.
- **Everything else is documentation, metadata and the PyPI packaging tree.**
  Docs: `README.md`, `QUICKSTART.md`, `TECHNICAL.md`, `REVIEWING.md`,
  `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, `NOTICE`,
  `examples/README.md`, `docs/ai-usage.md`, `paper.md`, `paper.bib`,
  `CITATION.cff`, `.zenodo.json`. CI and repository metadata: `.gitattributes`,
  `.gitignore`, `.github/workflows/ci.yml`, `.github/dependabot.yml`,
  `.github/ISSUE_TEMPLATE/config.yml`,
  `.github/actions/validate-report/action.yml` (its `uses:` steps pinned by
  commit SHA), `requirements-dev.txt`.
  PyPI: `pypi/` (README, LICENSE, NOTICE, `pyproject.toml`,
  `check_package.py`, `sync_bundle.py`, `src/ecocompute/*` and the synced
  `_bundle/` copies).

Those changes are post-release work on `main` (the PyPI package, the AI-usage
disclosure in `docs/ai-usage.md`, the pre-submission audit fixes); the
`v1.0.0` Zenodo record and the `schema-1.4-r14` release assets remain the
frozen artifacts their DOIs point to.
