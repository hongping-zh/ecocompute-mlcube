# ecocompute-mlcube

Command-line tools from [EcoCompute](https://github.com/hongping-zh/ecocompute-mlcube) —
an open, reproducible measurement of whether quantization actually saves energy
for LLM inference (360+ configurations across 4 NVIDIA GPU generations, direct
NVML power sampling; Protocol v1.2; dataset v1.2.0).

This package puts the repository's CPU-only tools behind one command, so you can
verify a shipped energy report in 30 seconds without cloning anything: no GPU,
no Docker, no model download. Python 3.10+; **no runtime dependencies**.

## Quick start

```bash
pipx run ecocompute-mlcube demo     # or: uvx ecocompute-mlcube demo — or: pip install ecocompute-mlcube
```

The distribution is named `ecocompute-mlcube` because PyPI rejects the bare name
`ecocompute` as too similar to the unrelated existing project `eco-compute`. The
installed command is `ecocompute` (with `ecocompute-mlcube` as an alias):

```bash
ecocompute demo
```

`demo` runs the validator over two example reports shipped inside this package —
one intact, one tampered — and shows the §4.7.5 digest clause and the §4.7.6
re-integration clause firing on exactly the tampered one:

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
next steps: a real measurement needs a GPU - see QUICKSTART.md;
doctor checks yours: python tools/doctor.py  (PyPI install: ecocompute doctor)
```

Both example reports are illustrative and intentionally not protocol-conformant
as whole reports; what they verify is the tamper-detection behaviour — the same
re-computation the software paper's *Validation and testing* section describes.

## Commands

```bash
ecocompute demo
ecocompute validate energy.json [--profile v1.1-core|dataset-eligible] [--schema PATH] [--json]
ecocompute doctor
```

| Command | What it does | Exit codes |
|---|---|---|
| `demo` | runs the validator over the two bundled example reports | `0` both behaved as documented, `1` validator regression, `3` fixtures unreadable |
| `validate` | grades one `energy.json` report: `schema-valid` is not `protocol-conformant` | `0` conformant/eligible, `1` schema-valid but violations, `2` schema-invalid, `3` unreadable input, `64` usage error |
| `doctor` | plain-language check of the prerequisites for a real GPU measurement (NVML bindings, GPU, VRAM, MIG, Docker, model cache) | `0` ready (warnings allowed), `1` not ready, `2` the doctor itself failed |

The verdict ladder is `schema-valid` → `protocol-conformant` → `dataset-eligible`.
The core profile keeps the compatibility name `v1.1-core`; it checks every
Protocol v1.1 MUST plus the Protocol v1.2 additions (see
[REVIEWING.md](https://github.com/hongping-zh/ecocompute-mlcube/blob/main/REVIEWING.md)).

## What this package is not

The GPU measurement container (`quickstart.sh`), the dataset and the crossover
curves live in the repository and at [quantenergy.tech](https://quantenergy.tech/).
This wheel ships only the CPU tools — `tools/demo.py`, `tools/validate.py`,
`tools/doctor.py`, bundled unmodified and byte-identical to the repository —
plus the JSON schema (`energy.schema.json`) and the two example reports. A real
measured report needs the container.

## Optional: use the jsonschema library

`ecocompute` validates with a bundled standard-library schema checker when
`jsonschema` is absent (the same fallback the container image uses; pass/fail
matches `jsonschema` on the shipped schema). To grade with the `jsonschema`
package instead:

```bash
pip install "ecocompute-mlcube[jsonschema]"
```

## Links

- Repository, quickstart, protocol text: https://github.com/hongping-zh/ecocompute-mlcube
- Estimator and curves: https://quantenergy.tech/
- Dataset v1.2.0 (Zenodo): https://doi.org/10.5281/zenodo.24709376
- Protocol v1.2 (Zenodo): https://doi.org/10.5281/zenodo.25410365
- Software v1.0.0 (Zenodo): https://doi.org/10.5281/zenodo.25402564
- Preprint: SSRN #6854700

## License

Apache-2.0 (code). The dataset is CC BY 4.0.
