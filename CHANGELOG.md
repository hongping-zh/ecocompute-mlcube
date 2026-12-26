# Changelog

Release history of the ecocompute-energy MLCube. Tags follow the schema
version plus a release counter (`schema-1.3-r1` … `schema-1.3-r11`, then
`schema-1.4-r12`, `schema-1.4-r13`, `schema-1.4-r14`); starting with `v1.0.0`
(2026-12-19) the project also carries a plain software version label: `v1.0.0`
has the same runtime as `schema-1.4-r14` and is the archival release cited by
the JOSS submission. The in-report `l0_revision` field tracks the L0 sampler
revision separately (e.g. the r6 release shipped `1.3-r7` L0 fields; the
r7 tag carries them forward).

Each release page carries its own notes; this file is the condensed,
repo-side view. Verdicts and pinned hashes are authoritative on the release
page and in `TECHNICAL.md` ("Pinned artifacts").

## JOSS pre-submission audit fixes, round 2 (2026-12-26) — paper claims, action SHA pins, example window class, metadata

Second verification pass over the JOSS submission. No measurement logic, schema or validator change: `schema/energy.schema.json` (`026f2ca8…`), `tools/validate.py` (`db0763af…`) and the pinned container image digest are untouched, and pytest stays at 366 tests.

- **Paper claims aligned with the implementation.** `paper.md` no longer says the sampler achieves "at least 10 Hz": it paces at 1.5× the requested rate on an absolute-deadline schedule and declares the achieved rate. The limitations paragraph records that the 10 Hz floor is graded strictly from the timestamps with zero tolerance (a nominal 10 Hz run whose last sample lands 1 ms late reads 9.998 Hz and is flagged non-conformant; the 1.5× headroom mitigates but does not remove the boundary), and spells out the decode-only versus legacy generation-window split: the published dataset and reference curves are legacy generation-window runs, the released container defaults to decode-only (2048-token prompt prefilled once per arm, 256 tokens per iteration), so dataset numbers cannot be recomputed with today's container; every measured report must declare `window_class`, the validator never infers it from prose, and the regression tool skips a decode-only or class-less report with exit 2. `TECHNICAL.md` names the `SAMPLE_PACE_HEADROOM` pacing on the §4.1.2 check row.
- **Composite action SHA pins.** `.github/actions/validate-report/action.yml` pins `actions/checkout` and `actions/setup-python` by commit SHA (the same pins as the workflows), and `tests/test_packaging.py` extends the SHA-pin invariant to composite actions (test count unchanged at 366).
- **L0 example pair declares its window class.** `examples/accepted-trace/energy.json` and `examples/rejected-tampered-trace/energy.json` add `measurement.window_class: legacy-generation-window`, removing the §4.4.4 violation: 6 non-L0 violations (was 7), 8 for the tampered report (was 9). The expected demo output and counts in `REVIEWING.md`, `examples/README.md` and `pypi/README.md` are updated (PyPI metadata for 1.0.0 is frozen; the README change applies to the next release), and the bundled example copies are re-synced with `pypi/sync_bundle.py`.
- **Author metadata.** `CITATION.cff` and `.zenodo.json` list Bo Chen (The University of Hong Kong) as the second author, matching `paper.md`, with the independent-validation role noted in the abstract/description; the published v1.0.0 Zenodo record's creators remain the two it was archived with.
- **Window-class wording.** `README.md` and `TECHNICAL.md` no longer describe reports without `window_class` as "unclassified": the validator flags a measured report that omits the field under Protocol v1.2 §4.4.4 (no grandfather clause; schema-valid at best), and only the regression tool's skip (exit 2) leaves it unscored. `REVIEWING.md`'s release-provenance section now counts 50 files differing from `schema-1.4-r14` (adds `tests/test_packaging.py`) and notes the composite action SHA pins.

## JOSS pre-submission audit fixes (2026-12-26) — docs and metadata, one provenance URL string

Fixes from the JOSS pre-submission audit. No measurement logic, schema or validator change: `schema/energy.schema.json` (`026f2ca8…`), `tools/validate.py` (`db0763af…`) and the pinned container image digest are untouched, and pytest stays at 366 tests.

- **Python floor.** `QUICKSTART.md`, `CONTRIBUTING.md`, `quickstart.sh` and `autodl/00_setup.sh` now say Python 3.10+ (the package's `requires-python` floor) instead of 3.9.
- **Schema 1.4 report examples.** `QUICKSTART.md` (the "what you get" excerpt and the "Key fields in `energy.json`" table) and `TECHNICAL.md` (core fields, output example, power-trace section) now use the schema 1.4 structure — `results.total_energy_joules`, `results.tokens_generated`, `results.energy_per_token_mj` (millijoules per generated token, == J per 1000 tokens), `measurement.window_class`, `quality.value` / `quality.fp16_value`, `power_trace.files[]` entries — instead of the pre-1.4 flat names (`total_energy_j`, `tokens`, `perplexity_fp16`, …).
- **Broken cross-reference.** "the paper's Section 3.8" (no such section exists) replaced by "the software paper's *Validation and testing* section" in `README.md`, `pypi/README.md` and the `tools/demo.py` docstring.
- **Provenance code URL.** `entrypoint.py` now writes `provenance.code` as `https://github.com/hongping-zh/ecocompute-mlcube` (was the old `ecocompute-ai` repository); the same URL is corrected in the four example reports and two test fixtures. Archived dataset reports keep the URL they were written with.
- **SBOM and license metadata.** README's SBOM note now matches the release assets (`sbom.cdx.json` ships with r3, r6–r14 and the archival `v1.0.0`; r1, r2, r4 and r5 did not). `NOTICE` and the README License section state that the EcoCompute datasets are CC BY 4.0, and `NOTICE` lists the decode-only layer v1.0.0 DOI (`10.5281/zenodo.25403148`).
- **Paper metadata.** `paper.md`: `date: 26 December 2026`; Hongping Zhang marked `corresponding: true` in the YAML; the external-layer sentence no longer calls co-author Bo Chen an external contributor ("two external contributors and co-author Bo Chen"); the Acknowledgements no longer call the three V100S runs `protocol-conformant` — they are schema 1.3 legacy generation-window reports, schema-valid but not protocol-conformant under the current validator.
- **V100S status wording.** `README.md`, `CONTRIBUTING.md`, `REVIEWING.md` and `paper.md` describe the three `@OliverYanghoo` V100S reports with their re-graded status (schema 1.3, legacy generation-window; `schema-valid` with one Protocol v1.2 gap — `measurement.window_class` — under `schema-1.4-r14`).
- **REVIEWING.md provenance section.** The `main` versus `schema-1.4-r14` paragraph is refreshed from the actual `git diff --name-only schema-1.4-r14`; it notes that `entrypoint.py` differs only in the `provenance.code` URL string and that `tools/demo.py` / `tools/doctor.py` carry text-only changes, while `schema/`, `tools/validate.py`, `adapters/`, `Dockerfile*`, `requirements*.txt`, `requirements.lock.txt` and `mlcube*.yaml` remain identical and the two pinned digests are unchanged.
- **PyPI bundle.** `pypi/sync_bundle.py` re-run: `tools/demo.py`, `NOTICE` and the two bundled example reports are re-synced into `pypi/`.

## JOSS submission polish (2026-12-22 – 2026-12-23) — docs-only, no runtime change

- **AI-usage disclosure** (`a1d08cc`, `29099de`, `acc991d`, `d6b9b8c`). `paper.md` gains a full AI-usage disclosure (Hongping Zhang — five roles; Amarjith Sah; Bo Chen's statement pending), the narrative is trimmed to ~1,170 words, and the WorkBuddy coding-helper clause is added. `docs/ai-usage.md` archives the full inventory behind the disclosure (`d451942`), including local coding-assistant sessions, the four unmerged `Coding Helper` branch commits in the r14 window, the corrected dependabot wording (6 merged, 10 branch commits in total), a 21-merge-commit note, and Sah referred to by GitHub handle.
- **Bibliography** (`a96f890`, `74484b7`). `paper.bib` gains the decode-only layer v1.0.0 entry, its title mirroring the Zenodo record, and the external-observations citation is split accordingly.
- **CI** (`b0160a8`). dependabot bumps of the Python base image are ignored — 3.10 is the version floor (#65).

## README first-screen cleanup (2026-12-21) — docs-only, no runtime change

`README.md` now opens with the 30-second demo link alone, followed by the star
call-to-action and the badge row; the free-Colab T4 caveat (`cooldown_converged:
false`, directional only) moved from the first screen down to just after the
"What we found" line, and the quickstart / Colab links moved into the 30-second
demo section. `tools/demo.py`'s docstring no longer calls `jsonschema` the only
dependency (it is optional; a bundled stdlib checker covers the shipped schema)
and labels the re-computation clauses `4.7.5/4.7.6` without a stale protocol
version. `pypi/check_package.py` gains doc-drift checks (PyPI command and badge
in README, optional-jsonschema wording in the demo docstring). No code, schema
or validator change; pytest stays at 366 tests.

## PyPI package `ecocompute-mlcube` 1.0.0 (2026-12-21) — packaging only, no runtime change

`pipx run ecocompute-mlcube demo` now runs the 30-second verification demo with
no clone and no dependencies (Python 3.10+). The new `pypi/` source tree
publishes `ecocompute-mlcube` 1.0.0 on PyPI (PyPI rejects the bare name
`ecocompute` as too similar to the unrelated existing project `eco-compute`):
the distribution installs the console script `ecocompute` (plus the
`ecocompute-mlcube` alias) with `demo`, `validate` and `doctor` subcommands
wrapping `tools/demo.py`, `tools/validate.py` and `tools/doctor.py`; the schema
and the two trace examples are bundled byte-identical (sync-checked by
`pypi/sync_bundle.py --check`); `tools/demo.py` and `tools/doctor.py` closing
hints now also name the PyPI invocation; README's 30-second demo leads with
`pipx run ecocompute-mlcube demo`. **No runtime change**: `tools/validate.py`
(`db0763af…`), the schema (`026f2ca8…`) and the container image digest are
untouched, and the pytest suite stays at 366 tests. CI gains a `pypi-package`
job: bundle-sync, metadata and CLI checks (`pypi/check_package.py`), sdist +
wheel build, `twine check`, and clean-venv installs of both wheel and sdist.

## Protocol v1.2 archived (2026-12-19) — docs-only, no runtime change

The normative EcoCompute Protocol v1.2 text is archived on Zenodo: version DOI
`10.5281/zenodo.25410365`, concept DOI `10.5281/zenodo.25410364`. No container
code, schema (`026f2ca8…`) or validator (`db0763af…`) changed; 366 tests pass.
`README.md` (Provenance), `TECHNICAL.md`, `.zenodo.json` (related identifier for
future deposits), `paper.md`/`paper.bib` and `CITATION.cff` now cite the DOI.

## v1.0.0 (2026-12-19) — archival software release for the JOSS submission (runtime = schema-1.4-r14)

First plain-version release: one software version number for the archival
record and the JOSS paper. **No runtime change**: container code,
`schema/energy.schema.json` (`026f2ca8…`), `tools/validate.py` (`db0763af…`)
and the pinned container image digest (`sha256:04667168…`) are identical to
`schema-1.4-r14`. 366 tests pass. Zenodo version DOI: `10.5281/zenodo.25402564`
(concept DOI `10.5281/zenodo.23974825`). The `v1.0.0` tag is the frozen
submission tree; the version DOI is synced into `CITATION.cff`, `README.md`,
`paper.md`/`paper.bib`, `NOTICE` and `.zenodo.json` in the follow-up commit on
`main`.

- **JOSS submission files.** `paper.md` and `paper.bib` (Summary, Statement of
  need, State of the field, Software design, Validation and testing, Research
  impact statement, Author contributions, AI usage disclosure,
  Acknowledgements, References) and `REVIEWING.md` — a no-GPU review path (366
  CPU tests, reference validator outputs, `Dockerfile.cpu` + MLCube contract,
  L0 demo).
- **Metadata fixes.** `CITATION.cff` gains `version: 1.0.0`,
  `date-released: 2026-12-19` and `doi`; the `.zenodo.json` description is
  refreshed and its `references` related identifier points at
  `hongping-zh/ecocompute-mlcube` (was `ecocompute-ai`); `NOTICE` lists the
  correct dataset DOIs (`10.5281/zenodo.19647289` concept,
  `10.5281/zenodo.24709376` v1.2.0, `10.5281/zenodo.19647290` v1.1.0), the
  repository URL and the software DOI (was `10.5281/zenodo.21066652` /
  `ecocompute-ai`); README wording moves from Protocol v1.1 to Protocol v1.2
  (validator profile `v1.1-core` explained), the provenance DOIs are corrected
  (no longer the r7 record as "current"), and the stale "not yet archived" note
  is replaced.
- **Issue template.** The Colab contact link is pinned to the
  `site-2026-12-17b` tag and no longer claims the notebook produces "the same
  energy.json": it measures the decode-only window only, and decode-only
  reports are not comparable with legacy generation-window anchors.
- **Image pin unchanged.** A `v*` tag triggers `publish-image.yml`, which
  builds a fresh manifest from the `v1.0.0` commit (distinct image ID,
  identical runtime code/schema/validator); the reproducible measurement image
  remains the r14 digest `sha256:04667168…`.
- **Correction to the r14 notes below.** r14 was archived on Zenodo:
  `10.5281/zenodo.25322789` (version label `schema-1.4-r14`). The sentence
  "No new Zenodo deposit was created for r14" and the claim that the latest
  software record is r11 are wrong. Earlier software version records: r12
  `10.5281/zenodo.25266218`, r13 `10.5281/zenodo.25314155`;
  `10.5281/zenodo.25240683` (label `run-v5`) archives r11 together with run-v5.

## schema-1.4-r14 (2026-12-17) — Protocol v1.2: machine-readable window class and protocol_version

Release over r13 with no schema version bump: `schema_version` stays
`ecocompute-energy/1.4`, while the report schema and validator advance
additively (`026f2ca8…` / `db0763af…`, full hashes in TECHNICAL.md "Pinned
artifacts" and on the release page) and the container fixes the decode-loop
off-by-one, declares `protocol_version: "ecocompute-protocol/1.2"`, aligns
`--prefetch` with the site curve's window class, and enforces release-pin
integrity. 366 tests (was 352 at r13). Archived on Zenodo:
`10.5281/zenodo.25322789` (version label `schema-1.4-r14`).

- **Machine-readable window class.** `schema/energy.schema.json` adds the
  optional `measurement.window_class` enum (`legacy-generation-window` /
  `decode-only`; Protocol v1.2 §4.4). The validator requires the field for
  every measured report: missing fails closed as a protocol violation, and a
  value outside the enum is schema-invalid; `measurement.window_note` prose can
  never substitute for it.
- **Container writes the class.** Measured runs declare `decode-only`. The
  no-GPU reference path declares `legacy-generation-window`,
  `reference_estimate()` returns that class, and `measurement.window_note`
  says explicitly that the values come from the legacy generation-window
  curves. The released `schema-1.4-r13` image and assets predate the field and
  carry only the prose decode-only note.
- **Regression tool refuses cross-class grading.** `tools/check_regression.py`
  grades only reports declaring `legacy-generation-window` with
  `window: "generation"`; `decode-only` or unclassified reports are skipped
  with exit code 2 instead of being compared against anchors fitted under
  another window.
- **Strict 10 Hz unchanged.** The achieved-rate floor remains strict: a
  sidecar at 9.98 Hz behind a declared 10 Hz is reported as nonconformant
  (§4.1.2). That is the protocol's intended verdict, not a tolerance to relax.
- **Protocol v1.2 (site edition).** The normative text is published at
  quantenergy.tech (decode-only default, required `window_class`); the archived
  Protocol v1.1 (Zenodo `10.5281/zenodo.22958675`) remains the historical
  reference for legacy generation-window reports. The site-edition v1.2 has no
  separate protocol-document DOI yet; the software release carrying it is
  archived on Zenodo as `10.5281/zenodo.25322789` (earlier software version
  records: r12 `10.5281/zenodo.25266218`, r13 `10.5281/zenodo.25314155`;
  `10.5281/zenodo.25240683`, label `run-v5`, archives r11 together with
  run-v5).
- **Decode count off-by-one.** The prefill logits produce the first greedy
  token, so a 256-token decode now starts from that seed and performs 255
  cached forward passes instead of 256 (previously a 256-token request
  generated 257 tokens while recording 256). The returned generated count is
  now exact for every positive token count, including single-token decodes;
  an unrecognised KV-cache type raises `TypeError` instead of being returned
  unrewound.
- **`--prefetch` names the site curve's window class.** The prefetch notice now
  prints the estimator response's `window_class` (or `unknown` if absent) and
  emits an explicit warning when the site's legacy generation-window prediction
  is not directly comparable with the container's decode-only measurement,
  instead of presenting them as a like-for-like pair.
- **Reports claim their protocol version.** Top-level `protocol_version` is now
  an optional schema field matching `ecocompute-protocol/MAJOR.MINOR`; the
  container writes `ecocompute-protocol/1.2` on every report. The validator
  enforces Protocol v1.2 §4.4.5: a measured `decode-only` report MUST declare
  `protocol_version` `ecocompute-protocol/1.2` or later (missing or older fails
  closed; a malformed value is schema-invalid), while legacy v1.1 reports may
  omit the field.
- **Release pin integrity.** `quickstart.sh` now defaults `ECOCOMPUTE_REF` to
  `schema-1.4-r14` (matching its digest-pinned image), and its `--help` header
  and `QUICKSTART.md` name that digest instead of the stale r12 `b8b1e857…`.
  `tools/check_release_pins.py` now also verifies that the active image digests
  in `quickstart.sh` and `run.sh` agree, every digest prefix in current-facing
  docs matches, the quickstart default ref is the release tag, and (when the
  tag is fetched locally) the tag tree carries the same pins. `run.sh`'s
  comment no longer claims the published quickstart defaults to `:latest`;
  both default to the digest-pinned r14 image. The published
  `schema-1.4-r13` tag tree (`98c0ae0`) is an explicit documented historical
  exception: it still carries the r12 digest and `main` ref, while follow-up
  commit `ff45355` pinned the r13 digest and supplied the uploaded release
  assets; published tags are never moved. `CONTRIBUTING.md` now requires
  verifying the tag tree and uploading assets from the same recorded commit.
- **Tests.** Fixtures and examples declare the class; new tests cover missing,
  invalid, decode-only and legacy-generation-window cases in the validator and
  regression tool, plus the container and no-GPU paths.
- **Pinned artifact hashes.** `schema/energy.schema.json` moves from `094bec15…`
  to `026f2ca8…` (additive `measurement.window_class` enum and
  `protocol_version` pattern); `tools/validate.py` moves from `e45dc4fb…` to
  `db0763af…` (requires `window_class` for measured reports and
  `protocol_version` 1.2+ on decode-only reports). The published `schema-1.4-r14`
  image is `ghcr.io/hongping-zh/ecocompute-mlcube@sha256:04667168955463e3e0d6cb078c741e1e6956c8f0c258326fc9581b3b45d6529e`:
  CI built it from the release commit `eb59786` (run 50018242479), the tagged
  follow-up commit pins that digest (tag `schema-1.4-r14`), and a tag-triggered
  build from the follow-up commit is a distinct manifest with identical runtime
  code, schema and validator.

## schema-1.4-r13 (2026-12-17)

Patch release over r12 with no schema change: `schema_version` stays
`ecocompute-energy/1.4` and `schema/energy.schema.json` is byte-identical
(`094bec15…`). The release closes the measurement-window difference between
`main` and the published container: the `schema-1.4-r13` image and quickstart
assets measure decode-only, while r12 and earlier assets remain legacy
generation-window runs in a separate comparability class. It also collects the
H1–H5 review fixes, the NVML/pin-matrix follow-ups and M1–M6.

- **Portable `run.sh` (bash 3.2).** The one-liner wrapper no longer uses bash
  4-only syntax (`declare -A`, `${var,,}`, `${var^^}`, here-string): the model
  map is a `case` lookup, case conversion uses `tr`, and `--dry-run` still
  exercises the parser. macOS `/bin/bash` 3.2 can run it.
- **Strict 10 Hz achieved-rate floor.** `tools/validate.py` no longer applies a
  5% engineering tolerance to sidecar timestamps: an achieved rate below
  10.0 Hz (e.g. 9.8 Hz behind a declared 10 Hz) violates 4.1.2, matching the
  protocol. `tools/validate.py` moves from r12's `df5b2d55…` to `e45dc4fb…`;
  `TECHNICAL.md` records the r13 hash next to the r12 release validator hash.
- **Schema-checker parity.** Regression tests compare the container's built-in
  schema check (`entrypoint._check_against_schema`) with the standalone
  validator's (`validate._builtin_schema_errors`) on the shipped fixture,
  keyword mutations and an unknown-keyword schema, so the two fallbacks cannot
  drift independently.
- **No deprecated `utcnow()`.** `provenance`/report timestamps use
  `datetime.now(timezone.utc)` and keep the `...Z` suffix.
- **CI hardening.** External GitHub Actions are pinned to commit SHAs with
  version comments and workflows declare a read-only top-level `permissions`
  block; shellcheck now covers `run.sh` too.

- **H1 decode-only measurement window.** `entrypoint.py` now prefills the
  prompt once per arm outside the power-sampler window and each measured
  iteration decodes 256 tokens from the cached KV prefix (rewound to the prompt
  length between iterations) instead of re-running a full prompt prefill inside
  every measured `generate` call. `measurement.window_note` / power-trace
  window notes state the decode-only window. The v1.1.0 anchors and the
  r12-and-earlier assets remain legacy generation-window runs (per-iteration
  prefill included); the `schema-1.4-r13` image and quickstart assets carry
  the decode-only window, and 2048-token decode-only runs are a separate
  comparability class until reference curves are refreshed. `TECHNICAL.md`,
  `CONTRIBUTING.md`, `docs/backends.md`, README and QUICKSTART updated
  accordingly.
- **H3 `gpu_arch` defaults to `auto`.** Calling `entrypoint.py` directly
  without `--gpu_arch` (or without a parameters file) now resolves the
  architecture from NVML via `resolve_arch()` instead of silently labeling any
  NVIDIA card `blackwell`; regression tests cover the default and the
  resolved report.
- **H4 release wording.** Current-facing copy no longer calls a release
  immutable: it is tag-pinned, checksum-verified, and any asset re-upload is
  recorded in the release notes; same-release `SHA256SUMS` detects transfer
  damage, while the digest hard-coded in `run.sh` is the anchor.
- **H5 `quickstart.sh` updates in place.** An existing checkout is fetched and
  checked out to `ECOCOMPUTE_REF` by comparing commits (`HEAD` vs
  `FETCH_HEAD^{commit}`, so detached tag checkouts work), never deleted or
  recloned; a non-git `ECOCOMPUTE_SRC` stops with guidance instead of being
  removed with `rm -rf`. Venv and model caches inside the checkout survive.
- **NVML active-device UUID preference (issue #52 follow-up).**
  `nvml_active_handle()` now resolves torch's logical `cuda:0` UUID
  (`torch.cuda.get_device_properties(0).uuid`) through NVML
  `nvmlDeviceGetHandleByUUID` before falling back to the first
  `CUDA_VISIBLE_DEVICES` entry. That covers mixed-GPU hosts using the default
  `CUDA_DEVICE_ORDER=FASTEST_FIRST` or containers where NVML index 0 is not
  torch's device. The base fix (`614676c`: follow the first visible entry and
  fail loudly on an unresolvable value) is unchanged; mocked tests cover UUID
  preference, bytes-only pynvml and fallback.
- **Pin matrix (`pin_matrix.json`, `requirements-cu126.txt`).** Documented
  compatibility tiers: `cu13-reference` (published image: torch 2.13.x /
  CUDA 13.0, bitsandbytes 0.43.3) and `torch2.7-cu126` (native torch 2.7.x /
  CUDA 12.6, bitsandbytes 0.46.0; every other pin equals the reference).
  `tools/pin_matrix.py` selects a tier from the host torch/CUDA build, and
  `autodl/00_setup.sh` installs the matched tier's non-torch pins directly
  instead of installing a reference bitsandbytes that cannot load on that
  stack. Non-reference tiers remain honestly `matches_reference_pins: false`
  with `differs_from_reference_pins: ["bitsandbytes 0.46.0 != 0.43.3"]`;
  schema and report fields are unchanged.
- **Pinned artifact hashes.** `schema/energy.schema.json` stays at `094bec15…`
  (unchanged from r12); `tools/validate.py` moves to `e45dc4fb…` (full hashes
  in TECHNICAL.md "Pinned artifacts" and on the release page). Tests: 352
  total (was 312 at r12).
- **Image and pinned assets.** The tag-triggered image build on `98c0ae0`
  succeeded as-is and published
  `ghcr.io/hongping-zh/ecocompute-mlcube@sha256:7a121484b95a912f5e03bcb298ebeda776dc4b531b7cbe87f448b48dcf49fb7d`
  (tag build pushed as `:sha-98c0ae0` and `:0.1.0`; the concurrent
  main-branch build of the same commit pushes `:latest`, a distinct
  manifest built with a different provenance label, so pin the digest).
  This follow-up commit pins the digest in `quickstart.sh`,
  `run.sh`, README, QUICKSTART, TECHNICAL and `tests/test_packaging.py`;
  the `schema-1.4-r13` release assets `quickstart.sh` and `run-v7/run.sh`
  are taken from it (schema, validator and runtime code are unchanged
  from the tag; the published tag tree itself is not moved and still carries
  the r12 digest and `main` ref — see the Unreleased release-pin note). `sbom.cdx.json` is regenerated from the unchanged
  `requirements.lock.txt` (identical bytes to r8/r11/r12 by design).

## schema-1.4-r12 (2026-12-16)

Release over r11: the first tagged `schema-1.4-r12`, collecting the post-r11
fixes that were on `main` plus the r12 verification tightening. 1.3 reports
remain valid.

- **Validator: the basis-relabel bypass is closed.** The measured-report checks
  (4.1.4 provenance, 4.2 same-session FP16 baseline, 4.7.7 headline chain) all
  hung on `results.basis == "measured"`, and `measurement_source: "direct-nvml"`
  paired with a non-measured basis was not itself a violation. A report could
  therefore shrink `energy_per_token_mj` 10x, restate `vs_fp16_energy_pct` to
  match, flip `results.basis` to `interpolated` (optionally also relabelling
  `measurement_source` as a dataset fallback), and return `protocol-conformant`
  with 0 violations. Now:
  - §4.1.4 is two-way — `basis: measured` requires `measurement_source:
    direct-nvml` and vice versa — and protocol conformance is reserved for
    measured reports: any non-measured `results.basis` is schema-valid at best.
  - 4.1.1 and 4.2 key off a measured provenance claim (`basis: measured` or
    `source: direct-nvml`), not the bare `basis` label.
  - The 4.7.7 headline chain requires all three fields on a measured claim and
    still closes the arithmetic whenever those fields are present, whatever
    the labels say.
- **Schema 1.4 (`ecocompute-energy/1.4`).** `schema_version` enum gains
  `ecocompute-energy/1.4` (1.3 reports remain valid; the conditional schema
  rules accept both) and the `sample_rate_hz` fractional-number relaxation is
  now a released schema change rather than an unversioned edit on `main`. The
  validator, not the schema, still enforces the 10 Hz floor.
- **Validator: full-L0 per-arm targets (schema 1.4 / r12).** Changing a sidecar
  `stream` to `whole_run` or deleting the `stream` field used to disable both
  the 4.7.7 integral↔headline link and the 4.1.2 achieved-rate check while the
  report stayed conformant: the headline chain still existed, but no file was
  required to prove the total came from it. Now a measured report carrying a
  `power_trace` block must name a complete full-L0 `stream: "measure_window"`
  entry (`sha256`, `bytes`, `sample_window`, `integral`) for each required arm
  — `primary`, plus `fp16_baseline` when an FP16 comparison is claimed.
  Relabelling the primary sidecar as `whole_run` (or dropping `stream`) is a
  §4.7.2 violation, schema-valid at best; any partial L0 claim must carry all
  four fields; an FP16-only run needs only the primary target, and a measured
  report without a `power_trace` block stays conformant.
- **`dataset-eligible` requires verifiable sidecars.** The profile now
  recomputes each declared sidecar's sha256 over the bytes on disk, checks the
  declared `bytes` against the file size, and requires a complete full-L0
  `measure_window` sidecar per required arm. A self-contained fixture without
  L0 fields, a missing CSV, a tampered CSV or a lying byte count no longer
  earns `dataset-eligible`; a dict-only caller without the report directory
  gets the unverified violation instead of a pass.
- **Four weak checks closed** (none gated on the declared `basis` label):
  - §4.7.9 power/throughput self-consistency: when `avg_power_watts`,
    `throughput_tokens_per_s` and `energy_per_token_mj` are present (or the
    `fp16_*` baseline triple), `power / throughput × 1000` must reproduce the
    stored per-token headline within stored rounding.
  - §4.6.5 thermal sanity: `thermal.temperature_peak_c` cannot be below any
    recorded start, steady or end temperature, whatever `thermal.basis` says.
  - §4.3.2 `engine.model_format` participates in no-relabelling: a foreign
    quantized format (GGUF/GGML/GPTQ/AWQ/FP8/int4/int8/…) or the other
    bitsandbytes width contradicting `workload.precision` is a violation; a
    `Q4_0` run needs an artifact naming `q4_0`; `FP16` with e.g. `gguf-f16`
    stays allowed.
  - §4.5.5 quality block: a measured block's `value` must equal `exp(mean_nll)`
    within rounding, `delta_vs_fp16_pct` must follow from `value`/`fp16_value`
    (recorded together; a non-FP16 run without the pair needs `delta_note`),
    `tokens_evaluated`/`windows`/`seq_len` must be positive integers and the
    corpus must carry `name`/`bytes`/`sha256`; an `unavailable` block must
    record `error` and leak no measured numbers.
- **Container `REFERENCE` per-card fits.** `entrypoint.py` now carries the
  published per-card delta fits for the Ada RTX 4090 (NF4, INT8) and RTX 4090D
  (NF4), matched against the NVML product name and used for no-GPU fallbacks
  ahead of the pooled class curve (`RTX 4090 D` is not swallowed by `RTX 4090`);
  unknown cards fall back to the class curve and FP16 absolute energy stays
  class-level. The measured range of the chosen fit grades interpolation vs
  extrapolation.
- **Post-r11 container fixes carried into this release.** The image ships
  `tools/validate.py` (so `entrypoint.py validate` works inside the image);
  the built-in stdlib schema checker covers `pattern`, `minLength`, `allOf`,
  `if`/`then`/`else` and refuses unknown assertion keywords; the base image is
  CUDA 13.0.3 / Ubuntu 24.04 matching the cu13 lock; `doctor.py` reports an
  empty NVML device list gracefully; `quickstart.sh` accepts
  `ECOCOMPUTE_BATCH_SIZE` and defaults to a digest-pinned image; sidecar
  grading runs on every readable sidecar whatever its `stream`, and
  `dataset-eligible` requires listed files to exist.
- **Fixtures, examples and docs.** `tests/fixtures/conformant-v1.1.json` and
  `examples/energy.measured.illustrative.json` are schema 1.4 with real
  synthetic full-L0 sidecar CSVs (`power_trace_measure.csv`,
  `power_trace_fp16_measure.csv`); the old digest-less fixture CSVs are gone.
  `tests/data/curves.snapshot.json` carries the `per_card` curves and the
  drift test compares per-card predictions. Repeat-run copy no longer claims
  "~2 minutes": a run takes several minutes because each arm may wait up to
  240 s of enforced cooldown. `tools/check_release_pins.py` tracks the
  `schema-1.4-rN` train.
- **Pinned artifact hashes.** `schema/energy.schema.json` moves to
  `094bec15…`; `tools/validate.py` moves to `df5b2d55…` (full hashes in
  TECHNICAL.md "Pinned artifacts" and on the release page). Tests: 312 total
  (was 285 at r11).
- **Image and pinned assets.** The tag-triggered image build on `e22d9a9`
  failed on a latent Dockerfile bug (`useradd --uid 1000`; Ubuntu 24.04
  already ships uid 1000); fixed in `b47a367` without moving the tag, and
  the r12 image was built from that fix:
  `ghcr.io/hongping-zh/ecocompute-mlcube@sha256:b8b1e8571e59343a9b503fa26ccc1bdd58c4c8d0e19210b6cb0e35724de91f3e` (pushed as
  `:sha-b47a367` and, at build time, `:latest`; `:0.1.0` remains the r11
  image, so pin the digest). This follow-up commit pins the digest in
  `quickstart.sh`, `run.sh`, README and QUICKSTART; the `schema-1.4-r12`
  release assets `quickstart.sh` and `run-v6/run.sh` are taken from it
  (schema and validator are unchanged from the tag).

## schema-1.3-r11 (2026-12-15)

Patch release over r10, no schema change: the report schema and
`schema_version` (`ecocompute-energy/1.3`) stay as r10 published them; the
container, the validator and `tools/check_regression.py` stop contradicting
themselves on the cases below.

- **`tools/check_regression.py` no longer divides by a null `Nstar`.** r9
  published ampere/NF4 as a degenerate fit (`Nstar: null`, `S: 0`: dE is the
  constant `A`). `predict()` divided by `Nstar` unconditionally and raised
  `TypeError: unsupported operand type(s) for /: 'float' and 'NoneType'` on a
  real A800/NF4 report (the same bug fixed in `tests/test_reference_sync.py`
  when r9 landed was missed in `tools/`). A null `Nstar` now returns `A`,
  matching `reference_estimate()`. `tools/check_regression.py`'s hash moves
  with this release.
- **A cooldown that did not run is `cooldown_converged: null`, not `false`.**
  `cooldown_to_idle()` returned `converged: False` when no wait could run —
  the idle-reference probe read no power, or `--cooldown_max_s 0` — and the
  r10 validator graded `false` as a timed-out cooldown, so a transient probe
  failure turned an otherwise clean measurement into a non-conformant report.
  `false` is now reserved for a wait that ran and did not reach idle. "Not
  run" records `cooldown_s: 0` with `cooldown_converged: null` (the schema's
  "no enforced wait ran" state; the baseline arm's pair travels the same way
  in `results.fp16_cooldown_converged`) and the session note discloses why
  (`no idle reference could be sampled before the session`, or
  `cooldown disabled (--cooldown_max_s 0)`).
- **The session note no longer contradicts an already-idle card.**
  `thermal_session_note()` keyed on `waited_s` truthiness, so the common
  "card already at its idle reference, 0 s waited, converged: true" case was
  written as "no enforced inter-arm cooldown wait ran … a disclosed
  deviation". It now reports the enforced cooldown finding the card idle.
- **Validator: explicit `cooldown_converged: null` is honest when disclosed.**
  On a randomized measured arm an absent `cooldown_converged` is still a
  violation ("not recorded") and `false` is still a timed-out cooldown; an
  explicit `null` is accepted only with `cooldown_s: 0` and a `thermal.note`
  that discloses the missing cooldown, and a `null` with a positive
  `cooldown_s` is flagged as self-contradictory. `tools/validate.py`'s hash
  moves with this release; the schema is unchanged (`8546a969…`), and every
  `schema-1.3-rN` pointer names r11. Tests: +7 (257 total).

## schema-1.3-r10 (2026-12-14)

- **The declared sample rate is now the achieved rate, without integer
  rounding.** `_report_sample_rate_hz` used `int(round(min(rates)))`, so a
  host that achieved 9.6 Hz declared 10 and passed 4.1.2's floor, while a
  9.4 Hz host declared 9 and the report failed schema validation as a
  container defect. The report now declares the measured value (3 decimals)
  and the schema accepts a fractional `sample_rate_hz` (the validator still
  enforces the 10 Hz protocol floor). A sub-floor run is a schema-valid,
  protocol-nonconformant report, not a schema failure.
- **`temperature_peak_c` is a sampled peak.** The sampler reads NVML
  temperature alongside power at every tick; the block reports the maximum
  over the in-window readings (plus the start/end reads), not just
  max(start, end), which could miss a spike that cooled before the end.
- **Per-arm cooldown is persisted.** `thermal.cooldown_*` describe the
  primary arm; the FP16 baseline arm's enforced cooldown is now recorded in
  `results.fp16_cooldown_s` / `results.fp16_cooldown_converged`, so the r9
  claim that the thermal record is per arm holds in the report itself.
- **Validator closes the 4.6.2 and headline holes.** A measured report with
  `energy_per_token_mj: null` now violates 4.7.7 (previously it skipped the
  chain); a randomized measured arm must record `cooldown_converged`
  (missing or false is a 6.2 violation) and a non-empty session note
  (seed/sequence); a false baseline cooldown is flagged too. Pre-r9
  fixed-order reports (which predate the field) keep their fixed-order
  grading.
- **`quickstart.sh` propagates the container's exit code.** Under `set -e`
  the native path aborted on exit 3 before printing the summary, and the
  docker path treated 3/4/5 as a container-start failure and retried
  without the GPU, overwriting a valid measured report with a
  dataset-derived one. Now 0/3/4 summarize and exit with the same code, 5
  warns and exits 5, and only docker's own 125-127 trigger the no-GPU
  retry. `ECOCOMPUTE_POWER_TRACE=1` exposes `--power_trace`.
- **Docs:** the NVML outage note is five consecutive failed reads
  (≈0.33 s at the 15 Hz pacing, not 0.5 s), and the pipeline description
  no longer says the sampler runs at 10 Hz.

## schema-1.3-r9 (2026-12-14)

- **Protocol 4.6.2 is now behaviour, not a footnote: randomized arm order +
  enforced cooldown.** The container used to run a fixed order (target, then
  FP16) with `cooldown_s: 0`, so the *reference implementation* of the
  protocol graded rung-2 while its own default report broke a MUST it
  defines. `run` now draws the arm order from a recorded seed (`--arm_seed`
  replays a session; both orders occur), samples the card's idle reference
  before the first arm, and before **every** arm polls power/temperature
  back to that reference (margins 6 W / 5 °C, poll 2 s, capped by
  `--cooldown_max_s`, default 240 s). The thermal block records the outcome
  per arm: `cooldown_s` is the actual wait, the new optional
  `cooldown_converged` records whether the card got back to idle (a
  timed-out wait is `false`, not hidden), and `arm_order` is `randomized`
  with the seed and sequence in `thermal.note`. `--arm_order fixed` keeps
  the old order as an explicitly disclosed 4.6.2 deviation. Steady state is
  still never claimed (`steady_state_reached: false`, 4.6.4). Additive and
  optional: `schema_version` stays `ecocompute-energy/1.3`, and the
  unavailable path records `cooldown_converged: null`. `--share` overlay
  payloads now also carry `bnb` and `torch`, so the site can tell a
  same-stack point from a cross-stack one instead of scoring both alike.
- **The inert Ampere Nstar is gone; the drift check now compares answers.**
  The r8 fix had synced `entrypoint.REFERENCE` and
  `tests/data/curves.snapshot.json` to the published `Nstar = 200.0` on a
  curve whose `S = 0` makes that parameter inert — a value no consumer could
  distinguish from a hand-typed one. The published curve now ships
  `Nstar: null` with `degenerate: true` (ampere / NF4), the container mirror
  follows, and `reference_estimate()` returns the constant `A` for a
  null-Nstar curve. `tests/test_reference_sync.py` no longer compares raw
  parameters: it evaluates predicted ΔE% at five sizes across `n_min..n_max`
  and requires agreement within **0.1 pp** — what the weekly check was always
  meant to protect, that the dry-run answer matches the published curve.
  Re-fits no longer need a manual hand-copy to stay green, and an inert
  parameter can no longer wedge it. The `schema-1.3-r8` assets still embed
  `200.0`; ΔE is identical (`S = 0`), and this release's assets carry the
  null form.
- **A degraded measurement can no longer pass silently as clean.** Three
  failure modes from the 2026-12 review, closed where they originate.
  (1) The generation-window sampler only set an error when it had *zero*
  samples, so a card that stopped answering mid-window produced an integral
  over the truncated stream — systematically low energy, still labelled
  `measured`. It now gives up after 5 consecutive failed reads (≈0.5 s at
  10 Hz) and the arm fails; the whole-run tracer is context, not a headline,
  so it keeps retrying (`give_up_after: 0`) and its drop count no longer
  overwrites the window sampler's — `power_trace` carries `dropped_samples`
  (tracer) and `window_dropped_samples` (window) separately, and each
  sidecar descriptor reports its own stream's count. (2) The two arms fail
  independently: an FP16 baseline that OOMs (routine for 7B on 16 GB cards)
  leaves the successful primary measurement standing, disclosed as
  `results.fp16_baseline_error`, with no vs-FP16 and no fallback substitution;
  the quantization-backend hint now runs only when the primary arm fails, so
  a baseline OOM is no longer misreported as a backend mismatch. (3) The
  measurement path's exit code is contractual: **0** measured (or
  `--dry_run`), **3** measured with a failed arm, **4** no on-device
  measurement (reference fallback — pass `--dry_run` to request the fallback
  deliberately), **5** the written report failed schema validation. Tests
  cover the mid-run outage, the tracer's retry, both per-arm failure orders
  and the drop-count separation.
- **The validator closes the headline chain and checks the achieved sample
  rate.** `total_energy_joules` was re-derivable from the measure-window
  sidecar, but nothing tied the *quoted* numbers — `energy_per_token_mj` and
  `vs_fp16_energy_pct` — to it: a probe that divided per-token energy by 10
  and recomputed vs-FP16 left the sidecar intact and still graded
  `protocol-conformant`. New §4.7.7 edge: for `basis: measured`, the report
  must carry a positive total and an integer token count, and the total must
  round to `energy_per_token_mj × tokens_generated` within the storage floor
  (5e-4 J + 5e-7 J/token). §4.1.2 now derives the achieved rate from the
  digest-verified measure-window timestamps: below 10 Hz (5 % grace) is a
  violation, and a declared rate more than 20 % above what the timestamps
  show is flagged — a 1 Hz sidecar can no longer ride a declared 10 Hz to
  `dataset-eligible`. Six new regression tests pin the probes.
- **The sampler now delivers and declares the achieved rate — §4.1.2 has a
  container side too.** Re-validating the issue #52 A800 bundle against the
  new check surfaced that the container itself had been violating the clause
  it enforces: the loop slept *after* each read, so a "10 Hz" sampler
  delivered 8.6-8.9 Hz on a real host (every pre-fix measure-window sidecar
  implies it — up to 47 stalls of ≥0.15 s per 83 s window on the A800), while
  the report echoed the *requested* 10. Pacing is now deadline-based (read
  time is absorbed into the wait, a stalled tick resyncs instead of
  bursting), the sampler paces `SAMPLE_PACE_HEADROOM` (1.5x) above the
  requested floor so scheduling jitter cannot pull the achieved rate under
  10 Hz, and `measurement.sample_rate_hz` / `power_trace.sample_rate_hz`
  record the ACHIEVED rate — the lower arm's, rounded — as the protocol
  requires. A host that cannot sustain 10 Hz now surfaces that instead of
  hiding it. Reports produced before this fix (declared 10, timestamps
  ~8.6-8.9 Hz) fail the §4.1.2 check; their energy numbers remain honest
  integrations — re-measure for L0 conformance. Three new regression tests,
  one of which pins read-time absorption against the old sleep-after-read
  shape.
- **One dataset answer: v1.2.0 (`10.5281/zenodo.24709376`).** Every
  current-facing surface now names the same dataset: `provenance.dataset_doi`
  moves to the v1.2.0 version DOI, and the seed rows behind the no-GPU
  reference curves are named separately as `provenance.reference_values_doi`
  (v1.1.0, `10.5281/zenodo.19647290`); `.zenodo.json`, `TECHNICAL.md` and the
  shipped examples follow. Historical reports and fixtures keep the DOI they
  were measured under.
- **CI expects the exit-code contract it documents.** The two no-GPU
  contract jobs (`docker run` and `mlcube run`) predate the r9 exit-code
  contract and treated the deliberate no-GPU fallback (exit 4) as a job
  failure even though the report was written and honest — main went red
  on the r9 candidate commits. Both jobs now assert exit 4 and continue
  to the report assertions; passing `--dry_run` (exit 0) would have
  hidden the contract instead of pinning it. Workflow-only.

## schema-1.3-r8 (2026-12-14)

- **Drift mirror resynced with the published curve.** `entrypoint.REFERENCE` and
  `tests/data/curves.snapshot.json` still carried `ampere / NF4 / Nstar = 89.9821`
  from before the 2026-12-13 constrained refit (published: `200.0`, with `S = 0`),
  so `ECOMPUTE_LIVE_CURVES=1 pytest tests/test_reference_sync.py` — and the weekly
  curves-drift workflow — would fail. Both now mirror the published file; ΔE is
  unaffected (`S = 0` makes `Nstar` inert on this curve). Note: the `schema-1.3-r7`
  release assets still embed the old value; this release carries the fix onto
  the train.
- **Release pointers unified; CI now enforces it.** `quickstart.sh` said r4,
  `run.sh` r6, `SECURITY.md` and `.zenodo.json` r5, while README, QUICKSTART
  and TECHNICAL said r7 — four "current release" answers in one tree, and the
  site's one-liner ended up executing the r4 quickstart. Every pointer now
  says r7, and `tools/check_release_pins.py` (run in CI) fails when they
  disagree. No release asset changed; this release carries the pointers on r8.
- **Reports keep the FP16 arm's power and throughput.** `results` gains two
  optional fields, `fp16_avg_power_watts` and
  `fp16_throughput_tokens_per_s`, so
  `vs_fp16_energy_pct = (P_q/P_fp16) × (T_fp16/T_q) − 1` can be re-derived
  and read as a power effect vs a throughput effect. Additive and optional:
  schema_version stays `ecocompute-energy/1.3`, old reports validate exactly
  as before, and the fields simply appear in newly measured reports.
- **`tools/doctor.py` — one command, plain-language prerequisite diagnosis.**
  Checks python version, NVML bindings, GPU visibility, driver, per-device
  MIG mode / power limit / SM+memory clocks, free VRAM against the smallest
  reference model, Docker, and the HuggingFace cache. Every check degrades
  to a message, never a traceback; exit 0 ready, 1 not ready, 2 the doctor
  itself is broken. MIG enabled draws a loud warning — NVML samples are per
  MIG instance and not comparable with whole-GPU runs, and the report has no
  field for the instance identity yet (candidate for the next schema
  revision, not this one).
- **`tools/demo.py` — the verification story on CPU, in seconds.** No GPU,
  no torch, no model download (jsonschema only, the validator's own
  dependency): runs the validator over the two shipped example reports and
  asserts the §4.7.5/§4.7.6 re-computation clauses are quiet on the intact
  record and fire on the tampered one. Exit 1 means a validator regression —
  the demo is built to be able to fail, not to wave everything through.
- Both are new files; the schema and `tools/validate.py` are untouched by
  them. Six tests in `tests/test_doctor_demo.py`.
- **Validator 4.7.7 fixed for two-arm reports (issue #52).** The L0 headline
  link compared every `stream: "measure_window"` integral against the primary
  `results.total_energy_joules`, so the FP16 baseline sidecar of a valid
  quantized run never matched: the default NF4 + same-session FP16 workflow
  with `--power_trace` could not validate as `protocol-conformant`. 4.7.7 now
  links each arm to its own headline — `results.total_energy_joules` for the
  primary sidecar, `fp16_energy_per_token_mj x tokens_generated` for the FP16
  one, with the mJ-quantization floor (±tokens x 0.5 µJ) made explicit so an
  honest FP16 integral passes at its stored precision while one that borrows
  the primary total still fails. Five regression tests cover the two-arm
  case, pinned to the issue's real numbers (7831.968186 J / 8665.838637 J
  over 2560 tokens). Validator-only: reports and the schema are unchanged;
  the `tools/validate.py` pin moves (TECHNICAL.md "Pinned artifacts") and
  ships with this release — Action users pinning `validator-ref`
  to `schema-1.3-r7` must bump it to `schema-1.3-r8`.
- **4.7.7 hardening after review of the fix (issue #52).** Three ways past
  the first cut, closed one by one. (1) The FP16 headline link silently
  skipped when `results.tokens_generated` was absent, `null`, `0` or
  `2560.0` (a type-strict `isinstance(int)` missed integral floats), so a
  report could drop the field and declare any FP16 integral; it is now a
  4.7.7 violation ("unverifiable"), and integral-valued floats are
  accepted rather than skipped. (2) Two stored arithmetics were unchecked:
  `tokens_generated` must equal `tokens_per_run x iterations` (4.3.2), and
  `vs_fp16_energy_pct` must follow from `energy_per_token_mj /
  fp16_energy_per_token_mj - 1` within its one-decimal storage floor
  (4.2.1) — a fabricated FP16 headline that also satisfies the integral
  floor no longer keeps a stale vs-FP16 claim. (3) More than one
  `fp16_baseline` measure-window file is rejected as an ambiguous pairing
  (7.7): one report carries one FP16 headline. Validator-only (reports and
  the schema are unchanged); five new regression tests, one rewritten;
  196 tests total. The `tools/validate.py` pin moves again.
- **NVML follows the GPU torch actually uses (issue #52, reported by
  @bochencs).** Every sampler called `nvmlDeviceGetHandleByIndex(0)`, so a
  host with `CUDA_VISIBLE_DEVICES` bound to a non-zero card measured
  physical GPU 0 — wrong name, wrong power, wrong energy, with no warning.
  `entrypoint.nvml_active_handle()` now resolves the first visible entry:
  a numeric index is taken as the physical index, a GPU/MIG UUID goes
  through `nvmlDeviceGetHandleByUUID` (str or bytes pynvml builds), an
  unset variable keeps index 0, and a set-but-unresolvable value raises so
  the measurement path records the reason and falls back honestly instead
  of sampling the wrong card. `quick_test.py` and `autodl/verify_env.py`
  import the same helper; docs/backends.md says which device is sampled.
  Mock-tested only (six tests, 202 total) — the reporter's multi-GPU
  hardware run remains the acceptance test.
- **Duration clocks are monotonic.** Every sampler trace clock, the
  generation-window wall time and the quality-probe seconds now read
  `time.monotonic()` instead of `time.time()` (ten sites in `entrypoint.py`,
  four in `quick_test.py`), so an NTP correction or a manual date change
  mid-run cannot skew sample timestamps or durations. Regression tests step
  a fake wall clock back an hour mid-run and assert the NVML and ROCm trace
  clocks stay non-negative and never run backwards.
- **The thermal flag now describes reality.** `--thermal_mode` help no
  longer promises a cooling step or a plateau detector the container does
  not implement: the flag labels the state the operator established, the
  report keeps recording `cooldown_s: 0` and `steady_state_reached: false`,
  and every measuring run prints a startup note saying the container neither
  cools the card between arms nor verifies steady state (protocol 4.6 is the
  operator's responsibility), with an extra warning when `steady` is passed
  that the label is a self-declaration.
- **Crossover claims unified with the site.** README's Blackwell bullet now
  reads fitted ≈4.8B (old stack, bitsandbytes 0.45 — those anchors are
  superseded as current-stack evidence) vs raw ≈1.8B (bitsandbytes 0.50.2
  re-test, not fitted into the curve), matching quantenergy.tech; the bench
  caption anchors the demo to the RTX 4090's per-card ≈2.7B fitted NF4
  crossover instead of the pooled Ada ≈3.7B (now published as a class
  average — the RTX 4090D does not cross within its measured 0.5–3B range).
- **One-liner wrapper re-released as run-v3.** run-v2 was cut while
  `run.sh` still pinned `schema-1.3-r4`, so `quantenergy.tech/run.sh` kept
  fetching the r4 quickstart even after the pointer unification. The source
  now pins r7 (`tools/check_release_pins.py` enforces agreement); run-v3
  ships it unchanged except the `RELEASE` line, and the site stub re-pins to
  run-v3 and its checksum.
- **Nits.** `tests/test_reference_sync.py` and its CI workflow use
  `ECOMPUTE_LIVE_CURVES` (the `ECOMPUTE_*` env-var family); TECHNICAL.md
  lists `results.fp16_avg_power_watts` /
  `results.fp16_throughput_tokens_per_s` as `results` fields instead of
  top-level blocks.
- **Pinned artifact hashes re-derived from the tagged bytes.** The r8 asset
  set is the first to pin the post-fix validator (`tools/validate.py`,
  `f5a648e0…`) and the current schema (`schema/energy.schema.json`,
  `d8830b5f…`; the two optional #55 `results` fields), alongside this
  release's `quickstart.sh`. Both values are listed under "Pinned artifacts"
  in TECHNICAL.md.

## schema-1.3-r7 (2026-11-30)

- **Q4_0 joins the `workload.precision` enum.** Protocol §4.8 admits
  non-bitsandbytes quantization labels; the schema enum catches up, first
  needed by the llama.cpp L0 records. One-line schema change —
  `tools/validate.py` is untouched by it, and all 180 tests pass unchanged.
- **4.7.5 co-location gate — path escape closed.** An absolute `files[].file`
  path (or any `..` segment) used to bypass the "sidecar sits next to the
  report" contract: pathlib drops the report directory when the right operand
  is anchored, so the digest recompute read — and certified — files outside
  the directory being validated, even with an honest digest. `tools/validate.py`
  now rejects any escaping reference (Posix/Windows absolute, drive-anchored,
  or `..` segment) as a §4.7.5 violation, ungated by a declared digest, before
  the first byte is read. This is the upstream counterpart of the bundle
  validator's §4.7.4.1 check. Both files' pins move with this release; see
  TECHNICAL.md ("Pinned artifacts") for the r7 hashes.
- **`data/coverage_matrix.csv`.** A byte snapshot of the site's published
  coverage matrix, so the site's cells recompute offline.

## schema-1.3-r6 (2026-11-24)

Bundles everything merged to `main` after r5 (2026-11-05) — this is the
release where the bitwise-recompute story becomes true of the *downloaded*
artifacts, not just of `main`.

- **L0 r7: power-trace recomputation (`§4.7.5–4.7.8`).** The validator now
  recomputes what a report claims instead of only checking shape: sha256 over
  the raw CSV bytes with truncated/tampered/missing three-way discrimination
  (4.7.5), same-order trapezoidal integration on disk (4.7.6), the
  integral→headline cross-field check (4.7.7), and sample-index coverage
  (4.7.8). Structured L0 fields: dedicated `power_trace_measure*.csv` sampler
  (`stream: measure_window`), 0-based inclusive `sample_window`, the
  `trapezoid-csv-v1` rule enum, `l0_revision: 1.3-r7` (optional, backward
  compatible). Shipped examples: `examples/accepted-trace` (recomputes clean)
  and `examples/rejected-tampered-trace` (a hash-flip caught by 4.7.5).
- **`Certificates, not proofs.`** TECHNICAL.md now states the threat model
  in Lean-adjacent terms: the sidecar is an untrusted party's certificate,
  the validator is a small standard-library-only checker, and a self-signed
  hash is zero authority — recomputation defends against accidental
  corruption and arithmetic non-self-consistency, not a malicious author.
  External anchoring (Release → Zenodo version DOI → Sigstore) is explicitly
  deferred to a future RFC; traceability is not anchoring.
- **CI exercises the real MLCube contract path** (PR #47): a
  `mlcube-contract` job runs the actual `mlcube run` flow, including a
  sabotage counter-proof (a corrupted parameters file must flip `params_b`
  to the `None` sentinel). Plus the deployment traps it fixed, now encoded
  in the workflow: `pip < 24.1` (newer pip rejects omegaconf 2.1.0's invalid
  metadata), `--log-level` at the click-group level, and `set +e` around
  redirected commands so failures are not swallowed.
- **Container identity in the report.** `provenance.code_commit` and
  `provenance.image` are baked in at build time (ARG/ENV in both Dockerfiles;
  `unavailable` when run bare). The validator checks their *shape* only
  (clause 4.5.4) — they are traceability, not an endorsement; anyone can
  rebuild an image with arbitrary values. The published image is pushed per
  commit as `:sha-<short>` and a CI assertion pins `code_commit == github.sha`.
- **Ada data convergence.** The container's internal REFERENCE matched the
  site curves frozen before the July 2026 "pool Ada cards honestly" refit
  (4090D-only, no crossover), contradicting both the site and the measured
  coverage matrix — e.g. its dry-run said +20.2% (costs energy) at 7B where
  the pooled fit and the n=2 measurement both say energy is *saved*. The
  REFERENCE now mirrors the published pooled curves (RTX 4090 + 4090D, ada
  NF4 crossover ≈3.7B, anchors to 7B, INT8 curve added).
- **Honesty pass over the narrative layer.** Downloads now say which release
  they are; backend extension is labelled interface-defined (only the CI fake
  engine is wired); the SBOM sentence matches what shipped; the data-submission
  issue template no longer claims "schema-valid is the expected verdict".
- **Exit codes de-collided.** argparse usage errors exit 64 (EX_USAGE) —
  argparse's default 2 collided with the documented schema-invalid exit 2. The change re-pinned validate.py within a day of 843366d's re-pin (d4ec5a33 → d46349b5); commit messages are point-in-time records — the authoritative pins live in TECHNICAL.md and on the release page.
- **SBOM returns.** After r4/r5 shipped without one (r3 was the last), this
  release again carries `sbom.cdx.json` (CycloneDX, generated from the
  pinned `requirements.lock.txt`), alongside `SHA256SUMS` and
  `SHA256SUMS.all`. Per CONTRIBUTING, a release without an SBOM is not
  complete — r4/r5 were, in that sense, incomplete.

## schema-1.3-r5 (2026-11-05)

- Engine identity block, token-count acceptance conditions, reference fake
  adapter (#26) — originally slated for r6, shipped here.
- AMD fallback: NVML-first cross-check for the hip-nvcc false positive (#28).
- ROCm power/temperature telemetry sampler (#31, @amarjithkumar2007-wq):
  `rocm-smi` polling with lenient 5.x/6.x JSON parsing. Mock-tested only,
  not yet wired into the measurement flow.

## schema-1.3-r4 (2026-10-16)

- PR #22 — `context_length` is real: the prompt is tiled/truncated to the
  recorded value (runs at `context_length ≠ 2048` are not directly comparable
  with dataset v1.1.0).
- PR #20 — AMD GPU (ROCm) detection: honest `measurement_source` downgrade
  with the card name, instead of an opaque NVML error.

## schema-1.3-r3 (2026-10-11)

- Supply-chain hardening: the quickstart becomes a verified release asset
  (download → `sha256sum -c` → run), the image runs non-root, `--dry-run`
  prints the whole plan. First release with `sbom.cdx.json`.

## schema-1.3-r2 (2026-09-27)

- The semantic validator stops waving reports through: every machine-checkable
  Protocol v1.1 MUST is enforced (4.1.1 NVML method, 4.1.2 ≥10 Hz, 4.2.1 FP16
  baseline per precision, 4.3.2 tokens/iterations/greedy, 4.4.1 generation
  window, 4.5.2 conformance floor, 4.6.1/4.6.2 thermal and arm-order records).

## schema-1.3-r1 (2026-09-26)

- First revision of the 1.3 report schema plus the tools that close the
  spec↔schema loop: fixed schema_version/benchmark values, ≥10 Hz sampling,
  required MUST-fields at 1.3, thermal block with honest-failure semantics.
