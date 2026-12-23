# AI usage inventory — EcoCompute-MLCube

Full AI-usage record behind the `AI usage disclosure` section of `paper.md`
(JOSS submission), following the JOSS AI usage policy: tool identification,
scope of assistance, and human verification for every generative-AI tool used
in the software, its documentation, and the manuscript. Conventional
automation (Dependabot dependency bumps, CI, shellcheck) is not generative
AI and is not listed.

Every count in this file was obtained from the repository itself and is
reproducible with the command given in the same bullet.

## 1. Devin AI (Cognition) — software engineering agent

- **Identification.** Devin (Cognition), integrated through its GitHub App.
  The app pushed its work to branches named `devin/<unix-timestamp>-<slug>`
  under this repository. The underlying model version is not publicly
  documented by the vendor and is therefore not stated.
- **Commit attribution (stated precisely because it is checkable).** The
  generated commits were committed under three commit-author names that all
  resolve to the same GitHub account (`hongping-zh`) via the same account
  email — `hongping-zh`, `yslolefollia` and `marleighcayson6697` — and each
  carries a `Co-Authored-By: Devin AI` trailer. Apart from six
  `dependabot[bot]` dependency-bump commits on `main` (not generative AI;
  four more on unmerged `dependabot/*` branches appear under `--all`),
  no commit in this repository is authored by a bot account. Verify with
  `git log --format='%an <%ae>' | sort -u` and
  `git shortlog -sne --all`.
- **Active period.** 2026-07-22 to 2026-08-21.
- **Counts.** 14 pull requests, numbered #1–#14, all merged by the
  corresponding author (`git log --format='%s' | grep 'Merge pull request #'`
  returns 21 merge commits; #1–#14 are the Devin PRs, the rest are later
  human-reviewed contributions).
  **32 commits carry the `Co-Authored-By: Devin AI` trailer**; the trailer
  string appears on 38 commit-message lines, because 24 use the capitalised
  `Co-Authored-By:` form and 14 use the lower-case `Co-authored-by:` form.
  Verify with
  `git log --format='%h' -i --grep='co-authored-by: devin ai' | wc -l`
  (returns 32) rather than counting trailer lines, which returns 38 and
  over-counts commits that carry more than one trailer.
- **Scope.** Code generation and modification: the one-command quickstart and
  Docker-to-native fallback path; environment preflight checks (bitsandbytes
  CUDA kernel check, venv interpreter guard); software provenance recording;
  the perplexity quality probe; `tools/check_regression.py`; the AutoDL
  RTX 4090D runner scripts. Test scaffolding: extensions to
  `tests/test_energy.py`. Documentation: README passages. Commit messages of
  its own trailer-tagged commits.
- **Human verification.** Every Devin pull request was reviewed and merged
  manually by the corresponding author (all 14 merge commits are authored by
  him). The regression check introduced in PR #9 grades each measured report
  against the published crossover curve. The energy-computation path was
  subsequently audited and tightened by the author: the validator
  "negative-probe hole" closure (commit `8778c42`, 2026-09-27), the
  batch-semantics audit recorded in issue #17 and commit `d9a812b`, and the
  validator/container lockstep closure of issue #29. The early PRs
  (July–August 2026) were merged after functional review rather than
  line-by-line scrutiny; in preparation for submission, all of Devin's merged
  code paths were re-audited, and the semantic gaps found in that audit were
  fixed or disclosed: per-sequence `tokens_per_run` counting under
  `batch_size > 1` (issue #17, resolved by commit `d9a812b`), the
  backend-adapter contract and engine-identity block (issue #19, resolved by
  commit `19a5cb3`), and protocol facts that were required by the validator
  but not recorded by the container (issue #24 and issue #29).

No energy or performance number in the published dataset or in the paper
originates from AI output. All scientific results come from GPU measurements
(360+ configurations across four GPU architectures) and independent third-party
replications.

## 2. Conversational AI and local coding-assistant sessions

- **Local coding-helper commits (December 2026).** Four commits from the
  `schema-1.4-r14` release-preparation window (2026-12-17: `7d4d35a`,
  `9850f2a`, `fe831e1`, `0554d1d`) carry the author identity
  `Coding Helper <coder@local>` — a local author name set by an AI
  coding-assistant session (WorkBuddy, Tencent) operating a local clone,
  with the corresponding author as committer; the identity is not a
  GitHub account. The changes (the decode-loop off-by-one fix, the
  prefetched-window-class warning, release-pin and digest integrity
  enforcement, and a `run.sh` comment correction) were verified by the
  full test suite, CI, and the release-pin checks before the `r14` tag
  was cut. Four further commits from the same sessions remain on
  unmerged work branches (`b0-docs`, `b0-validator-batch0`,
  `b1-schema-1-5`, `b2-protocol-version`; 2026-12-16/17); none is on
  `main` or in any release. Verify with
  `git log --format='%h %an <%ae> %s' | grep 'Coding Helper'`
  (returns 4 on `main`, 8 with `--all`).
- **Identification.** Other products and model versions were not
  systematically logged and are therefore not stated.
- **Active periods.** Design discussions throughout the project
  (2026-07 to 2026-11); documentation and manuscript drafting
  (2026-10 to 2026-11); collaboration on the first manuscript round
  (2026-11).
- **Scope.** Brainstorming of protocol/schema design options (advisory only —
  all design decisions were made by the corresponding author and are recorded
  with their rationale in the repository): issue #17 (batch semantics),
  issue #19 (the documented backend-extension path), issue #24 (protocol
  facts not recorded in reports), issue #29 (validator/container lockstep),
  and the `docs/backends.md` guide. First drafts of documentation passages.
  Drafting support for the manuscript, including the AI usage disclosure
  itself.
- **Human verification.** Every sentence of the paper was reviewed and edited
  by the author; problem framing, protocol and schema design, and
  architectural trade-offs were decided by the corresponding author.
  The cold-versus-steady thermal result (+4.1% energy per token between a
  37–39 °C launch and a 53–54 °C steady-state plateau, per-arm CV 1.2–1.6%)
  is an archived controlled six-arm experiment on real hardware, published as
  Zenodo record 10.5281/zenodo.24046432 — it is a measurement, not AI output.
  The 2026-09-07 withdrawal and re-measurement of a published session
  (18 runs withdrawn, 45 runs re-measured, headline moved from −63.6% to
  −61.9%) is likewise an archived experimental record.

## 3. In-editor AI code completion

- **Identification.** Copilot/Cursor-class tools; specific products and model
  versions were not logged and are therefore not stated.
- **Active period.** Throughout the project (2026-07 to 2026-11).
- **Scope.** Line- and function-level completions during routine coding; no
  separately identifiable artifact. The measurement core (NVML sampling,
  trapezoidal integration, generation-window definition) was human-designed
  and was not generated by these tools.
- **Human verification.** All merged code passed human pull-request review,
  CI, and the test suite; the measurement core was validated against on-GPU
  measurements.

## 4. Machine translation

- **Active period.** Manuscript preparation (2026-10 to 2026-11).
- **Scope.** Initial Chinese-to-English drafts of selected manuscript
  passages.
- **Human verification.** All translated text was proofread by the author,
  who is responsible for technical terminology and every reported number.

## 5. Co-author tooling disclosure

- **Amarjith Sah** — AVN Institute of Engineering and Technology,
  Hyderabad, India — is a co-author of the Zenodo software record
  (10.5281/zenodo.23974826) and of the thermal-state dataset
  (10.5281/zenodo.24046432), and contributed 10 commits to the repository
  (authored under his GitHub account, `@amarjithkumar2007-wq`): the AMD/ROCm detection and
  honest-fallback path, `context_length` applied and recorded in the
  measured inference path, and the mock-tested ROCm power/temperature
  telemetry sampler. He consented to being named as co-author on
  2026-11-05, in the pull-request #31 thread.
- **Generative-AI use, declared by the co-author (2026-11-22, PR #31
  thread).** He used generative-AI assistants to draft the code, the
  tests, and the PR descriptions for all of his contributions listed
  above: **Claude** for pull requests #20, #22, and #23, and
  **Instinct** for pull request #31. Verification: the assistants ran
  the project's mock-based test suites during preparation (no GPU
  required; the full suite passed each time), and the mutation checks
  described in PR #31 were also run during preparation; the
  corresponding author reproduced those mutation checks independently
  before merging, and the co-author also ran the tests himself. Scope
  note: all AMD-side validation remains mock-only, against synthetic
  `rocm-smi` output; real-device validation is still pending, as the
  record already states. None of his 10 commits carries a
  `Co-Authored-By:` or similar AI trailer; he disclosed the AI
  assistance in each PR body at submission time, and confirmed this in
  the PR #31 thread on 2026-11-22, restating it in his own words:
  "Amarjith Sah used generative-AI assistants (Claude, Instinct) to
  draft code, tests and PR text for his contributions; output was
  checked with the project's mock-based test suite, and he also ran
  tests himself. All AMD-side validation remains mock-only pending
  real-device validation." His disclosure reply itself was prepared with
  AI assistance (Instinct), as stated in the reply.

## Review-period policy

All responses in JOSS review threads will be written by the authors; AI tools
will be used for translation assistance only, per JOSS policy.
