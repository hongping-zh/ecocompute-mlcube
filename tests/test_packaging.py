"""Packaging invariants: what the image ships and what the docs promise.

The production image does not install jsonschema, so self-checking a report
inside the container depends on tools/ being copied in and the built-in
checker covering the schema. The CUDA base image must match the cu13 lock.
These checks run on the host in milliseconds instead of after a 20-minute
image build.
"""
import hashlib
import importlib.util
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PREFIX = "ECO" + "COMPUTE"
DIGEST = "sha256:04667168955463e3e0d6cb078c741e1e6956c8f0c258326fc9581b3b45d6529e"
R12_DIGEST = "sha256:b8b1e8571e59343a9b503fa26ccc1bdd58c4c8d0e19210b6cb0e35724de91f3e"
RELEASE_TAG = "schema-1.4-r14"


def _read(rel):
    return (REPO / rel).read_text(encoding="utf-8")


def _lf_sha256(rel):
    raw = (REPO / rel).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def test_both_images_ship_the_validator_and_schema():
    for name in ("Dockerfile", "Dockerfile.cpu"):
        text = _read(name)
        assert "COPY tools /workspace/tools" in text, name
        assert "COPY schema /workspace/schema" in text, name
        assert "COPY entrypoint.py /workspace/entrypoint.py" in text, name
        assert "COPY pin_matrix.json /workspace/pin_matrix.json" in text, name


def test_dockerfiles_do_not_hard_code_the_non_root_uid():
    """Ubuntu 24.04 ships a uid-1000 user (`ubuntu`); `useradd --uid 1000`
    fails the image build with "UID 1000 is not unique". Let useradd pick a
    free uid instead of hard-coding one."""
    for name in ("Dockerfile", "Dockerfile.cpu"):
        text = _read(name)
        assert "USER ecocompute" in text, name
        assert "useradd" in text, name
        assert "--uid 1000" not in text, name


def test_cuda_base_image_matches_the_cu13_lock():
    df = _read("Dockerfile")
    m = re.search(
        r"nvidia/cuda:(\d+)\.(\d+)\.(\d+)-cudnn-runtime-ubuntu(\d+\.\d+)", df)
    assert m, "Dockerfile must name the pinned CUDA base image"
    base = tuple(int(x) for x in m.groups()[:3])
    lock = _read("requirements.lock.txt")
    lk = re.search(r"^cuda-toolkit==(\d+)\.(\d+)\.(\d+)\.\d+", lock, re.M)
    assert lk, "lock must pin cuda-toolkit"
    assert tuple(int(x) for x in lk.groups()) == base, (lk.group(0), m.group(0))
    assert "nvidia-cudnn-cu13" in lock
    assert "torch==2.13.0" in lock
    # Ubuntu 24.04 supplies the Python 3.12 the wheels target
    assert m.group(4) == "24.04", m.group(0)
    assert "cuda:12" not in df and "cu121" not in df


def test_quickstart_defaults_to_the_pinned_digest_and_reads_batch_size():
    qs = _read("quickstart.sh")
    assert f'{PREFIX}_IMAGE:-ghcr.io/hongping-zh/ecocompute-mlcube@{DIGEST}' in qs
    assert "ecocompute-mlcube:latest" not in qs
    assert f'{PREFIX}_BATCH_SIZE' in qs
    assert "--batch_size" in qs
    rs = _read("run.sh")
    assert f'{PREFIX}_IMAGE:-ghcr.io/hongping-zh/ecocompute-mlcube@{DIGEST}' in rs
    assert "ecocompute-mlcube:latest" not in rs
    assert "defaults to the moving :latest tag" not in rs
    assert "defaults to the r14 image pinned by digest" in rs
    assert f'export {PREFIX}_IMAGE="$IMAGE"' in rs


def test_readme_batch_commands_match_the_entrypoint_flags():
    readme = _read("README.md")
    assert f"{PREFIX}_BATCH_SIZE=32 bash quickstart.sh" in readme
    assert "--batch_size 32" in readme
    assert "-- --parameters_file" not in readme
    # the commands shown must be flags the entrypoint actually defines
    ent = _read("entrypoint.py")
    for flag in ("--batch_size", "--parameters_file", "--output_dir"):
        assert flag in readme and flag in ent, flag


def test_technical_pinned_hashes_match_the_files():
    tech = _read("TECHNICAL.md")
    schema_pin = re.search(r"Report schema SHA-256: `([0-9a-f]{64})`", tech)
    val_pin = re.search(r"`tools/validate.py` SHA-256: `([0-9a-f]{64})`", tech)
    assert schema_pin and val_pin
    assert schema_pin.group(1) == _lf_sha256("schema/energy.schema.json")
    assert val_pin.group(1) == _lf_sha256("tools/validate.py")


def test_quickstart_updates_existing_checkouts_in_place_without_deleting_them():
    qs = _read("quickstart.sh")
    assert 'rm -rf "$SRC"' not in qs
    assert "recloning" not in qs
    # Compare commits, not branch names: tag checkouts are detached HEADs.
    assert "rev-parse 'FETCH_HEAD^{commit}'" in qs
    assert "checkout --detach FETCH_HEAD" in qs
    assert "merge --ff-only FETCH_HEAD" in qs
    # A non-git ECOCOMPUTE_SRC must stop with guidance, never be removed.
    assert "not a git checkout" in qs
    assert "never deleted" in qs


def test_current_facing_copy_does_not_claim_release_immutability():
    for name in ("README.md", "QUICKSTART.md", "run.sh", "quickstart.sh"):
        text = _read(name).lower()
        assert "immutable release" not in text, name
        assert "immutable once published" not in text, name
        assert "pinned, immutable" not in text, name
    assert "tag-pinned" in _read("quickstart.sh")


def test_released_docs_put_the_r14_container_on_the_decode_only_window():
    readme = _read("README.md")
    quickstart = _read("QUICKSTART.md")
    technical = _read("TECHNICAL.md")
    assert "the released `schema-1.4-r14` image and quickstart assets measure decode-only" in readme
    assert "r12 and earlier container/quickstart assets still re-prefill every iteration" in readme
    assert "The r13 image and quickstart assets also measure decode-only" in readme
    assert "the `schema-1.4-r14` image and current `main` prefill the 2048-token prompt once per arm" in quickstart
    assert "The v1.1.0 anchors and r12-and-earlier assets are legacy generation-window runs" in quickstart
    assert "The `schema-1.4-r14` container and quickstart assets — and current `main` —" in technical
    assert "The r12 container and quickstart assets" in technical
    for name, text in (("README.md", readme), ("QUICKSTART.md", quickstart),
                       ("TECHNICAL.md", technical)):
        assert "next release carries" not in text, name


def test_run_sh_uses_no_bash4_only_syntax():
    """macOS ships bash 3.2 as /bin/bash; `curl ... | bash` runs run.sh there.
    Associative arrays and case-conversion parameter expansions abort with
    'bad substitution' on 3.2, so the script must stay portable."""
    rs = _read("run.sh")
    assert "declare -A" not in rs
    assert not re.search(r"\$\{[A-Za-z_][A-Za-z0-9_]*(\^\^|,,)", rs)
    assert "<<<" not in rs
    assert "lookup_model()" in rs
    assert "tr '[:upper:]' '[:lower:]'" in rs
    assert "tr '[:lower:]' '[:upper:]'" in rs
    for short in ("tinyllama-1.1b", "qwen2.5-3b", "qwen2.5-7b",
                  "phi-3-mini", "yi-1.5-6b", "mistral-7b"):
        assert short in rs, short


def test_workflows_pin_actions_to_shas_and_restrict_permissions():
    workflows = sorted((REPO / ".github" / "workflows").glob("*.yml"))
    assert workflows
    for path in workflows:
        text = path.read_text(encoding="utf-8")
        uses = re.findall(r"(?m)^\s*(?:-\s+)?uses:\s*([^\s#]+)", text)
        assert uses, path.name
        for ref in uses:
            if ref.startswith("./"):
                continue
            assert re.match(r"^[^@]+@[0-9a-f]{40}$", ref), (path.name, ref)
        assert re.search(r"(?m)^permissions:\s*\n\s+contents:\s*read\s*$", text), path.name
    # Composite actions are what external repositories pull into their own CI;
    # their `uses:` steps are pinned by SHA like the workflows' (no top-level
    # permissions block of their own: the caller's workflow supplies it).
    actions = sorted((REPO / ".github" / "actions").glob("*/action.yml"))
    assert actions
    for path in actions:
        text = path.read_text(encoding="utf-8")
        uses = re.findall(r"(?m)^\s*(?:-\s+)?uses:\s*([^\s#]+)", text)
        assert uses, path.name
        for ref in uses:
            if ref.startswith("./"):
                continue
            assert re.match(r"^[^@]+@[0-9a-f]{40}$", ref), (path.name, ref)


def _release_pins_module():
    path = REPO / "tools" / "check_release_pins.py"
    spec = importlib.util.spec_from_file_location("check_release_pins", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_git(commit, quickstart, run_sh):
    def runner(root, args):
        if args[:2] == ["rev-parse", "--verify"]:
            return 0, commit + "\n", ""
        if args[0] == "show":
            name = args[1].split(":", 1)[1]
            return 0, quickstart if name == "quickstart.sh" else run_sh, ""
        return 1, "", "unexpected git call"

    return runner


def _image_line(digest):
    return (
        'IMAGE="${ECOCOMPUTE_IMAGE:-ghcr.io/hongping-zh/ecocompute-mlcube@'
        + digest + '}"\n')


def test_release_pins_cover_active_digest_default_ref_and_doc_prefixes():
    mod = _release_pins_module()
    qs = _read("quickstart.sh")
    assert mod.parse_active_image_digest(qs) == DIGEST
    assert mod.parse_active_image_digest(_read("run.sh")) == DIGEST
    assert mod.parse_quickstart_ref(qs) == RELEASE_TAG
    assert mod.parse_run_release(_read("run.sh")) == RELEASE_TAG
    # quickstart --help and QUICKSTART's docker row carry the active digest prefix
    prefix = DIGEST.split(":", 1)[1][:8]
    assert "sha256:%s..." % prefix in qs
    assert "sha256:%s" % prefix in _read("QUICKSTART.md")
    for name in mod.DIGEST_SCAN_FILES:
        text = _read(name)
        for prefix in mod.DIGEST_REF_PATTERN.findall(text):
            assert DIGEST.split(":", 1)[1].startswith(prefix), (name, prefix)
    errors, notes, summary = mod.check_release_pins(REPO)
    assert errors == []
    assert "schema-1.4-r14" in summary
    assert isinstance(notes, list)  # empty once the tag matches its pins


def test_release_pin_checker_documents_immutable_r13_tag_exception():
    mod = _release_pins_module()
    qs = _image_line(R12_DIGEST) + 'REPO_REF="${ECOCOMPUTE_REF:-main}"\n'
    rs = 'RELEASE="schema-1.4-r13"\n' + _image_line(R12_DIGEST)
    errors, notes = mod.check_tag_tree(
        REPO, "schema-1.4-r13", DIGEST,
        git_runner=_fake_git(
            "98c0ae0c70bfedce1beed1bc2750b2f22fef8704", qs, rs))
    assert errors == []
    assert any("documented historical exception" in n for n in notes), notes
    # Moving the published tag is never accepted, even with the old contents.
    errors, notes = mod.check_tag_tree(
        REPO, "schema-1.4-r13", DIGEST,
        git_runner=_fake_git("0" * 40, qs, rs))
    assert any("must not move" in e for e in errors), errors


def test_release_pin_checker_fails_a_future_tag_that_disagrees_with_main():
    mod = _release_pins_module()
    stale = "sha256:" + "0" * 64
    qs = _image_line(stale) + 'REPO_REF="${ECOCOMPUTE_REF:-main}"\n'
    rs = 'RELEASE="schema-1.4-r14"\n' + _image_line(stale)
    errors, _ = mod.check_tag_tree(
        REPO, "schema-1.4-r14", DIGEST,
        git_runner=_fake_git("1" * 40, qs, rs))
    assert any("quickstart.sh active digest" in e for e in errors), errors
    assert any("default ECOCOMPUTE_REF" in e for e in errors), errors
    assert any("run.sh active digest" in e for e in errors), errors

    good_qs = _image_line(DIGEST) + 'REPO_REF="${ECOCOMPUTE_REF:-schema-1.4-r14}"\n'
    good_rs = 'RELEASE="schema-1.4-r14"\n' + _image_line(DIGEST)
    errors, notes = mod.check_tag_tree(
        REPO, "schema-1.4-r14", DIGEST,
        git_runner=_fake_git("2" * 40, good_qs, good_rs))
    assert errors == [] and notes == []


def test_release_pin_checker_skips_unfetched_tags():
    mod = _release_pins_module()

    def no_tag(root, args):
        return 1, "", "not found"

    errors, notes = mod.check_tag_tree(
        REPO, "schema-1.4-r14", DIGEST, git_runner=no_tag)
    assert errors == []
    assert any("skipped tag-tree check" in n for n in notes), notes
