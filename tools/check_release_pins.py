#!/usr/bin/env python3
"""Every "current release" pointer must name the same tag and image.

The repo has no single version constant: quickstart.sh, run.sh and the docs
each spell the tag out, and they had drifted to r4/r5/r6/r7 at once (an
external review, 2026-12-12). Release assets are tag-pinned and have been
re-uploaded before, so a stale pointer sends users to an older asset without
any error - exactly how the site's one-liner ended up executing the r4
quickstart.

This check is deliberately an equality check, not a "latest tag" check: the
tag a release PR prepares does not exist yet, and the point is that every
pointer moves together. It also checks the digest hard-coded in quickstart.sh
and run.sh against each other and against every digest reference in the
current-facing docs, that quickstart's default ECOCOMPUTE_REF is the release
tag, and - when the tag is available locally - that the tag's own tree carries
the same pin. CHANGELOG.md and TECHNICAL.md are excluded from the digest scan
because they record historical r12 assets.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = [
    "quickstart.sh",
    "run.sh",
    "README.md",
    "QUICKSTART.md",
    "SECURITY.md",
    ".zenodo.json",
    "TECHNICAL.md",
]
TAG_PATTERN = re.compile(r"schema-1\.4-r(\d+)")
IMAGE_PIN_PATTERN = re.compile(
    r'^IMAGE="\$\{ECOCOMPUTE_IMAGE:-ghcr\.io/hongping-zh/ecocompute-mlcube@'
    r'(sha256:[0-9a-f]{64})\}"$', re.M)
QUICKSTART_REF_PATTERN = re.compile(
    r'^REPO_REF="\$\{ECOCOMPUTE_REF:-([^}]+)\}"$', re.M)
RUN_RELEASE_PATTERN = re.compile(r'^RELEASE="([^"]+)"$', re.M)
DIGEST_REF_PATTERN = re.compile(r"sha256:([0-9a-f]{8,64})")
DIGEST_SCAN_FILES = ("quickstart.sh", "run.sh", "README.md", "QUICKSTART.md")

# Published tags are not moved. r13 was cut from 98c0ae0 before the image
# digest existed; the digest was pinned in follow-up commit ff45355 and the
# release's quickstart.sh / run-v7/run.sh assets were taken from that follow-up,
# while the tag tree still carries the r12 digest and default ref main. Keep
# this as an explicit historical state (and verify the tag still resolves to
# the same commit), never as a blanket exemption.
TAG_TREE_EXCEPTIONS = {
    "schema-1.4-r13": {
        "commit": "98c0ae0c70bfedce1beed1bc2750b2f22fef8704",
        "digest": "sha256:b8b1e8571e59343a9b503fa26ccc1bdd58c4c8d0e19210b6cb0e35724de91f3e",
        "ref": "main",
    },
}


def _default_git_runner(root, args):
    proc = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True, text=True, check=False)
    return proc.returncode, proc.stdout, proc.stderr


def parse_active_image_digest(text):
    matches = IMAGE_PIN_PATTERN.findall(text)
    return matches[0] if len(matches) == 1 else None


def parse_quickstart_ref(text):
    matches = QUICKSTART_REF_PATTERN.findall(text)
    return matches[0] if len(matches) == 1 else None


def parse_run_release(text):
    matches = RUN_RELEASE_PATTERN.findall(text)
    return matches[0] if len(matches) == 1 else None


def check_tag_tree(root, tag, active_digest, git_runner=None):
    """Check the local tag tree when the tag is fetched; skip if unavailable."""
    git = git_runner or _default_git_runner
    errors = []
    notes = []
    rc, out, err = git(root, ["rev-parse", "--verify",
                              f"refs/tags/{tag}^{{commit}}"])
    if rc != 0:
        notes.append(
            f"tag {tag} is not available locally; skipped tag-tree check")
        return errors, notes
    commit = out.strip()
    exception = TAG_TREE_EXCEPTIONS.get(tag)
    if exception:
        expected_digest = exception["digest"]
        expected_ref = exception["ref"]
        if commit != exception["commit"]:
            errors.append(
                f"tag {tag} resolves to {commit}, expected documented "
                f"historical commit {exception['commit']} (published tags "
                "must not move)")
    else:
        expected_digest = active_digest
        expected_ref = tag

    texts = {}
    for name in ("quickstart.sh", "run.sh"):
        rc, out, err = git(root, ["show", f"{tag}:{name}"])
        if rc != 0:
            errors.append(
                f"tag {tag}: cannot read {name} ({err.strip() or 'git show failed'})")
            continue
        texts[name] = out

    qs = texts.get("quickstart.sh")
    rs = texts.get("run.sh")
    if qs is not None:
        qs_digest = parse_active_image_digest(qs)
        if qs_digest != expected_digest:
            errors.append(
                f"tag {tag}: quickstart.sh active digest is {qs_digest}, "
                f"expected {expected_digest}")
        qs_ref = parse_quickstart_ref(qs)
        if qs_ref != expected_ref:
            errors.append(
                f"tag {tag}: quickstart.sh default ECOCOMPUTE_REF is "
                f"{qs_ref!r}, expected {expected_ref!r}")
    if rs is not None:
        rs_digest = parse_active_image_digest(rs)
        if rs_digest != expected_digest:
            errors.append(
                f"tag {tag}: run.sh active digest is {rs_digest}, "
                f"expected {expected_digest}")
        rs_release = parse_run_release(rs)
        if rs_release != tag:
            errors.append(
                f"tag {tag}: run.sh RELEASE is {rs_release!r}, expected {tag!r}")

    if exception and not errors:
        notes.append(
            f"tag {tag} is a documented historical exception: tag commit "
            f"{commit[:7]} carries {exception['digest'][:19]} and default ref "
            f"{exception['ref']}; release assets came from follow-up commit "
            "ff45355; do not move the published tag")
    return errors, notes


def check_release_pins(root=ROOT, git_runner=None):
    """Return (errors, notes, summary) for the repository at *root*."""
    root = Path(root)
    errors = []
    notes = []
    found = {}
    for name in FILES:
        text = (root / name).read_text(encoding="utf-8")
        matches = TAG_PATTERN.findall(text)
        if matches:
            found[name] = matches

    if not found:
        return (["no schema-1.4-rN pins found in %s" % ", ".join(FILES)],
                notes, "")

    versions = sorted({version for matches in found.values() for version in matches},
                      key=int)
    if len(versions) > 1:
        detail = "; ".join(
            "%s: %s" % (name, ", ".join("r" + m for m in matches))
            for name, matches in found.items())
        return ([f"release pins disagree: {detail}"], notes, "")

    tag = f"schema-1.4-r{versions[0]}"
    summary = (
        f"release pins agree on {tag}: "
        f"{sum(len(m) for m in found.values())} reference(s) across "
        f"{len(found)} file(s)")

    quickstart = (root / "quickstart.sh").read_text(encoding="utf-8")
    run_sh = (root / "run.sh").read_text(encoding="utf-8")
    qs_digest = parse_active_image_digest(quickstart)
    rs_digest = parse_active_image_digest(run_sh)
    if qs_digest is None:
        errors.append("quickstart.sh: active default IMAGE digest not found")
    if rs_digest is None:
        errors.append("run.sh: active default IMAGE digest not found")
    if qs_digest and rs_digest and qs_digest != rs_digest:
        errors.append(
            f"active image digests disagree: quickstart.sh {qs_digest} vs "
            f"run.sh {rs_digest}")

    active_digest = qs_digest or rs_digest
    if active_digest:
        active_hex = active_digest.split(":", 1)[1]
        for name in DIGEST_SCAN_FILES:
            text = (root / name).read_text(encoding="utf-8")
            for match in DIGEST_REF_PATTERN.finditer(text):
                prefix = match.group(1)
                if not active_hex.startswith(prefix):
                    errors.append(
                        f"{name}: digest reference sha256:{prefix} does not "
                        f"match active image digest {active_digest}")

    qs_ref = parse_quickstart_ref(quickstart)
    if qs_ref != tag:
        errors.append(
            f"quickstart.sh default ECOCOMPUTE_REF is {qs_ref!r}, expected "
            f"{tag!r}")

    run_release = parse_run_release(run_sh)
    if run_release != tag:
        errors.append(
            f"run.sh RELEASE is {run_release!r}, expected {tag!r}")

    if active_digest:
        tag_errors, tag_notes = check_tag_tree(
            root, tag, active_digest, git_runner=git_runner)
        errors.extend(tag_errors)
        notes.extend(tag_notes)

    return errors, notes, summary


def main():
    errors, notes, summary = check_release_pins()
    for note in notes:
        print(f"note: {note}")
    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
