"""Pin matrix invariants: supported host stacks and their exact pins.

The reference tier must equal the published image pins; the torch 2.7 / cu126
native tier changes only bitsandbytes (0.43.3 cannot load on that stack, issue
#52). Native setup selects the tier from the host's actual torch/CUDA build.
"""
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import pin_matrix  # noqa: E402


def _read(rel):
    return (REPO / rel).read_text(encoding="utf-8")


def _requirements_pins(rel):
    pins = {}
    for raw in _read(rel).splitlines():
        line = raw.split("#", 1)[0].strip()
        if "==" in line:
            name, version = line.split("==", 1)
            pins[name.strip().lower()] = version.strip()
    return pins


def _tier(tier_id):
    tier = pin_matrix.tier_by_id(tier_id)
    assert tier is not None, tier_id
    return tier


def test_reference_tier_is_the_published_image_stack():
    matrix = pin_matrix.load_matrix()
    refs = [t for t in matrix["tiers"] if t.get("reference")]
    assert len(refs) == 1
    ref = refs[0]
    assert ref["id"] == "cu13-reference"
    assert ref["requirements"] == "requirements.txt"
    assert ref["pins"] == _requirements_pins("requirements.txt")
    lock = _read("requirements.lock.txt")
    assert "torch==%s" % ref["pins"]["torch"] in lock
    assert "bitsandbytes==%s" % ref["pins"]["bitsandbytes"] in lock
    assert "nvidia-cudnn-cu13" in lock
    m = re.search(r"^cuda-toolkit==(\d+\.\d+)\.\d+\.\d+", lock, re.M)
    assert m and m.group(1) == ref["torch_cuda"], m.group(0) if m else None


def test_cu126_tier_maps_torch27_to_bitsandbytes_046():
    ref = _tier("cu13-reference")
    tier = _tier("torch2.7-cu126")
    assert tier["reference"] is False
    assert tier["torch_prefix"] == "2.7."
    assert tier["torch_cuda"] == "12.6"
    assert tier["pins"]["torch"] == "2.7.1"
    assert tier["pins"]["bitsandbytes"] == "0.46.0"
    assert tier["requirements"] == "requirements-cu126.txt"
    assert _requirements_pins("requirements-cu126.txt") == tier["pins"]
    # Only bitsandbytes differs among the non-torch pins.
    def non_torch_bnb(pins):
        return {k: v for k, v in pins.items() if k not in ("torch", "bitsandbytes")}
    assert non_torch_bnb(tier["pins"]) == non_torch_bnb(ref["pins"])
    assert "torch==2.7.1" in _read("requirements-cu126.txt")
    assert "bitsandbytes==0.46.0" in _read("requirements-cu126.txt")


def test_select_tier_matches_host_torch_and_cuda():
    assert pin_matrix.select_tier("2.13.0", "13.0")["id"] == "cu13-reference"
    assert pin_matrix.select_tier("2.7.1+cu126", "12.6")["id"] == "torch2.7-cu126"
    assert pin_matrix.select_tier("2.7.0", "12.8") is None
    assert pin_matrix.select_tier("2.8.0", "12.6") is None
    assert pin_matrix.select_tier("", "13.0") is None


def test_select_tier_checks_installed_packages_when_given():
    tier = _tier("torch2.7-cu126")
    matched = pin_matrix.select_tier(
        "2.7.1+cu126", "12.6",
        packages=dict(tier["pins"], torch="2.7.1+cu126"))
    assert matched and matched["id"] == "torch2.7-cu126"
    drifted = dict(tier["pins"], bitsandbytes="0.50.2")
    assert pin_matrix.select_tier("2.7.1+cu126", "12.6", packages=drifted) is None


def test_cli_select_and_pins(capsys):
    assert pin_matrix.main(
        ["select", "--torch-version", "2.7.1+cu126", "--torch-cuda", "12.6"]) == 0
    assert capsys.readouterr().out.strip() == "torch2.7-cu126"
    assert pin_matrix.main(
        ["select", "--torch-version", "2.8.0", "--torch-cuda", "12.8"]) == 1
    capsys.readouterr()

    assert pin_matrix.main(
        ["pins", "--tier", "torch2.7-cu126", "--without-torch"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "bitsandbytes==0.46.0" in lines
    assert not any(line.startswith("torch==") for line in lines)
    assert pin_matrix.main(["pins", "--tier", "no-such-tier"]) == 2


def test_autodl_setup_selects_the_pin_matrix_tier():
    setup = _read("autodl/00_setup.sh")
    assert "tools/pin_matrix.py" in setup
    assert "--torch-version" in setup and "--torch-cuda" in setup
    assert "--without-torch" in setup
    assert "matches pin-matrix tier" in setup
    # An unlisted host still falls back to the reference pins minus torch.
    assert 'grep -v \'^torch==\'' in setup


def test_docs_document_the_pin_matrix():
    tech = _read("TECHNICAL.md")
    assert "pin_matrix.json" in tech
    assert "requirements-cu126.txt" in tech
    assert "torch2.7-cu126" in tech
    assert "torch 2.7" in tech and "0.46.0" in tech
    qs = _read("QUICKSTART.md")
    assert "torch2.7-cu126" in qs
