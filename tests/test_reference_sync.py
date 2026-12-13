"""REFERENCE must not drift from the published curve.

``entrypoint.REFERENCE`` is a compact mirror of https://quantenergy.tech/curves.json
used only for the no-GPU dry-run path.  It has no runtime link to the site, so a
refit could move the published numbers while the container kept answering from
the old ones.  ``tests/data/curves.snapshot.json`` pins the published values;
the weekly ``curves-drift`` workflow re-checks the live file
(``ECOMCOMPUTE_LIVE_CURVES=1``) so a refit that forgets the container is caught.
"""
import importlib.util
import json
import os
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SNAPSHOT = json.loads((REPO / "tests" / "data" / "curves.snapshot.json").read_text())
CURVES_URL = SNAPSHOT["_source"]

_spec = importlib.util.spec_from_file_location("ecc_entrypoint_sync",
                                               REPO / "entrypoint.py")
entrypoint = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(entrypoint)

PARAMS = ("A", "S", "Nstar", "n_min", "n_max")


def _published_curves():
    if os.environ.get("ECOMCOMPUTE_LIVE_CURVES") == "1":
        with urllib.request.urlopen(CURVES_URL, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))
    return SNAPSHOT


def test_delta_curves_match_published():
    published = _published_curves()["curves"]
    assert set(published) == set(entrypoint.REFERENCE["delta"]), (
        "architecture set differs: published=%s reference=%s"
        % (sorted(published), sorted(entrypoint.REFERENCE["delta"])))
    for arch, precisions in published.items():
        assert set(precisions) == set(entrypoint.REFERENCE["delta"][arch]), (
            "%s precision set differs: published=%s reference=%s"
            % (arch, sorted(precisions), sorted(entrypoint.REFERENCE["delta"][arch])))
        for precision, curve in precisions.items():
            reference = entrypoint.REFERENCE["delta"][arch][precision]
            for key in PARAMS:
                assert reference[key] == pytest.approx(curve[key], abs=1e-6), (
                    "%s/%s %s: reference=%r published=%r"
                    % (arch, precision, key, reference[key], curve[key]))


def _anchor_pair(anchor):
    """The snapshot stores [N, e]; the live curves.json stores {N, e_j1k}."""
    if isinstance(anchor, dict):
        return [float(anchor["N"]), float(anchor["e_j1k"])]
    return [float(anchor[0]), float(anchor[1])]


def test_fp16_anchors_match_published():
    published = _published_curves()["fp16_energy"]
    assert set(published) == set(entrypoint.REFERENCE["fp16_energy"])
    for arch, block in published.items():
        reference = entrypoint.REFERENCE["fp16_energy"][arch]
        assert reference["n_min"] == pytest.approx(block["n_min"])
        assert reference["n_max"] == pytest.approx(block["n_max"])
        assert [[float(x[0]), float(x[1])] for x in reference["anchors"]] == [
            _anchor_pair(x) for x in block["anchors"]], (
            "%s FP16 anchors differ: reference=%s published=%s"
            % (arch, reference["anchors"], block["anchors"]))


def test_every_curve_has_a_gpu_label():
    assert set(entrypoint.REFERENCE["gpu_label"]) == set(
        entrypoint.REFERENCE["delta"])


@pytest.mark.parametrize("arch", sorted(SNAPSHOT["curves"]))
def test_published_crossover_agrees_with_parameters(arch):
    """crossover_b must be the zero of the same A-S curve the container uses."""
    for precision, curve in SNAPSHOT["curves"][arch].items():
        a, s, nstar = curve["A"], curve["S"], curve["Nstar"]
        expected = nstar * a / (s - a) if s > a > 0 else None
        published = curve["crossover_b"]
        if published is None:
            assert expected is None or expected < curve["n_min"], (
                "%s/%s has a crossover at %.2fB but publishes null"
                % (arch, precision, expected))
        else:
            assert expected is not None, "%s/%s publishes a crossover but the curve has none" % (
                arch, precision)
            assert expected == pytest.approx(published, abs=0.01), (
                "%s/%s crossover: parameters imply %.4fB, published %r"
                % (arch, precision, expected, published))
