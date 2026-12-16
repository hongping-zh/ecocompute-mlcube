"""REFERENCE must not drift from the published curve.

``entrypoint.REFERENCE`` is a compact mirror of https://quantenergy.tech/curves.json
used only for the no-GPU dry-run path.  It has no runtime link to the site, so a
refit could move the published numbers while the container kept answering from
the old ones.  ``tests/data/curves.snapshot.json`` pins the published values;
the weekly ``curves-drift`` workflow re-checks the live file
(``ECOMPUTE_LIVE_CURVES=1``) so a refit that forgets the container is caught.

The comparison is functional: predicted dE% at several sizes across each
curve's measured range, within 0.1 pp. It used to compare raw parameters, which
mistook the inert Nstar of a degenerate fit (S=0) for real drift (89.98 vs
200.0) and was "fixed" by hand-copying the number. What users receive is the
answer, so the answer is what is pinned here.
"""
import importlib.util
import json
import os
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SNAPSHOT = json.loads((REPO / "tests" / "data" / "curves.snapshot.json")
                      .read_text(encoding="utf-8"))
CURVES_URL = SNAPSHOT["_source"]

_spec = importlib.util.spec_from_file_location("ecc_entrypoint_sync",
                                               REPO / "entrypoint.py")
entrypoint = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(entrypoint)

DRIFT_TOL_PP = 0.1  # percentage points of predicted dE% across n_min..n_max


def _published_curves():
    if os.environ.get("ECOMPUTE_LIVE_CURVES") == "1":
        with urllib.request.urlopen(CURVES_URL, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))
    return SNAPSHOT


def _predict(curve, N):
    """dE%(N) = A - S*(x/(1+x)), x=N/Nstar; Nstar=null means the constant A."""
    if curve.get("Nstar") is None:
        assert float(curve["S"]) == 0.0, "Nstar=null but S=%r — not degenerate" % curve["S"]
        return float(curve["A"])
    x = N / float(curve["Nstar"])
    return float(curve["A"]) - float(curve["S"]) * (x / (1.0 + x))


def _sample_sizes(n_min, n_max, k=5):
    if n_min == n_max:
        return [n_min]
    return [n_min * (n_max / n_min) ** (i / (k - 1)) for i in range(k)]


def test_delta_curves_predict_the_same_answers():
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
            assert (reference.get("Nstar") is None) == (curve.get("Nstar") is None), (
                "%s/%s degenerate shape differs: reference Nstar=%r published Nstar=%r"
                % (arch, precision, reference.get("Nstar"), curve.get("Nstar")))
            lo = max(float(reference["n_min"]), float(curve["n_min"]))
            hi = min(float(reference["n_max"]), float(curve["n_max"]))
            assert lo < hi or lo == hi, (
                "%s/%s measured ranges do not overlap: reference [%s, %s] vs published [%s, %s]"
                % (arch, precision, reference["n_min"], reference["n_max"],
                   curve["n_min"], curve["n_max"]))
            for N in _sample_sizes(lo, hi):
                ref_d, pub_d = _predict(reference, N), _predict(curve, N)
                assert abs(ref_d - pub_d) <= DRIFT_TOL_PP, (
                    "%s/%s at %.3fB: reference predicts %+.2f%%, published %+.2f%% "
                    "(tolerance %.1f pp)"
                    % (arch, precision, N, ref_d, pub_d, DRIFT_TOL_PP))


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
        a, s, nstar = curve["A"], curve["S"], curve.get("Nstar")
        if nstar is None:
            assert s == 0.0, (
                "%s/%s has Nstar=null but S=%r — a degenerate curve must be constant"
                % (arch, precision, s))
            assert curve["crossover_b"] is None, (
                "%s/%s is degenerate but publishes a crossover" % (arch, precision))
            continue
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


def test_per_card_delta_curves_predict_the_same_answers():
    published = _published_curves()["per_card"]
    reference = entrypoint.REFERENCE["per_card"]
    assert set(published) == set(reference), (
        "per-card architecture set differs: published=%s reference=%s"
        % (sorted(published), sorted(reference)))
    for arch, cards in published.items():
        assert set(cards) == set(reference[arch]), (
            "%s card set differs: published=%s reference=%s"
            % (arch, sorted(cards), sorted(reference[arch])))
        for card, precisions in cards.items():
            assert set(precisions) == set(reference[arch][card]), (
                "%s/%s precision set differs" % (arch, card))
            for precision, curve in precisions.items():
                ref = reference[arch][card][precision]
                assert (ref.get("Nstar") is None) == (curve.get("Nstar") is None), (
                    "%s/%s/%s degenerate shape differs" % (arch, card, precision))
                lo = max(float(ref["n_min"]), float(curve["n_min"]))
                hi = min(float(ref["n_max"]), float(curve["n_max"]))
                assert lo <= hi, (
                    "%s/%s/%s measured ranges do not overlap" % (arch, card, precision))
                for N in _sample_sizes(lo, hi):
                    ref_d, pub_d = _predict(ref, N), _predict(curve, N)
                    assert abs(ref_d - pub_d) <= DRIFT_TOL_PP, (
                        "%s/%s/%s at %.3fB: reference predicts %+.2f%%, "
                        "published %+.2f%%" % (arch, card, precision, N, ref_d, pub_d))
