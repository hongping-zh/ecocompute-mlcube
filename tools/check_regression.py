#!/usr/bin/env python3
"""Check a measured energy.json against the published curve.

This is a regression check for the container, not a validation of the curve:
it answers "does this build, on this GPU, still land where the published fit
says it should?" A pass means the entrypoint is not silently broken; it does
not make the run a replication, and one report is n=1 regardless of how many
decode iterations it did.

It grades against the published anchor(s) of the same model size when there
are any, and against the fitted curve only when there are none: the fit is a
smooth curve through several sizes and can sit well off any single size, so
gating on it would fail a perfectly healthy build.

It only grades the magnitude when the report's bitsandbytes version matches
the stack the curve was fit on. Quantization kernels move between releases, so
a point from another stack is compared for DIRECTION only (sign of the
quantization effect): its distance from the curve is not attributable to the
GPU. A curve with no recorded fit stack is treated the same way.

It deliberately refuses to grade anything that is not a real local
measurement -- an interpolated report is *derived from* the curve, so
comparing it with the curve is circular and would always pass.

The published curves are fitted to legacy generation-window anchors, so it
grades ONLY reports that declare measurement.window_class ==
"legacy-generation-window". A decode-only report (the current default since
schema-1.4-r13: prompt prefilled once per arm outside the sampler) is a
different comparability class and is skipped rather than compared against
anchors fitted under another window. A report with no window_class is also
skipped (fail closed) -- the class must be declared, never inferred from
window_note prose.

Usage:
    python tools/check_regression.py ecocompute-out/energy.json
    python tools/check_regression.py report.json --k 2 --curves ./curves.json

Exit codes:
    0  within the band (same-stack magnitude check)
    1  outside the band, or the direction of the effect flips (cross-stack)
    2  cannot grade (not a measurement, no curve for this arch/precision,
       window class is decode-only or missing, cross-stack or unknown-stack
       magnitude)
"""
import argparse
import json
import sys
import urllib.request

CURVES_URL = "https://quantenergy.tech/curves.json"


def load_curves(src):
    if src.startswith("http://") or src.startswith("https://"):
        with urllib.request.urlopen(src, timeout=30) as r:  # noqa: S310
            return json.loads(r.read().decode("utf-8"))
    with open(src) as f:
        return json.load(f)


def predict(curve, n_params):
    if curve.get("Nstar") is None:  # degenerate fit (S=0): dE is the constant A
        return float(curve["A"])
    x = n_params / curve["Nstar"]
    return curve["A"] - curve["S"] * (x / (1.0 + x))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("report", help="path to an energy.json written by entrypoint.py")
    ap.add_argument("--curves", default=CURVES_URL,
                    help="curves.json URL or path (default: the published one)")
    ap.add_argument("--k", type=float, default=2.0,
                    help="band width in residual std devs (default 2)")
    a = ap.parse_args(argv)

    with open(a.report) as f:
        rep = json.load(f)

    res = rep.get("results", {})
    measurement = rep.get("measurement") or {}
    window_class = measurement.get("window_class")
    if window_class == "decode-only":
        print("SKIP: measurement.window_class=decode-only -- the published curves are\n"
              "      fitted to legacy generation-window anchors (per-iteration prompt\n"
              "      prefill inside the window). Decode-only is a separate comparability\n"
              "      class; comparing the two would mix windows, not test the build.")
        return 2
    if window_class != "legacy-generation-window":
        print("SKIP: measurement.window_class=%r -- only legacy-generation-window reports\n"
              "      can be graded against the published curves. A missing class fails\n"
              "      closed: the window class must be declared, not inferred from prose."
              % (window_class,))
        return 2
    if measurement.get("window") != "generation":
        print("SKIP: measurement.window=%r -- the published curves grade the generation\n"
              "      window only." % (measurement.get("window"),))
        return 2

    basis = res.get("basis")
    source = rep.get("measurement_source", "")
    if basis != "measured" or not source.startswith("direct-nvml"):
        print("SKIP: basis=%r source=%r -- this report is derived from the published\n"
              "      dataset, so checking it against the published curve is circular."
              % (basis, source))
        return 2

    de = res.get("vs_fp16_energy_pct")
    if de is None:
        print("SKIP: no vs_fp16_energy_pct (was an FP16 baseline measured?)")
        return 2

    arch = rep.get("system_under_test", {}).get("gpu_arch")
    prec = rep.get("workload", {}).get("precision")
    n_params = rep.get("workload", {}).get("params_b")
    if not (arch and prec and n_params):
        print("SKIP: report is missing gpu_arch / precision / params_b")
        return 2

    curves = load_curves(a.curves)
    curve = curves.get("curves", {}).get(arch, {}).get(prec)
    if curve is None:
        borrow = curves.get("borrow", {}).get(arch)
        curve = curves.get("curves", {}).get(borrow, {}).get(prec) if borrow else None
        if curve is None:
            print("SKIP: no published %s/%s curve to check against" % (arch, prec))
            return 2
        print("note: %s has no measurements of its own; using the %s curve" % (arch, borrow))

    pred = predict(curve, n_params)
    rstd = curve["resid_std"]
    band = a.k * rstd
    same_n = [x for x in curve.get("anchors", []) if abs(x["N"] - n_params) < 1e-9]

    run_stack = (rep.get("software", {}).get("packages", {}) or {}).get("bitsandbytes")
    curve_stack = curve.get("stack") or "unknown"
    same_stack = bool(run_stack) and curve_stack != "unknown" and run_stack == curve_stack

    print("%s %s %.1fB  (%s)" % (arch, prec, n_params,
                                 rep.get("system_under_test", {}).get("gpu", "?")))
    print("  measured   dE = %+.1f %%" % de)
    print("  curve says dE = %+.1f %%   (fit resid_std %.1f)" % (pred, rstd))
    print("  stack      run bitsandbytes %s vs curve fit stack %s -> %s"
          % (run_stack or "unknown", curve_stack,
             "SAME STACK: magnitude graded" if same_stack
             else "CROSS-STACK: direction only"))

    if not same_stack:
        if pred == 0:
            print("  cannot even check direction: the curve's predicted dE is 0")
            return 2
        same_dir = (de < 0) == (pred < 0)
        print("\n  The curve was fit on bitsandbytes %s; this run used %s. Kernel\n"
              "  changes between releases move dE, so the residual is not attributable\n"
              "  to the GPU. Direction of the quantization effect: %s.\n"
              "  Magnitude NOT graded (exit 2)."
              % (curve_stack, run_stack or "unknown",
                 "agrees (quantized is %s than FP16)" % ("cheaper" if pred < 0 else "costlier")
                 if same_dir else "FLIPS (measured %s)" % ("cheaper" if de < 0 else "costlier")))
        return 1 if not same_dir else 2

    # Grade against a measurement of the same model size when there is one. The
    # curve is a smooth fit across sizes and can miss an individual size by more
    # than the band on its own -- gating on it would fail a healthy build.
    if same_n:
        print("  anchors at this size: %s"
              % ", ".join("%+.1f%% (%s, n=%d)" % (x["dE"], x["gpu"], x["n"]) for x in same_n))
        ref = sum(x["dE"] for x in same_n) / len(same_n)
        what = "published anchor(s) at this size"
    else:
        ref = pred
        what = "the fitted curve (no anchor at this size)"
    resid = de - ref
    ok = abs(resid) <= band
    print("  vs %s: %+.1f pp (band +-%.1f = %gx resid_std) -> %s"
          % (what, resid, band, a.k, "WITHIN" if ok else "OUTSIDE"))

    sw = rep.get("software", {})
    if sw.get("differs_from_reference_pins"):
        print("\n  caveat: not the published pins (%s) -- quantization kernels change\n"
              "  between releases, so part of any residual is the software, not the GPU."
              % "; ".join(sw["differs_from_reference_pins"]))
    print("\n  The band is the fit's residual dispersion across model sizes, not a\n"
          "  confidence interval, and this run is n=1. Passing means 'not obviously\n"
          "  broken', not 'confirms the curve'.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
