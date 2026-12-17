"""Diagnostic reproductions for issue #646 / PR #647.

Run from an installed QMCPy development checkout. These are audit probes,
not regression tests: known defects may be fixed in later revisions. Report
observed outputs, do not assert that historical failures must persist.
"""
import argparse
import platform
from importlib import metadata
import subprocess
import sys
from pathlib import Path

import numpy as np
import qmcpy as qp


def bayes_and_symmetry():
    for criterion, sampler in [
        (qp.CubBayesLatticeG, qp.Lattice),
        (qp.CubBayesNetG, qp.DigitalNetB2),
    ]:
        for mode in ["MLE", "FULL", "GCV"]:
            f = qp.CustomFun(
                qp.Uniform(sampler(dimension=1, seed=7, order="RADICAL INVERSE")),
                lambda x: -1 - x[:, 0],
            )
            try:
                value, data = criterion(
                    f, n_init=32, n_limit=32, abs_tol=10, errbd_type=mode
                ).integrate()
                print(criterion.__name__, mode, value, data.bounds_half_width)
            except Exception as exc:
                print(criterion.__name__, mode, type(exc).__name__, str(exc))

    x = qp.Lattice(3, seed=11)(8)
    k = qp.KernelShiftInvarCombined(3, scale=1, lengthscales=[1, .5, .25])
    K = k(x[:, None, :], x[None, :, :])
    print("Combined symmetry error:", np.max(np.abs(K - K.T)))


def digital_column():
    for mode in ["LMS", "DS", "LMS DS"]:
        design = qp.DigitalNetB2(2, seed=11, randomize=mode, t=32)
        criterion = qp.CubQMCBayesNetG(qp.Keister(design), n_init=8, n_limit=16)
        xb = design(8, return_binary=True, warn=False)
        x = xb * 2.0**(-design.t)
        differences = (xb ^ xb[0]) * 2.0**(-design.t)
        kernel = qp.KernelDigShiftInvar(d=2, t=design.t, alpha=1, weights=.05)
        truth = np.sqrt(8) * qp.fwht(kernel(xb, xb[0]))
        for label, points in [("raw", x), ("XOR differences", differences)]:
            lam, _, factor = criterion._shift_inv_kernel_digital(
                points, 1, .5, True, 1, False
            )
            print(mode, label, np.max(np.abs(factor * lam - truth)))


def cancellation():
    n, weight = 1024, 1e-12
    x = (np.arange(n) / n)[:, None]
    kernel = qp.KernelShiftInvar(d=1, alpha=1, scale=1, weights=weight)
    full = kernel(x, x[0], stable=True)
    t = x[:, 0]
    remainder = weight * 2 * np.pi**2 * (t*t - t + 1/6)
    print("Full subtraction:", full.mean() - 1)
    print("Direct remainder:", remainder.mean())
    print("Known value:", weight * np.pi**2 / (3*n*n))


def si_ordering():
    n = 16
    v = np.arange(1, n + 1, dtype=float) / n
    for order in ("RADICAL INVERSE", "LINEAR", "GRAY"):
        x = qp.Lattice(2, generating_vector=np.array([1, 3], dtype=np.uint64),
                       m_max=4,
                       order=order, randomize=False)(n, warn=False)
        u = (x[:, None, :] - x[None, :, :]) % 1
        dense = np.prod(1 + (np.pi**2 / 4) * (u*u - u + 1/6), axis=-1)
        k = qp.KernelShiftInvar(2, alpha=1, weights=1/8)
        column = k(x, x[0])
        print(order, "column error:", np.max(np.abs(column - dense[:, 0])))
        fast = qp.ifftbr(qp.fftbr(v) * (np.sqrt(n) * qp.fftbr(column)))
        error = np.max(np.abs(fast - dense @ v))
        print(order, "matvec error:", error)


def dsi_moments():
    grid = np.arange(4)[:, None] / 4
    dsi = qp.KernelDigShiftInvar(1, alpha=1, t=2, scale=1, weights=1)
    gram = dsi(grid[:, None, :], grid[None, :, :])
    print("DSI row means:", gram.mean(axis=1))
    print("DSI overall mean:", gram.mean(), "expected quantized moment:", 17/16)
    print("DSI single moment hook:", dsi.single_integral_01d(grid))
    print("DSI double moment hook:", dsi.double_integral_01d())
    print("Full-grid discrepancy using quantized moment:", gram.mean() - 17/16)
    print("Full-grid discrepancy using current hooks:",
          gram.mean() - 2 * np.mean(dsi.single_integral_01d(grid))
          + dsi.double_integral_01d())


def dsi_structure():
    n, d, t = 8, 2, 32
    v = np.arange(1, n + 1, dtype=float) / n
    for order in ("RADICAL INVERSE", "GRAY"):
        for mode in (False, "DS", "LMS", "LMS DS", "NUS"):
            design = qp.DigitalNetB2(dimension=d, seed=11, randomize=mode,
                                     order=order, t=t)
            xb = design(n, return_binary=True, warn=False)
            kernel = qp.KernelDigShiftInvar(d=d, t=t, alpha=1, scale=1, weights=.05)
            dense = kernel(xb[:, None, :], xb[None, :, :])
            col = kernel(xb, xb[0])
            spectrum = np.sqrt(n) * qp.fwht(col)
            fast = qp.fwht(spectrum * qp.fwht(v))
            group = col[np.bitwise_xor.outer(np.arange(n), np.arange(n))]
            print(order, mode, "matvec error:", np.max(np.abs(fast - dense @ v)),
                  "XOR structure error:", np.max(np.abs(group - dense)),
                  "symmetry error:", np.max(np.abs(dense - dense.T)),
                  "min dense eigenvalue:", np.linalg.eigvalsh(dense).min())


def nus_point_structure():
    # Compare binary point structure separately from kernel Gram structure.
    for n, d in [(8, 2), (16, 3), (32, 5)]:
        for seed in [7, 11, 19]:
            for mode in ["LMS DS", "NUS"]:
                design = qp.DigitalNetB2(dimension=d, seed=seed,
                                         randomize=mode,
                                         order="RADICAL INVERSE", t=32)
                xb = design(n, return_binary=True, warn=False)
                idx = np.arange(n)
                xor_idx = np.bitwise_xor.outer(idx, idx)
                actual_xor = xb[:, None, :] ^ xb[None, :, :]
                expected_xor = xb[xor_idx] ^ xb[0]
                point_mismatches = np.count_nonzero(actual_xor != expected_xor)
                kernel = qp.KernelDigShiftInvar(d=d, t=32, alpha=1,
                                                scale=1, weights=.05)
                dense = kernel(xb[:, None, :], xb[None, :, :])
                col = kernel(xb, xb[0])
                group_error = np.max(np.abs(dense - col[xor_idx]))
                v = np.arange(1, n+1, dtype=float) / n
                spectrum = np.sqrt(n) * qp.fwht(col)
                fast = qp.fwht(spectrum * qp.fwht(v))
                matvec_error = np.max(np.abs(fast - dense @ v))
                print(f"n={n:2d} d={d} seed={seed:2d} {mode:6s} "
                      f"XOR mismatches={point_mismatches:5d} "
                      f"Gram error={group_error:.3e} "
                      f"Matvec error={matvec_error:.3e}")


PROBES = {
    "bayes-and-symmetry": bayes_and_symmetry,
    "digital-column": digital_column,
    "cancellation": cancellation,
    "si-ordering": si_ordering,
    "dsi-moments": dsi_moments,
    "dsi-structure": dsi_structure,
    "nus-point-structure": nus_point_structure,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", choices=["all", *PROBES], default="all")
    args = parser.parse_args()
    print("Python:", sys.version)
    print("Platform:", platform.platform())
    print("NumPy:", np.__version__)
    for package in ("qmcpy", "scipy", "qmctoolscl", "scikit-learn", "torch"):
        try:
            print(f"{package} version:", metadata.version(package))
        except metadata.PackageNotFoundError:
            print(f"{package} distribution metadata unavailable")
    print("QMCPy module:", qp.__file__)
    try:
        source = Path(qp.__file__).resolve().parent.parent
        revision = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
        ).strip()
        print("QMCPy source revision:", revision)
        print("Source worktree status:", subprocess.check_output(
            ["git", "-C", str(source), "status", "--short"], text=True
        ).strip() or "clean")
    except (OSError, subprocess.CalledProcessError):
        print("QMCPy source revision unavailable; record installed version separately.")
    names = PROBES if args.probe == "all" else [args.probe]
    failed = []
    for name in names:
        print("\n===", name, "===")
        try:
            PROBES[name]()
        except Exception as exc:
            failed.append(name)
            print("Probe could not complete:", type(exc).__name__, str(exc))
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
