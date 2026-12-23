from fractions import Fraction
from math import prod
import unittest
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad

from qmcpy import KernelSymmetric, squared_discrepancy


MODES = ("none", "empty", "one_iid")


def _reference(x, w, scale, gamma):
    """Use exact rational arithmetic on the supplied floats and full kernel factors."""
    points = [list(map(Fraction, row)) for row in x]
    weights = list(map(Fraction, w))
    g = list(map(Fraction, gamma))

    def pair(p, q):
        return prod(1 - a + 2 * a * (1 - abs(u - v)) for a, u, v in zip(g, p, q))

    def mean(p):
        return prod(1 + 2 * a * u - 2 * a * u**2 for a, u in zip(g, p))

    total = sum(wi * wj * pair(p, q) for wi, p in zip(weights, points)
                for wj, q in zip(weights, points))
    single = sum(wi * mean(p) for wi, p in zip(weights, points))
    double = prod(1 + a / 3 for a in g)
    diagonal = prod(1 + a for a in g)
    raw = total - 2 * single + double
    return [float(Fraction(scale) * raw), float(raw / double), float(raw / (diagonal - double))]


class SymmetricKernelTest(unittest.TestCase):

    def test_published_examples_and_legacy_mismatch(self):
        kernel = KernelSymmetric(1)
        for points, ref in (([[0.5]], [1 / 3, 1 / 4, 1 / 2]),
                            ([[0.25], [0.75]], [1 / 12, 1 / 16, 1 / 8])):
            values = [squared_discrepancy(points, kernel, normalization=m) for m in MODES]
            np.testing.assert_allclose(values, ref, rtol=1e-14, atol=0)
        x = np.array([[0.25], [0.75]])
        np.testing.assert_array_equal(kernel(x[:, None], x), [[2., 1.], [1., 2.]])
        legacy = 2 - abs(x - x.T)
        self.assertAlmostEqual(legacy.mean() - 2 * 11 / 8 + 4 / 3, 1 / 3)

    def test_integrals_by_quadrature(self):
        for g in (0., 0.125, 1., 2.5):
            kernel = KernelSymmetric(1, weights=g, scale=2.5)

            def k(u, v):
                return 2.5 * (1 + g * (1 - 2 * abs(u - v)))

            def single(u):
                return quad(lambda v: k(u, v), 0, 1, points=[u])[0]

            x = np.array([0., 0.25, 0.5, 0.875, 1.])
            np.testing.assert_allclose(kernel.single_integral_01d(x[:, None]), [single(u) for u in x],
                                       rtol=1e-14, atol=0)
            self.assertAlmostEqual(kernel.double_integral_01d(), quad(single, 0, 1)[0])
            self.assertAlmostEqual(2.5 + kernel._expected_diagonal_remainder(),
                                   quad(lambda u: k(u, u), 0, 1)[0])

    def test_opposite_endpoints_and_tiny_values(self):
        kernel = KernelSymmetric(1)
        ends = np.array([[0], [1]], dtype=np.uint8)
        np.testing.assert_array_equal(kernel(ends[:, None], ends), [[2, 0], [0, 2]])
        np.testing.assert_array_equal(kernel.kernel_minus_constant(ends[:, None], ends), [[1, -1], [-1, 1]])
        near = np.array([[1e-18], [1e-12], [0.]])
        far = np.array([[1.], [1.], [np.nextafter(1., 0.)]])
        for a, b in ((near, far), (far, near)):
            np.testing.assert_allclose(kernel(a, b), [2e-18, 2e-12, np.spacing(1.)], rtol=1e-14, atol=0)
        self.assertAlmostEqual(KernelSymmetric(2)(near[:2].T, far[:2].T) / 4e-30, 1.)
        tiny = KernelSymmetric(1, scale=1e-18, weights=1e-18)
        np.testing.assert_allclose(tiny.kernel_minus_constant(ends[0], ends[1]), -1e-36, rtol=1e-14, atol=0)

    def test_small_factor_amplified_by_other_coordinates(self):
        # Compute exact products of the supplied binary floats before subtracting one.
        for d, gap in ((56, 2.0**-55), (60, 1e-18), (60, 1e-12), (100, 2.0**-55)):
            kernel = KernelSymmetric(d)
            exact = Fraction(gap) * 2**d
            for j in (0, d // 2, d - 1):
                with self.subTest(d=d, gap=gap, j=j):
                    x, t = np.zeros((2, d))
                    x[j], t[j] = gap, 1.
                    self.assertEqual(kernel(x, t), float(exact))
                    self.assertEqual(kernel.kernel_minus_constant(x, t), float(exact - 1))

    def test_many_contracting_factors_in_different_orders(self):
        # No single factor is close to zero, but the first 54 halves give
        # a product whose difference from one rounds to -1 in float64.
        x = np.zeros(108)
        t = np.repeat([0.75, 0.], 54)
        kernel = KernelSymmetric(108)
        for order in (t, t[::-1], np.tile([0.75, 0.], 54)):
            self.assertEqual(kernel(x, order), 1.)
            self.assertEqual(kernel.kernel_minus_constant(x, order), 0.)

    def test_signed_and_tiny_factors_in_one_batch(self):
        # The first 56 factors multiply to 1. The last factor can be
        # negative or differ from 1 by less than machine precision.
        d = 57
        x, t = np.zeros((2, d))
        x[0], t[0], t[-1] = 2.0**-56, 1., 1.
        g = np.ones((3, d))
        g[:, -1] = [3., 1e-18, 0.]
        g[-1, :] = 1e-18
        for order in (np.arange(d), np.arange(d)[::-1]):
            kernel = KernelSymmetric(d, weights=g[:, order], scale=2.5)
            values = kernel.kernel_minus_constant(x[order], t[order])
            np.testing.assert_allclose(values, 2.5 * np.array([-3., -1e-18, 53e-18]),
                                       rtol=1e-14, atol=0)

    def test_discrepancy_with_amplified_remainder(self):
        d = 56
        x = np.zeros((2, d))
        x[:, 0] = [1e-12, 1.]
        kernel = KernelSymmetric(d)
        ref = _reference(x, [0.5, 0.5], 1., np.ones(d))
        for budget in (64, 0.003):
            values = [squared_discrepancy(x, kernel, normalization=m, memory_budget_mib=budget)
                      for m in MODES]
            np.testing.assert_allclose(values, ref, rtol=1e-14, atol=0)

    def test_signed_entries_and_positive_semidefiniteness(self):
        x = np.vstack(([0., 0.], [1., 0.], np.random.default_rng(646).random((10, 2))))
        kernel = KernelSymmetric(2, weights=[[0., 0.], [1e-18, 0.], [1., 1.], [2.5, 0.5]])
        gram = kernel(x[:, None], x)
        self.assertLess(gram[-1, 0, 1], 0)
        np.testing.assert_array_equal(gram, gram.swapaxes(-1, -2))
        for matrix in gram:
            eig = np.linalg.eigvalsh(matrix)
            self.assertGreaterEqual(eig[0], -len(x) * np.finfo(float).eps * eig[-1])

    def test_batched_dense_and_chunked_against_exact_reference(self):
        x = np.random.default_rng(646).integers(0, 17, (5, 4)) / 16
        w = np.array([1, 1, 2, 5, 7]) / 16
        scales = np.array([1e-18, 2.5])
        for first in (0.125, 1e-18):
            gamma = first / np.arange(1., 5.) ** np.array([2, 3, 4])[:, None]
            kernel = KernelSymmetric(4, weights=gamma, scale=scales[:, None, None])
            ref = np.array([[_reference(x, w, s, g) for g in gamma] for s in scales])
            for i, mode in enumerate(MODES):
                for budget in (64, 0.016):
                    with self.subTest(first=first, mode=mode, budget=budget):
                        value = squared_discrepancy(x, kernel, w, normalization=mode, memory_budget_mib=budget)
                        self.assertEqual(value.shape, (2, 3))
                        np.testing.assert_allclose(value, ref[..., i], rtol=1e-13, atol=0)

    def test_zero_weights_empty_sets_and_lattice_dispatch(self):
        x = np.arange(8)[:, None] / 8
        kernel = KernelSymmetric(2, weights=[1., 0.], scale=2.5)
        with patch.object(kernel, "kernel_minus_constant", wraps=kernel.kernel_minus_constant) as pair:
            value = squared_discrepancy(np.hstack((x, x)), kernel)
            self.assertEqual(pair.call_args.args[1].shape, (1, 8, 2))
        self.assertAlmostEqual(value, squared_discrepancy(x, KernelSymmetric(1, scale=2.5)))
        empty = np.empty((0, 2))
        for mode, ref in zip(MODES, (2.5 * 4 / 3, 1., 2.)):
            self.assertAlmostEqual(squared_discrepancy(empty, kernel, normalization=mode), ref)
        constant = KernelSymmetric(2, weights=0.)
        self.assertEqual(squared_discrepancy([[0., 1.]], constant), 0.)
        for points in (empty, [[0., 1.]]):
            with self.assertRaisesRegex(ValueError, "denominator"):
                squared_discrepancy(points, constant, normalization="one_iid")

    def test_validation(self):
        kernel = KernelSymmetric(1)
        good = np.array([0.25])
        for evaluate in (kernel, kernel.kernel_minus_constant):
            with self.assertRaisesRegex(ValueError, "unit cube"):
                evaluate(good, np.array([np.nan]))
            with self.assertRaisesRegex(ValueError, "unit cube"):
                evaluate(np.array([-0.1]), good)
        for direct in (False, True):
            with self.assertRaises(TypeError):
                kernel(good, good, _return_remainder=direct, typo=True)
        with self.assertRaises(AssertionError):
            KernelSymmetric(1, weights=-1)
        with self.assertRaisesRegex(ValueError, "quadrature weights"):
            squared_discrepancy([[0.], [1.]], kernel, weights=[0.4, 0.5])

    def test_torch_cpu_values_and_gradients(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch is unavailable")
        s = torch.tensor([[2.5], [1e-18]], dtype=torch.float64)
        g = torch.tensor([[1.], [1e-18]], dtype=torch.float64)
        kernel = KernelSymmetric(1, torchify=True, scale=s, weights=g)
        for u, v in ((0.25, 0.625), (0.0625, 0.9375)):
            x = torch.tensor([[u]], dtype=torch.float64, requires_grad=True)
            t = torch.tensor([v], dtype=torch.float64, requires_grad=True)
            term = 1 - 2 * (v - u)
            full = kernel(x, t)
            ds, dg, dx, dt = torch.autograd.grad(full.sum(), (kernel.raw_scale, kernel.raw_lengthscales, x, t))
            for actual, expected in (
                (full, s * (1 + g * term)), (kernel.kernel_minus_constant(x, t), s * g * term),
                (kernel.single_integral_minus_constant_01d(x), s * g * (2 * u * (1 - u))),
                (kernel.double_integral_minus_constant_01d(), (s * g / 3).flatten()),
                (ds, full), (dg, 2 * s * g.sqrt() * term),
                (dx, (2 * s * g).sum().reshape_as(x)), (dt, -dx.flatten()),
            ):
                torch.testing.assert_close(actual, expected, rtol=1e-13, atol=0)
        ends = torch.tensor([[0], [1]], dtype=torch.uint8)
        self.assertEqual(kernel(ends[0], ends[1])[0].item(), 0.)

        # Amplifying a small factor also amplifies its input derivative.
        d = 56
        kernel = KernelSymmetric(d, torchify=True, weights=torch.ones(d, dtype=torch.float64))
        x, t = torch.zeros((2, d), dtype=torch.float64)
        x[0], t[0] = 2.0**-55, 1.
        x.requires_grad_()
        remainder = kernel.kernel_minus_constant(x, t)
        self.assertEqual(remainder.item(), 1.)
        dx, ds = torch.autograd.grad(remainder, (x, kernel.raw_scale))
        self.assertEqual(dx[0].item(), 2.0**56)
        self.assertEqual(ds.item(), 1.)
