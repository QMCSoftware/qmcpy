from decimal import Decimal, localcontext
from inspect import signature
from math import prod
import unittest
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad
from scipy.stats import qmc

from qmcpy import KernelMixture, KernelWrapAround, squared_discrepancy


CASES = ((KernelWrapAround, "WD"), (KernelMixture, "MD"))
MODES = ("none", "empty", "one_iid")


def _reference(method, x, w, gamma, scale):
    """Evaluate the original full products and sums, independently of the recurrence."""
    with localcontext() as ctx:
        ctx.prec = 80
        c = Decimal.from_float(scale)
        g = list(map(Decimal.from_float, gamma))
        points = [list(map(Decimal.from_float, row)) for row in x]
        weights = list(map(Decimal.from_float, w))
        half = Decimal("0.5")

        def pair(u, v):
            r = abs(u - v)
            if method == "WD":
                return half - r * (1 - r)
            return Decimal(7) / 8 - abs(u - half) / 4 - abs(v - half) / 4 - 3 * r / 4 + r**2 / 2

        def single(u):
            h = abs(u - half)
            return Decimal(2) / 3 - h / 4 - h**2 / 4

        total = sum(
            wi * wj * prod(1 + a * pair(u, v) for a, u, v in zip(g, p, q))
            for wi, p in zip(weights, points) for wj, q in zip(weights, points)
        )
        if method == "WD":
            # The uniform mean is constant. Combine the two integral terms here.
            double = prod(1 + a / 3 for a in g)
            diagonal = prod(1 + a / 2 for a in g)
            raw = total - double
        else:
            mean = sum(wi * prod(1 + a * single(u) for a, u in zip(g, p))
                       for wi, p in zip(weights, points))
            double = prod(1 + 7 * a / 12 for a in g)
            diagonal = prod(1 + 3 * a / 4 for a in g)
            raw = total - 2 * mean + double
        return [float(c * raw), float(raw / double), float(raw / (diagonal - double))]


class ProductKernelTest(unittest.TestCase):

    def test_scipy_and_midpoint(self):
        for cls, method in CASES:
            for n, d in ((7, 2), (16, 4), (31, 7)):
                x = np.random.default_rng(646).random((n, d))
                with self.subTest(kernel=method, n=n, d=d):
                    np.testing.assert_allclose(squared_discrepancy(x, cls(d)),
                                               qmc.discrepancy(x, method=method), rtol=1e-12, atol=0)
            expected = (1 / 6, 1 / 8, 1) if method == "WD" else (1 / 8, 3 / 38, 3 / 4)
            results = [squared_discrepancy([[0.5]], cls(1), normalization=m) for m in MODES]
            np.testing.assert_allclose(results, expected, rtol=1e-14, atol=0)

    def test_coordinate_integrals_by_quadrature(self):
        for cls, method in CASES:
            kernel = cls(1, scale=2.5, weights=0.125)
            for u in (0., 0.25, 0.5, 0.875, 1.):
                x = np.array([u])
                single = quad(lambda t: kernel(x, np.array([t])), 0, 1, points=[0.5, u])[0]
                with self.subTest(kernel=method, x=u):
                    np.testing.assert_allclose(kernel.single_integral_01d(x), single, rtol=1e-13, atol=0)
            double = quad(lambda u: kernel.single_integral_01d(np.array([u])), 0, 1, points=[0.5])[0]
            diagonal = quad(lambda u: kernel(np.array([u]), np.array([u])), 0, 1, points=[0.5])[0]
            np.testing.assert_allclose(kernel.double_integral_01d(), double, rtol=1e-13, atol=0)
            np.testing.assert_allclose(kernel._expected_diagonal_remainder(), diagonal - 2.5, rtol=1e-13, atol=0)

    def test_batched_decaying_weights_dense_and_chunked(self):
        x = np.random.default_rng(646).integers(0, 17, (5, 4)) / 16
        w = np.array([1, 1, 2, 5, 7]) / 16
        scales = np.array([1e-18, 2.5])
        for cls, method in CASES:
            for first in (0.125, 1e-18):
                gamma = first / np.arange(1., 5.) ** np.array([2, 3, 4])[:, None]
                kernel = cls(4, weights=gamma, scale=scales[:, None, None])
                ref = np.array([[_reference(method, x, w, g, s) for g in gamma] for s in scales])
                for i, mode in enumerate(MODES):
                    with self.subTest(kernel=method, gamma=first, mode=mode):
                        for budget in (64, 0.012):
                            actual = squared_discrepancy(x, kernel, w, normalization=mode,
                                                        memory_budget_mib=budget)
                            self.assertEqual(actual.shape, (2, 3))
                            np.testing.assert_allclose(actual, ref[..., i], rtol=2e-13, atol=0)

    def test_zero_weights_and_lattice_use_general_blocks(self):
        x = np.arange(8)[:, None] / 8
        for cls, method in CASES:
            kernel = cls(2, weights=[0, 1])
            points = np.hstack((x, x))
            with patch.object(kernel, "kernel_minus_constant", wraps=kernel.kernel_minus_constant) as pair:
                actual = squared_discrepancy(points, kernel, memory_budget_mib=0.001)
            shapes = [(a.shape[0], b.shape[1]) for (a, b), _ in pair.call_args_list]
            self.assertEqual(shapes, [(2, 2)] * 16)
            np.testing.assert_allclose(actual, qmc.discrepancy(x, method=method), rtol=1e-12, atol=0)
            self.assertEqual(squared_discrepancy(points, cls(2, weights=0)), 0.0)

    def test_empty_and_invalid_denominators(self):
        empty = np.empty((0, 3))
        for cls, method in CASES:
            kernel = cls(3, scale=2.5, weights=np.array([[1.], [0.125]]))
            g = np.array([1., 0.125])
            j = (1 + g / 3)**3 if method == "WD" else (1 + 7 * g / 12)**3
            h = (1 + g / 2)**3 if method == "WD" else (1 + 3 * g / 4)**3
            for mode, ref in zip(MODES, (2.5 * j, np.ones(2), j / (h - j))):
                np.testing.assert_allclose(squared_discrepancy(empty, kernel, normalization=mode),
                                           ref, rtol=1e-13, atol=0)
            for points in (empty, np.zeros((1, 3))):
                with self.assertRaisesRegex(ValueError, "denominator"):
                    squared_discrepancy(points, cls(3, weights=0), normalization="one_iid")
            with patch.object(kernel, "double_integral_01d", return_value=np.inf):
                with self.assertRaisesRegex(ValueError, "denominator"):
                    squared_discrepancy(empty, kernel, normalization="empty")

    def test_validation_and_dispatch(self):
        for cls, _ in CASES:
            kernel = cls(1)
            y = np.array([0.75])
            params = kernel.get_batch_params(0)
            call = kernel.parsed___call__
            signature(call).bind(y, y, params, None, extra=True)
            for direct in (False, True):
                actual = call(x0=y, x1=y, batch_params=params, _return_remainder=direct)
                self.assertEqual(actual, call(y, y, params, _return_remainder=direct))
                with self.assertRaises(TypeError):
                    call(y, y, params, _return_remainder=direct, typo=True)
            for invalid in (np.nan, -np.inf, np.inf, -0.1, 1.1):
                x = np.array([invalid])
                for evaluate in (kernel, kernel.kernel_minus_constant):
                    with self.assertRaisesRegex(ValueError, "unit cube"):
                        evaluate(x, y)
                    with self.assertRaisesRegex(ValueError, "unit cube"):
                        evaluate(y, x)
                for integrate in (kernel.single_integral_01d, kernel.single_integral_minus_constant_01d):
                    with self.assertRaisesRegex(ValueError, "unit cube"):
                        integrate(x)
            with self.assertRaises(AssertionError):
                cls(1, scale=0)
            with self.assertRaises(AssertionError):
                cls(1, weights=-1)
            with self.assertRaisesRegex(ValueError, "quadrature weights"):
                squared_discrepancy([[0.], [1.]], kernel, weights=[0.4, 0.5])

    def test_torch_values_and_gradients(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch is unavailable")
        # At (1/4, 5/8) neither absolute value has a kink.
        for cls, term, slope, mean, mean_slope in (
            (KernelWrapAround, 17 / 64, 1 / 4, 1 / 3, 0),
            (KernelMixture, 73 / 128, 5 / 8, 113 / 192, 3 / 8),
        ):
            s = torch.tensor([[1e-18], [2.5]], dtype=torch.float64)
            g = torch.tensor([[1.], [1e-18]], dtype=torch.float64)
            kernel = cls(1, scale=s, weights=g, torchify=True)
            x = torch.tensor([[0.25]], dtype=torch.float64, requires_grad=True)
            y = torch.tensor([0.625], dtype=torch.float64, requires_grad=True)
            full = kernel(x, y)
            remainder = kernel.kernel_minus_constant(x, y)
            single = kernel.single_integral_minus_constant_01d(x)
            ds, dg, dx, dy = torch.autograd.grad(full.sum(), (kernel.raw_scale, kernel.raw_lengthscales, x, y))
            dm = torch.autograd.grad(single.sum(), x)[0]
            for actual, expected in (
                (full, s * (1 + g * term)), (remainder, s * g * term), (single, s * g * mean),
                (ds, full), (dg, 2 * s * g.sqrt() * term),
                (dx, (s * g).sum().reshape_as(x) * slope), (dy, -dx.flatten()),
                (dm, (s * g).sum().reshape_as(x) * mean_slope),
            ):
                torch.testing.assert_close(actual, expected, rtol=1e-13, atol=0)
            with self.assertRaisesRegex(TypeError, "NumPy"):
                squared_discrepancy([[0.5]], kernel)
