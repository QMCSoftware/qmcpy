from decimal import Decimal, localcontext
from inspect import signature
from math import prod
import unittest
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad
from scipy.stats import qmc

from qmcpy import KernelUnanchored, KernelWarnock, KernelWeightedL2Star, squared_discrepancy


WEIGHTED = (KernelWeightedL2Star, KernelUnanchored)
KERNELS = (*WEIGHTED, KernelWarnock)
MODES = ("none", "empty", "one_iid")


def _reference(x, w, scale, gamma=None, bridge=False):
    """Evaluate full products with 80 digits, including the unreduced integral terms."""
    with localcontext() as ctx:
        ctx.prec = 80
        points = [list(map(Decimal.from_float, row)) for row in x]
        weights = list(map(Decimal.from_float, w))
        c = Decimal.from_float(scale)
        d = x.shape[1]

        def product(terms):
            if gamma is None:
                return prod(terms)
            return prod(1 + Decimal.from_float(g) * a for g, a in zip(gamma, terms))

        def pair(u, v):
            return min(u, v) - u * v if bridge else 1 - max(u, v)

        def single(u):
            return u * (1 - u) / 2 if bridge else (1 - u**2) / 2

        total = sum(wi * wj * product(pair(u, v) for u, v in zip(p, q))
                    for p, wi in zip(points, weights) for q, wj in zip(points, weights))
        mean = sum(wi * product(single(u) for u in p) for p, wi in zip(points, weights))
        double = product([Decimal(1) / (12 if bridge else 3)] * d)
        diagonal = product([Decimal(1) / (6 if bridge else 2)] * d)
        raw = total - 2 * mean + double
        return [float(c * raw), float(raw / double), float(raw / (diagonal - double))]


class StarAndUnanchoredTest(unittest.TestCase):

    def test_exact_midpoints(self):
        for cls, empty, iid, two_d in (
            (KernelWeightedL2Star, 1 / 16, 1 / 2, 71 / 288),
            (KernelUnanchored, 1 / 13, 1, 59 / 288),
            (KernelWarnock, 1 / 4, 1 / 2, 23 / 288),
        ):
            with self.subTest(kernel=cls.__name__):
                values = [squared_discrepancy([[0.5]], cls(1), normalization=m) for m in MODES]
                np.testing.assert_allclose(values, [1 / 12, empty, iid], rtol=1e-14, atol=0)
                np.testing.assert_allclose(squared_discrepancy([[0.5, 0.5]], cls(2)), two_d,
                                           rtol=1e-14, atol=0)

    def test_integrals_and_boundaries(self):
        for cls in KERNELS:
            kernel = cls(1, scale=2.5)
            for u in (0., 0.25, 0.5, 0.875, 1.):
                x = np.array([u])
                single = quad(lambda t: kernel(x, np.array([t])), 0, 1, points=[u])[0]
                np.testing.assert_allclose(kernel.single_integral_01d(x), single, rtol=1e-13, atol=0)
            double = quad(lambda u: kernel.single_integral_01d(np.array([u])), 0, 1)[0]
            diagonal = quad(lambda u: kernel(np.array([u]), np.array([u])), 0, 1)[0]
            np.testing.assert_allclose(kernel.double_integral_01d(), double, rtol=1e-13, atol=0)
            expected = (kernel._expected_diagonal() if cls is KernelWarnock
                        else 2.5 + kernel._expected_diagonal_remainder())
            np.testing.assert_allclose(expected, diagonal, rtol=1e-13, atol=0)
            ends = np.array([[0], [1]], dtype=np.uint8)
            expected = {KernelWeightedL2Star: [5., 2.5], KernelUnanchored: [2.5, 2.5],
                        KernelWarnock: [2.5, 0.]}
            np.testing.assert_allclose(kernel(ends, ends), expected[cls], rtol=1e-14, atol=0)
        tiny = KernelUnanchored(1).kernel_minus_constant(np.array([1e-18]), np.array([0.5]))
        np.testing.assert_allclose(tiny, 5e-19, rtol=1e-14, atol=0)

    def test_warnock_against_scipy(self):
        for n, d in ((7, 2), (16, 4), (31, 7), (5, 64)):
            x = np.random.default_rng(646).random((n, d))
            with self.subTest(n=n, d=d):
                ref = qmc.discrepancy(x, method="L2-star")**2
                np.testing.assert_allclose(squared_discrepancy(x, KernelWarnock(d)), ref,
                                           rtol=1e-12, atol=0)

    def test_small_warnock_products(self):
        for d, scale in ((64, 1.0), (128, 1e-18), (700, 1e100)):
            kernel = KernelWarnock(d, scale=scale)
            x = np.full(d, 0.5)
            for value, factor in ((kernel(x, x), Decimal("0.5")),
                                  (kernel.single_integral_01d(x), Decimal("0.375")),
                                  (kernel.double_integral_01d(), Decimal(1) / 3)):
                expected = float(Decimal.from_float(scale) * factor**d)
                self.assertGreater(expected, 0)
                np.testing.assert_allclose(value, expected, rtol=1e-13, atol=0)

    def test_batched_weights_and_scales_against_decimal(self):
        x = np.random.default_rng(646).integers(0, 17, (5, 4)) / 16
        w = np.array([1, 1, 2, 5, 7]) / 16
        scales = np.array([1e-18, 2.5])
        for cls in KERNELS:
            for first in ((0.125, 1e-18) if cls in WEIGHTED else (None,)):
                if cls in WEIGHTED:
                    gamma = first / np.arange(1., 5.) ** np.array([2, 3, 4])[:, None]
                    kernel = cls(4, scale=scales[:, None, None], weights=gamma)
                    ref = np.array([[_reference(x, w, s, g, cls is KernelUnanchored)
                                     for g in gamma] for s in scales])
                else:
                    kernel = cls(4, scale=scales[:, None])
                    ref = np.array([_reference(x, w, s) for s in scales])
                for i, mode in enumerate(MODES):
                    with self.subTest(kernel=cls.__name__, first=first, mode=mode):
                        for budget in (64, 0.004):
                            actual = squared_discrepancy(x, kernel, w, normalization=mode,
                                                        memory_budget_mib=budget)
                            self.assertEqual(actual.shape, ref.shape[:-1])
                            np.testing.assert_allclose(actual, ref[..., i], rtol=2e-13, atol=0)

    def test_lattice_still_uses_partial_blocks(self):
        x = np.arange(8)[:, None] / 8
        for cls in KERNELS:
            kernel = cls(1)
            with patch.object(kernel, "compiled_parsed___call__",
                              wraps=kernel.compiled_parsed___call__) as evaluate:
                result = squared_discrepancy(x, kernel, memory_budget_mib=0.001)
            sizes = [(a[0].shape[0], a[1].shape[1]) for a, _ in evaluate.call_args_list]
            self.assertEqual(sizes, [(p, q) for p in (3, 3, 2) for q in (3, 3, 2)])
            np.testing.assert_allclose(result, squared_discrepancy(x, kernel), rtol=1e-12, atol=0)

    def test_empty_zero_and_invalid_denominators(self):
        empty = np.empty((0, 3))
        for cls, j, h in ((KernelWeightedL2Star, 4 / 3, 3 / 2),
                          (KernelUnanchored, 13 / 12, 7 / 6), (KernelWarnock, 1 / 3, 1 / 2)):
            scales = np.array([1e-18, 2.5])
            kernel = cls(3, scale=scales[:, None])
            for m, ref in zip(MODES, (scales * j**3, np.ones(2), np.full(2, j**3 / (h**3 - j**3)))):
                np.testing.assert_allclose(squared_discrepancy(empty, kernel, normalization=m),
                                           ref, rtol=1e-13, atol=0)
        for cls in WEIGHTED:
            constant = cls(3, scale=2.5, weights=0.)
            self.assertEqual(squared_discrepancy(np.zeros((2, 3)), constant), 0)
            with self.assertRaisesRegex(ValueError, "denominator"):
                squared_discrepancy(empty, constant, normalization="one_iid")
        for m in ("empty", "one_iid"):
            with self.assertRaisesRegex(ValueError, "denominator"):
                squared_discrepancy(np.empty((0, 200)), KernelWarnock(200, scale=1e-270), normalization=m)

    def test_validation_and_dispatch(self):
        with self.assertRaises(TypeError):
            KernelWarnock(1, weights=1)
        for cls in KERNELS:
            kernel = cls(1)
            x = np.array([0.25])
            params = kernel.get_batch_params(0)
            call = kernel.parsed___call__
            signature(call).bind(x, x, params, None, extra=True)
            self.assertEqual(call(x0=x, x1=x, batch_params=params), kernel(x, x))
            with self.assertRaises(TypeError):
                call(x, x, params, typo=True)
            with self.assertRaises(AssertionError):
                cls(1, scale=0)
            with self.assertRaisesRegex(ValueError, "quadrature weights"):
                squared_discrepancy([[0.], [1.]], kernel, weights=[0.4, 0.5])
            for z in (np.nan, np.inf, -0.1, 1.1):
                bad = np.array([z])
                for func, args in ((kernel, (x, bad)), (kernel, (bad, x)),
                                   (kernel.single_integral_01d, (bad,))):
                    with self.assertRaisesRegex(ValueError, "unit cube"):
                        func(*args)

    def test_torch_cpu_values_and_gradients(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch is unavailable")
        for cls, factor, mean, dx, dt in ((KernelWeightedL2Star, 1.25, 1 + 15 / 32, 0., -1.),
                                         (KernelUnanchored, 1 + 1 / 16, 1 + 3 / 32, 0.25, -0.25),
                                         (KernelWarnock, 0.25, 15 / 32, 0., -1.)):
            s = torch.tensor([[1e-18], [2.5]], dtype=torch.float64)
            kernel = cls(1, scale=s, torchify=True)
            x = torch.tensor([[0.25]], dtype=torch.float64, requires_grad=True)
            t = torch.tensor([0.75], dtype=torch.float64, requires_grad=True)
            full = kernel(x, t)
            ds, gx, gt = torch.autograd.grad(full.sum(), (kernel.raw_scale, x, t))
            for actual, expected in ((full, s * factor), (kernel.single_integral_01d(x), s * mean),
                                     (ds, full), (gx, s.sum().reshape_as(x) * dx),
                                     (gt, s.sum().reshape_as(t) * dt)):
                torch.testing.assert_close(actual, expected, rtol=1e-13, atol=0)
            if cls in WEIGHTED:
                tiny = cls(1, weights=torch.tensor([1e-18], dtype=torch.float64), torchify=True)
                value = tiny.kernel_minus_constant(x, t)
                torch.testing.assert_close(value, torch.full_like(value, (factor - 1) * 1e-18),
                                           rtol=1e-13, atol=0)
            with self.assertRaisesRegex(TypeError, "NumPy"):
                squared_discrepancy([[0.5]], kernel)
