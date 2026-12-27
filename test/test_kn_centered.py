from decimal import Decimal, localcontext
from inspect import signature
from math import prod
import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import qmc

from qmcpy import KernelCentered, KernelGaussian, squared_discrepancy


def _decimal_reference(x, weights, gamma, scale):
    """Evaluate the original full products and weighted sums at 80 digits."""
    with localcontext() as context:
        context.prec = 80
        w = list(map(Decimal.from_float, weights))
        g = list(map(Decimal.from_float, gamma))
        points = [[Decimal.from_float(z) - Decimal("0.5") for z in row] for row in x]
        c = Decimal.from_float(scale)
        pair = sum(
            wi * wj * prod(1 + a * (abs(u) + abs(v) - abs(u - v)) / 2
                           for a, u, v in zip(g, p, q))
            for wi, p in zip(w, points) for wj, q in zip(w, points)
        )
        single = sum(wi * prod(1 + a * abs(u) * (1 - abs(u)) / 2 for a, u in zip(g, p))
                     for wi, p in zip(w, points))
        double = prod(1 + a / 12 for a in g)
        diagonal = prod(1 + a / 4 for a in g)
        raw = pair - 2 * single + double
        return [float(c * raw), float(raw / double), float(raw / (diagonal - double))]


class CenteredKernelTest(unittest.TestCase):

    def test_parsed_call_forwards_only_supported_arguments(self):
        kernel = KernelCentered(d=1)
        x, y = np.array([0.25]), np.array([0.125])
        params = kernel.get_batch_params(0)
        call = kernel.parsed___call__
        # Match the flexible base signature, with strict checks in the helper.
        signature(call).bind()
        signature(call).bind(x, y, params, None, extra=True)
        for direct, expected in ((False, 1.25), (True, 0.25)):
            with self.subTest(remainder=direct):
                self.assertEqual(call(x, y, params, _return_remainder=direct), expected)
                self.assertEqual(call(x0=x, x1=y, batch_params=params, _return_remainder=direct), expected)
                with self.assertRaises(TypeError):
                    call(x, y, params, _return_remainder=direct, typo=True)
                with self.assertRaises(TypeError):
                    call(x, y, params, direct)
                with self.assertRaises(TypeError):
                    call(x, y, _return_remainder=direct)
        self.assertEqual(kernel(x, y, stable=True), kernel(x, y))
        with self.assertRaises(TypeError):
            kernel(x, y, stable=True, typo=True)

    def _check_point_validation(self, kernel):
        y = kernel.nptarray([0.75])
        for value in (np.nan, np.inf, -np.inf, -0.125, 1.125):
            x = kernel.nptarray([value])
            with self.subTest(value=value, backend=kernel.npt.__name__):
                for evaluate in (kernel, kernel.kernel_minus_constant):
                    for a, b in ((x, y), (y, x)):
                        with self.assertRaisesRegex(ValueError, "unit cube"):
                            evaluate(a, b)
                for integrate in (kernel.single_integral_01d, kernel.single_integral_minus_constant_01d):
                    with self.assertRaisesRegex(ValueError, "unit cube"):
                        integrate(x)
        ends = kernel.nptarray([[0.0], [1.0]])
        self.assertEqual(kernel(ends, y).tolist(), [1.0, 1.25])

    def test_centered_point_validation(self):
        self._check_point_validation(KernelCentered(d=1))

    def test_tiny_positive_scale(self):
        scales = np.array([[1e-18], [2.5]])
        kernel = KernelCentered(d=1, scale=scales)
        x = np.array([[0.75], [0.5]])
        with np.errstate(invalid="raise", divide="raise"):
            tiny = KernelCentered(d=1, scale=1e-18)
            for invalid in (0, -1, np.nan, np.inf, np.array([[1.0], [0.0]])):
                with self.subTest(scale=invalid), self.assertRaisesRegex(AssertionError, "positive"):
                    KernelCentered(d=1, scale=invalid)
        for actual, expected in (
            (kernel(x, x), scales * [1.25, 1.0]),
            (kernel.kernel_minus_constant(x, x), scales * [0.25, 0.0]),
            (kernel.single_integral_01d(x), scales * [1.09375, 1.0]),
            (kernel.single_integral_minus_constant_01d(x), scales * [0.09375, 0.0]),
            (kernel.double_integral_01d(), scales[:, 0] * (13 / 12)),
            (kernel.double_integral_minus_constant_01d(), scales[:, 0] / 12),
        ):
            np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)
        for mode, expected in (("none", 1e-18 / 12), ("empty", 1 / 13), ("one_iid", 0.5)):
            np.testing.assert_allclose(squared_discrepancy(x[1:], tiny, normalization=mode),
                                       expected, rtol=1e-14, atol=0)

    def test_torch_validation_and_tiny_scale_gradients(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch is unavailable")
        self._check_point_validation(KernelCentered(d=1, torchify=True))
        for invalid in (0, -1, np.nan, np.inf):
            with self.assertRaisesRegex(AssertionError, "positive"):
                KernelCentered(d=1, scale=invalid, torchify=True)
        s = torch.tensor([[1e-18], [2.5]], dtype=torch.float64)
        kernel = KernelCentered(d=1, scale=s, weights=torch.ones_like(s), torchify=True)
        x = torch.tensor([[0.75]], dtype=torch.float64, requires_grad=True)
        y = torch.tensor([0.875], dtype=torch.float64)
        full = kernel(x, y)
        torch.testing.assert_close(full, 1.25 * s, rtol=1e-14, atol=0)
        torch.testing.assert_close(kernel.kernel_minus_constant(x, y), s / 4, rtol=1e-14, atol=0)
        torch.testing.assert_close(kernel.single_integral_01d(x), 1.09375 * s, rtol=1e-14, atol=0)
        torch.testing.assert_close(kernel.double_integral_01d(), s[:, 0] * (13 / 12), rtol=1e-14, atol=0)
        # For x closer to the center than y, K = exp(raw_scale) * (1 + raw_weight**2 * (x - 0.5)).
        ds, dw, dx = torch.autograd.grad(full.sum(), (kernel.raw_scale, kernel.raw_lengthscales, x))
        torch.testing.assert_close(ds, 1.25 * s, rtol=1e-14, atol=0)
        torch.testing.assert_close(dw, 0.5 * s, rtol=1e-14, atol=0)
        torch.testing.assert_close(dx, s.sum().reshape_as(x), rtol=1e-14, atol=0)

    def test_scipy_centered_discrepancy(self):
        for n, d in ((7, 2), (16, 4), (31, 7)):
            x = np.random.default_rng(646).random((n, d))
            with self.subTest(n=n, d=d):
                np.testing.assert_allclose(
                    squared_discrepancy(x, KernelCentered(d=d)), qmc.discrepancy(x, method="CD"),
                    rtol=1e-12, atol=0,
                )

    def test_midpoint_and_tiny_remainders(self):
        x = np.array([[0.5]])
        endpoint = np.array([0.0])
        for gamma in (1.0, 1e-18):
            kernel = KernelCentered(d=1, weights=gamma)
            for mode, expected in (("none", gamma / 12), ("empty", gamma / (12 + gamma)),
                                   ("one_iid", 0.5)):
                with self.subTest(gamma=gamma, mode=mode):
                    np.testing.assert_allclose(squared_discrepancy(x, kernel, normalization=mode),
                                               expected, rtol=1e-14, atol=0)
            np.testing.assert_allclose(kernel.kernel_minus_constant(endpoint, endpoint),
                                       gamma / 2, rtol=1e-14, atol=0)
            np.testing.assert_allclose(kernel.single_integral_minus_constant_01d(endpoint),
                                       gamma / 8, rtol=1e-14, atol=0)
            np.testing.assert_allclose(kernel.double_integral_minus_constant_01d(),
                                       gamma / 12, rtol=1e-14, atol=0)
        self.assertEqual(kernel(endpoint, endpoint), 1)
        self.assertEqual(kernel.single_integral_01d(endpoint), 1)
        self.assertEqual(kernel.double_integral_01d(), 1)

    def test_full_products_and_zero_coordinate(self):
        kernel = KernelCentered(d=2, scale=2.5, weights=[0.0, 0.5])
        x = np.array([[0.0, 0.0], [1.0, 0.25], [0.25, 1.0]])
        y = np.array([[1.0, 0.125], [0.0, 0.75]])
        a, b = x[:, None, 1], y[None, :, 1]
        expected = 2.5 * (1 + 0.25 * (abs(a - 0.5) + abs(b - 0.5) - abs(a - b)))
        np.testing.assert_allclose(kernel(x[:, None, :], y[None, :, :]), expected)
        h = abs(x[:, 1] - 0.5)
        np.testing.assert_allclose(kernel.single_integral_01d(x), 2.5 * (1 + 0.25 * h * (1 - h)))
        np.testing.assert_allclose(kernel.double_integral_01d(), 2.5 * (1 + 0.5 / 12))
        np.testing.assert_allclose(squared_discrepancy(x, kernel),
                                   2.5 * 0.5 * qmc.discrepancy(x[:, 1:], method="CD"))

    def test_decaying_weights_batched_dense_and_partial_blocks(self):
        x = np.random.default_rng(646).integers(0, 17, (5, 4)) / 16
        w = np.array([1, 1, 2, 5, 7]) / 16
        scales = np.array([0.75, 2.5])
        for first in (0.5, 1e-18):
            gamma = first / np.arange(1., 5.) ** np.array([2, 3, 4])[:, None]
            kernel = KernelCentered(d=4, scale=scales[:, None, None], weights=gamma)
            reference = np.array([[_decimal_reference(x, w, g, scale) for g in gamma]
                                  for scale in scales])
            for i, mode in enumerate(("none", "empty", "one_iid")):
                with self.subTest(first=first, normalization=mode):
                    dense = squared_discrepancy(x, kernel, w, normalization=mode)
                    # Five points in blocks of three and two.
                    blocked = squared_discrepancy(x, kernel, w, normalization=mode,
                                                  memory_budget_mib=0.012)
                    self.assertEqual(dense.shape, (2, 3))
                    for actual in (dense, blocked):
                        np.testing.assert_allclose(actual, reference[..., i], rtol=1e-13, atol=0)

    def test_lattice_still_uses_pairwise_blocks(self):
        x = np.arange(8)[:, None] / 8
        kernel = KernelCentered(d=1)
        with patch.object(kernel, "kernel_minus_constant", wraps=kernel.kernel_minus_constant) as pair:
            actual = squared_discrepancy(x, kernel, memory_budget_mib=0.001)
        shapes = [(a.shape[0], b.shape[1]) for (a, b), _ in pair.call_args_list]
        self.assertEqual(shapes, [(p, q) for p in (3, 3, 2) for q in (3, 3, 2)])
        np.testing.assert_allclose(actual, qmc.discrepancy(x, method="CD"), rtol=1e-12, atol=0)

    def test_empty_sets_and_undefined_normalization(self):
        x = np.empty((0, 3))
        gamma = np.array([[0.25], [1.0]])
        kernel = KernelCentered(d=3, scale=2.5, weights=gamma)
        j = (1 + gamma[:, 0] / 12)**3
        h = (1 + gamma[:, 0] / 4)**3
        np.testing.assert_allclose(squared_discrepancy(x, kernel), 2.5 * j)
        np.testing.assert_allclose(squared_discrepancy(x, kernel, normalization="empty"), np.ones(2))
        np.testing.assert_allclose(squared_discrepancy(x, kernel, normalization="one_iid"), j / (h - j))
        constant = KernelCentered(d=3, scale=2.5, weights=0)
        for points in (x, np.zeros((2, 3))):
            self.assertEqual(squared_discrepancy(points, constant), 2.5 if not len(points) else 0)
            with self.assertRaisesRegex(ValueError, "denominator"):
                squared_discrepancy(points, constant, normalization="one_iid")
        with patch.object(kernel, "double_integral_01d", return_value=np.inf):
            with self.assertRaisesRegex(ValueError, "denominator"):
                squared_discrepancy(x, kernel, normalization="empty")

    def test_invalid_weights(self):
        for weights in ([-1, 0], [np.nan, 1], [np.inf, 1], [1j, 1]):
            with self.subTest(weights=weights), self.assertRaises((ValueError, AssertionError)):
                KernelCentered(d=2, weights=weights)
        with self.assertRaisesRegex(ValueError, "quadrature weights"):
            squared_discrepancy([[0], [1]], KernelCentered(d=1), weights=[0.4, 0.5])
        with self.assertRaisesRegex(AssertionError, "positive"):
            KernelGaussian(d=1, lengthscales=0, tfs_lengthscales=(np.abs, np.abs))

    def test_torch_kernel(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch is unavailable")
        x = torch.tensor([[0.0, 0.25], [1.0, 0.75]], dtype=torch.float64)
        gamma = torch.tensor([0.0, 1e-18], dtype=torch.float64)
        kernel = KernelCentered(d=2, weights=gamma, torchify=True)
        remainder = kernel.kernel_minus_constant(x, x)
        torch.testing.assert_close(remainder, torch.full_like(remainder, 2.5e-19), rtol=1e-13, atol=0)
        torch.testing.assert_close(kernel.single_integral_minus_constant_01d(x),
                                   torch.full_like(remainder, 9.375e-20), rtol=1e-13, atol=0)
        with self.assertRaisesRegex(TypeError, "NumPy"):
            squared_discrepancy(x.numpy(), kernel)
