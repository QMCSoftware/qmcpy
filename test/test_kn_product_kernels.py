from decimal import Decimal, localcontext
from inspect import signature
from math import prod
import unittest
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad
from scipy.stats import qmc

from qmcpy import (
    KernelCentered, KernelMixture, KernelShiftInvar, KernelSymmetric, KernelUnanchored,
    KernelWeightedL2Star, KernelWrapAround, gram_matrix, squared_discrepancy,
)
from qmcpy.util.transforms import tf_exp, tf_exp_inv, tf_identity, tf_square, tf_square_inv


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


class ProductComponentTest(unittest.TestCase):

    kernels = (KernelCentered, KernelSymmetric, KernelWrapAround, KernelMixture,
               KernelWeightedL2Star, KernelUnanchored)

    def test_scalar_and_vector_components(self):
        x = np.array([[0.125, 0.5], [0.75, 0.625]])
        for cls in self.kernels:
            kernel = cls(2, scale=2.5, weights=[0.125, 0.5])
            for a, b in ((x[0], x[1]), (x, x[0]), (x[0], x)):
                with self.subTest(kernel=cls, shapes=(a.shape, b.shape)):
                    full = kernel(a, b)
                    np.testing.assert_array_equal(kernel(a, b, stable=True), full)
                    constant, direct = kernel(a, b, stable=np.bool_(True), return_components=True)
                    self.assertEqual(constant.shape, (1,) * full.ndim)
                    self.assertEqual(constant.item(), kernel.scale.item())
                    np.testing.assert_array_equal(direct, kernel.kernel_minus_constant(a, b))
                    np.testing.assert_allclose(constant + direct, full, rtol=1e-14, atol=0)

    def test_component_validation(self):
        x, y = np.array([0.125]), np.array([0.25])
        for cls in self.kernels:
            kernel = cls(1)
            with self.subTest(kernel=cls):
                with self.assertRaisesRegex(ValueError, "stable=True"):
                    kernel(x, y, return_components=True)
                with self.assertRaisesRegex(TypeError, "stable"):
                    kernel(x, y, stable=1, return_components=True)
                with self.assertRaisesRegex(TypeError, "return_components"):
                    kernel(x, y, stable=True, return_components="yes")
                with self.assertRaisesRegex(ValueError, "_return_remainder"):
                    kernel(x, y, stable=True, return_components=True, _return_remainder=True)
                with self.assertRaises(TypeError):
                    kernel(x, y, stable=True, return_components=True, typo=True)
                with self.assertRaisesRegex(ValueError, "unit cube"):
                    kernel(x, np.array([np.nan]), stable=True, return_components=True)
                for options in (dict(beta0=[1]), dict(beta1=[1]), dict(c=[2.]),
                                dict(beta0=[[0], [0]], beta1=[[0], [0]], c=[0.5, 0.5])):
                    with self.assertRaisesRegex(ValueError, "ordinary"):
                        kernel(x, y, stable=True, return_components=True, **options)
                self.assertEqual(kernel(x, y, c=[2.], stable=True), 2 * kernel(x, y))

    def test_symmetric_full_value_near_opposite_endpoints(self):
        kernel = KernelSymmetric(1)
        x, y = np.array([1e-18]), np.array([1.])
        constant, remainder = kernel(x, y, stable=True, return_components=True)
        self.assertEqual(constant + remainder, 0.)
        self.assertEqual(kernel(x, y, stable=True), 2e-18)
        self.assertEqual(kernel(x, y), 2e-18)

    def test_torch_full_derivatives_and_unit_coefficient(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch is unavailable")
        x, t = torch.tensor([[0.25], [0.125]], dtype=torch.float64)
        # At x > t below the midpoint the six factors have these x derivatives.
        for cls, slope in ((KernelCentered, -1.), (KernelSymmetric, -2.),
                           (KernelWrapAround, -0.75), (KernelMixture, -0.375),
                           (KernelWeightedL2Star, -1.), (KernelUnanchored, -0.125)):
            with self.subTest(kernel=cls):
                kernel = cls(1, torchify=True)
                full = kernel(x, t)
                combined = kernel(x, t, beta0=[[0], [1]], beta1=[[0], [0]], c=[2., 3.], stable=True)
                torch.testing.assert_close(combined, 2 * full + 3 * slope, rtol=0, atol=0)
                c = torch.ones(1, dtype=x.dtype, requires_grad=True)
                constant, direct = kernel(x, t, c=c, stable=True, return_components=True)
                dc = torch.autograd.grad(constant + direct, c)[0]
                torch.testing.assert_close(dc[0], full, rtol=0, atol=0)

    def test_torch_components_and_gradients(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch is unavailable")
        x = torch.tensor([[0.125], [0.25], [0.25]], dtype=torch.float64, requires_grad=True)
        scales = torch.tensor([2.5, 1e-18], dtype=x.dtype)[:, None, None]
        weights = torch.tensor([[0.], [0.125], [1e-18]], dtype=x.dtype)
        for cls in self.kernels:
            with self.subTest(kernel=cls):
                kernel = cls(1, scale=scales, weights=weights, torchify=True)
                a, b = x[:, None], x[None]
                constant, direct = kernel(a, b, stable=True, return_components=True)
                self.assertEqual(constant.shape, (2, 1, 1, 1))
                self.assertEqual(direct.shape, (2, 3, 3, 3))
                torch.testing.assert_close(constant, kernel.scale[..., None], rtol=0, atol=0)
                torch.testing.assert_close(direct, gram_matrix(x, kernel, component="remainder"), rtol=0, atol=0)
                torch.testing.assert_close(direct[:, 0], torch.zeros_like(direct[:, 0]), rtol=0, atol=0)
                self.assertTrue((direct[:, 2, 0, 1] > 0).all().item())
                full = kernel(a, b)
                torch.testing.assert_close(kernel(a, b, stable=True), full, rtol=0, atol=0)
                torch.testing.assert_close(constant + direct, full, rtol=1e-14, atol=0)
                # Use a pair away from the kinks of the coordinate factors.
                inputs = (x, kernel.raw_scale, kernel.raw_lengthscales)
                for value, reference in ((constant + direct, full), (direct, kernel.kernel_minus_constant(a, b))):
                    actual = torch.autograd.grad(value[..., 0, 1].sum(), inputs, retain_graph=True)
                    expected = torch.autograd.grad(reference[..., 0, 1].sum(), inputs)
                    for grad, ref in zip(actual, expected):
                        torch.testing.assert_close(grad, ref, rtol=1e-13, atol=0)
                with self.assertRaisesRegex(ValueError, "ordinary"):
                    kernel(a, b, beta0=[1], stable=True, return_components=True)


class IntegralComponentsTest(unittest.TestCase):

    @staticmethod
    def _moments():
        """Coordinate averages of q(X,T) and q(X,X), with alpha=1 for the periodic case."""
        one = Decimal(1)
        pi = Decimal("3.141592653589793238462643383279502884197169399375105820974944592307816406286209")
        return {
            KernelCentered: (one / 12, one / 4),
            KernelSymmetric: (one / 3, one),
            KernelWrapAround: (one / 3, one / 2),
            KernelMixture: (7 * one / 12, 3 * one / 4),
            KernelWeightedL2Star: (one / 3, one / 2),
            KernelUnanchored: (one / 12, one / 6),
            KernelShiftInvar: (0, pi**2 / 3),
        }

    def test_centered_iid_mean(self):
        for d, double, diagonal, mean in ((1, 1 / 12, 1 / 4, 1 / 6000), (2, 25 / 144, 9 / 16, 7 / 18000)):
            kernel = KernelCentered(d)
            c, i, h = kernel.integral_components_01d()
            np.testing.assert_allclose([c, i, h, (h - i) / 1000], [1, double, diagonal, mean],
                                       rtol=1e-15, atol=0)
            self.assertAlmostEqual(kernel.double_integral_01d(), (13 / 12)**d)
            self.assertAlmostEqual(kernel.diagonal_integral_01d(), (5 / 4)**d)

        kernel = KernelCentered(1, scale=2.5, weights=1e-18)
        c, i, h = kernel.integral_components_01d()
        self.assertEqual(kernel.double_integral_01d(), c)
        self.assertEqual(kernel.diagonal_integral_01d(), c)
        np.testing.assert_allclose([i, h], [2.5e-18 / 12, 2.5e-18 / 4], rtol=1e-15, atol=0)

    def test_batched_integrals_against_decimal(self):
        scales = np.array([2.5, 1e-18])
        powers = np.arange(2, 5)[:, None]
        decay = np.arange(1., 6)**(-powers)
        weights = np.vstack([np.zeros(5), [0., 0.5, 0., 0.125, 0.], 0.125 * decay, 1e-18 * decay])
        with localcontext() as ctx:
            ctx.prec = 80
            for cls, factors in self._moments().items():
                options = {}
                if cls is KernelShiftInvar:
                    options = dict(alpha=1, tfs_scale=(tf_exp_inv, tf_exp), tfs_weights=(tf_identity, tf_identity))
                kernel = cls(5, scale=scales[:, None, None], weights=weights, **options)
                with self.subTest(kernel=cls):
                    c, i, h = kernel.integral_components_01d()
                    self.assertEqual(c.shape, (2, 1))
                    np.testing.assert_allclose(c, scales[:, None], rtol=1e-14, atol=0)
                    for value, factor in zip((i, h), factors):
                        self.assertEqual(value.shape, (2, len(weights)))
                        expected = [prod(1 + Decimal.from_float(g) * factor for g in row) - 1
                                    for row in weights]
                        reference = [[float(Decimal.from_float(s) * v) for v in expected] for s in scales]
                        np.testing.assert_allclose(value, reference, rtol=2e-14, atol=0)
                    np.testing.assert_array_equal(kernel.diagonal_integral_minus_constant_01d(), h)
                    np.testing.assert_allclose(kernel.diagonal_integral_01d(), c + h, rtol=1e-14, atol=0)
                    if cls is KernelShiftInvar:
                        # The existing periodic double integral has only the scale axes.
                        np.testing.assert_array_equal(kernel.double_integral_01d(), c)
                    else:
                        np.testing.assert_array_equal(kernel.double_integral_minus_constant_01d(), i)
                        np.testing.assert_array_equal(kernel.double_integral_01d(), c + i)

    def test_periodic_mixed_smoothness_and_shared_weight(self):
        # At zero, the first two periodic terms are 2*zeta(2) and 2*zeta(4).
        kernel = KernelShiftInvar(2, alpha=[1, 2], weights=[0.125])
        a, b = np.pi**2 / 24, np.pi**4 / 360
        np.testing.assert_allclose(kernel.integral_components_01d(), [1, 0, a + b + a * b],
                                   rtol=1e-14, atol=0)

    def test_torch_integrals_and_gradients(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch is unavailable")
        scales = np.array([2.5, 1e-18])[:, None, None]
        weights = np.array([[0., 0.], [0., 1e-18], [0.125, 0.5]])
        for cls, factors in self._moments().items():
            options = {}
            if cls is KernelShiftInvar:
                options = dict(alpha=np.ones(2), tfs_scale=(tf_exp_inv, tf_exp), tfs_weights=(tf_square_inv, tf_square))
            with self.subTest(kernel=cls):
                ref = cls(2, scale=scales, weights=weights, **options)
                kernel = cls(2, scale=scales, weights=weights, torchify=True, **options)
                c, i, h = kernel.integral_components_01d()
                for actual, expected in zip((c, i, h), ref.integral_components_01d()):
                    torch.testing.assert_close(actual, torch.from_numpy(expected), rtol=2e-14, atol=0)
                torch.testing.assert_close(kernel.diagonal_integral_01d(), c + h, rtol=1e-14, atol=0)
                torch.testing.assert_close(kernel.diagonal_integral_minus_constant_01d(), h, rtol=0, atol=0)
                # For g_j = theta_j**2, differentiate the two-factor product explicitly.
                for value, factor in zip((i, h), factors):
                    ds, dw = torch.autograd.grad(value.sum(), (kernel.raw_scale, kernel.raw_lengthscales),
                                                 retain_graph=True)
                    np.testing.assert_allclose(ds.numpy()[..., 0], value.detach().numpy().sum(-1, keepdims=True),
                                               rtol=2e-14, atol=0)
                    q = float(factor)
                    expected = scales.sum() * 2 * np.sqrt(weights) * q * (1 + q * weights[:, ::-1])
                    np.testing.assert_allclose(dw.numpy(), expected, rtol=2e-14, atol=0)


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
