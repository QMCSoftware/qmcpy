from decimal import Decimal, localcontext
from functools import lru_cache
from math import prod
import unittest

import numpy as np

from qmcpy import KernelGaussian, KernelSquaredExponential, squared_discrepancy
from qmcpy.util.transforms import tf_exp, tf_exp_inv


KERNELS = (KernelGaussian, KernelSquaredExponential)


@lru_cache(maxsize=1)
def quadrature_rule():
    """Refine a 64-point Gauss-Legendre rule to 80-digit Decimal precision."""
    seeds, _ = np.polynomial.legendre.leggauss(64)
    with localcontext() as context:
        context.prec = 80
        rule = []
        # The roots and weights are symmetric about zero.
        for seed in seeds[32:]:
            root = Decimal.from_float(float(seed))
            for _ in range(4):
                previous, polynomial = Decimal(1), root
                for j in range(2, 65):
                    previous, polynomial = polynomial, (
                        (2*j - 1) * root * polynomial - (j - 1) * previous
                    ) / j
                derivative = 64 * (previous - root * polynomial) / (1 - root**2)
                root -= polynomial / derivative
            weight = 1 / ((1 - root**2) * derivative**2)
            rule.extend((((1 - root) / 2, weight), ((1 + root) / 2, weight)))
        return tuple(rule)


def integral_reference(x, lengthscales, scale):
    """Return both remainders and the full single integral by Decimal quadrature."""
    with localcontext() as context:
        context.prec = 80
        scale = Decimal.from_float(float(scale))
        single_factors, double_factors = [], []
        for position, lengthscale in zip(x, lengthscales):
            position = Decimal.from_float(float(position))
            lengthscale = Decimal.from_float(float(lengthscale))
            a = 1 / (2 * lengthscale**2)
            single_factors.append(sum(
                weight * (-a * (position - t)**2).exp() for t, weight in quadrature_rule()
            ))
            double_factors.append(sum(
                weight * 2 * (1 - t) * (-a * t**2).exp() for t, weight in quadrature_rule()
            ))
        single = prod(single_factors)
        return float(scale * (single - 1)), float(scale * (prod(double_factors) - 1)), float(scale * single)


class GaussianIntegralRemaindersTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cutoff = np.sqrt(2)
        cls.x = np.array([[0, 0.5, 1], [0.5, 1, 0], [1, 0, 0.5]])
        cls.scales = np.array([[[0.75]], [[2.5]]])
        cls.lengthscales = np.array([
            [0.125, 0.375, 0.75],
            [cutoff * (1 - 1e-8), cutoff, cutoff * (1 + 1e-8)],
            [1e5, 1e12, 2e12],
        ])
        cls.single_reference = np.empty((2, 3, 3))
        cls.full_single_reference = np.empty_like(cls.single_reference)
        cls.double_reference = np.empty((2, 3))
        for i, j, sample in np.ndindex(cls.single_reference.shape):
            single, double, full = integral_reference(
                cls.x[sample], cls.lengthscales[j], cls.scales[i, 0, 0]
            )
            cls.full_single_reference[i, j, sample] = full
            cls.single_reference[i, j, sample] = single
            cls.double_reference[i, j] = double

    def test_batched_integral_remainders_match_high_precision(self):
        for kernel_class in KERNELS:
            with self.subTest(kernel=kernel_class.__name__):
                kernel = kernel_class(d=3, scale=self.scales, lengthscales=self.lengthscales)
                single = kernel.single_integral_minus_constant_01d(self.x)
                double = kernel.double_integral_minus_constant_01d()
                self.assertEqual(single.shape, (2, 3, 3))
                self.assertEqual(double.shape, (2, 3))
                np.testing.assert_allclose(single, self.single_reference, rtol=1e-13, atol=0)
                np.testing.assert_allclose(double, self.double_reference, rtol=1e-13, atol=0)

    def test_public_single_integral_matches_quadrature(self):
        points = np.array([[0.25, 0.5, 0.75], [0.0, 1.0, 0.5], [1.0, 0.5, 0.0]])
        cases = (
            ([1e12, 2e12, 5e11], points),
            # At x=5 the unit-interval series would be inaccurate even with lambda >= sqrt(2).
            ([1.5, 0.75, 1e18], np.array([[5.0, 0.5, 0.25]])),
            ([0.375, 0.75, 1e18], np.array([[-0.25, 1.125, 0.25], [0.5, 0.0, 1.0]])),
        )
        for lengths, x in cases:
            expected = [integral_reference(row, lengths, 2.5)[2] for row in x]
            for kernel_class in KERNELS:
                with self.subTest(kernel=kernel_class.__name__, lengths=lengths):
                    kernel = kernel_class(d=3, scale=2.5, lengthscales=lengths)
                    np.testing.assert_allclose(kernel.single_integral_01d(x), expected, rtol=1e-13, atol=0)

    def test_public_single_integral_preserves_tiny_products(self):
        # At these widths the omitted Gaussian tails are negligible. An endpoint
        # gives half the Gaussian mass and the midpoint gives the full mass.
        for kernel_class in KERNELS:
            kernel = kernel_class(d=2, scale=2.5, lengthscales=1e-12)
            full = kernel.single_integral_01d(np.array([0.0, 0.5]))
            np.testing.assert_allclose(full, 2.5 * np.pi * 1e-24, rtol=1e-13, atol=0)

    def test_public_double_integral_matches_quadrature(self):
        for d, lengths in ((3, [1e12, 2e12, 5e11]), (2, [1e-12, 3e-14]), (12, 0.5)):
            expected = discrepancy_reference([], np.broadcast_to(lengths, (d,)), 2.5)[0]
            for kernel_class in KERNELS:
                with self.subTest(kernel=kernel_class.__name__, lengths=lengths):
                    kernel = kernel_class(d=d, scale=2.5, lengthscales=lengths)
                    full = kernel.double_integral_01d()
                    np.testing.assert_allclose(full, float(expected), rtol=1e-13, atol=0)
                    self.assertEqual(full, squared_discrepancy(np.empty((0, d)), kernel))

    def test_threshold_and_repeated_lengthscale(self):
        cutoff = np.sqrt(2)
        x = np.array([0.0, 0.5, 1.0])
        for lengthscale in (cutoff * (1 - 1e-8), cutoff, cutoff * (1 + 1e-8), 1e12):
            with self.subTest(lengthscale=lengthscale):
                kernel = KernelSquaredExponential(d=3, scale=2.5, lengthscales=[lengthscale])
                single, double, _ = integral_reference(x, [lengthscale] * 3, 2.5)
                np.testing.assert_allclose(
                    kernel.single_integral_minus_constant_01d(x), single, rtol=1e-13, atol=0
                )
                np.testing.assert_allclose(
                    kernel.double_integral_minus_constant_01d(), double, rtol=1e-13, atol=0
                )

    def test_extreme_widths_do_not_overflow_or_divide_by_zero(self):
        kernel = KernelGaussian(
            d=1, scale=2.5, lengthscales=[[1e-309], [1e150], [1e200], [1e308]],
            tfs_lengthscales=(tf_exp_inv, tf_exp),
        )
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            single = kernel.single_integral_minus_constant_01d(np.array([[0.0], [0.5], [1.0]]))
            double = kernel.double_integral_minus_constant_01d()
        constant = kernel.scale[0]
        np.testing.assert_array_equal(single[0], -constant)
        self.assertEqual(double[0], -constant)
        np.testing.assert_allclose(single[1], -constant * 0.5e-300 * np.array([1/3, 1/12, 1/3]),
                                   rtol=2e-13, atol=0)
        np.testing.assert_allclose(double[1], -constant * 0.5e-300 / 6, rtol=2e-13, atol=0)
        np.testing.assert_array_equal(single[2:], 0.0)
        np.testing.assert_array_equal(double[2:], 0.0)

    def test_torch_values_batches_and_gradients(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        for kernel_class in KERNELS:
            with self.subTest(kernel=kernel_class.__name__):
                x = torch.from_numpy(self.x).requires_grad_(True)
                kernel = kernel_class(
                    d=3,
                    scale=torch.from_numpy(self.scales),
                    lengthscales=torch.from_numpy(self.lengthscales),
                    torchify=True,
                )
                single = kernel.single_integral_minus_constant_01d(x)
                double = kernel.double_integral_minus_constant_01d()
                torch.testing.assert_close(single, torch.from_numpy(self.single_reference),
                                           rtol=1e-13, atol=0)
                torch.testing.assert_close(double, torch.from_numpy(self.double_reference),
                                           rtol=1e-13, atol=0)
                public = kernel.single_integral_01d(x)
                torch.testing.assert_close(
                    public, torch.from_numpy(self.full_single_reference), rtol=1e-13, atol=0
                )
                dx, ds, dl = torch.autograd.grad(
                    public.sum(), (x, kernel.raw_scale, kernel.raw_lengthscales)
                )
                for grad in (dx, ds, dl):
                    self.assertTrue(torch.isfinite(grad).all().item())
                self.assertTrue((dx[x == 0] > 0).all().item())
                self.assertTrue((dx[x == 1] < 0).all().item())
                self.assertTrue((ds > 0).all().item())
                self.assertTrue((dl > 0).all().item())

                full = kernel.double_integral_01d()
                torch.testing.assert_close(full, torch.from_numpy(self.scales[..., 0] + self.double_reference),
                                           rtol=1e-13, atol=0)
                gradients = torch.autograd.grad(full.sum(), (kernel.raw_scale, kernel.raw_lengthscales))
                for grad in gradients:
                    self.assertTrue(torch.isfinite(grad).all().item())
                    self.assertTrue((grad > 0).all().item())

                (single.sum() + double.sum()).backward()
                for parameter in (x, kernel.raw_scale, kernel.raw_lengthscales):
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all().item())


def discrepancy_reference(x, lengthscales, scale, weights=None):
    """Integrate full Gaussian factors before assembling the Decimal discrepancy."""
    with localcontext() as context:
        context.prec = 80
        scale = Decimal.from_float(float(scale))
        points = [[Decimal.from_float(float(s)) for s in row] for row in x]
        widths = [Decimal(2).sqrt() * Decimal.from_float(float(l)) for l in lengthscales]
        if weights is None:
            weights = [Decimal(1) / len(points)] * len(points) if points else []
        else:
            weights = [Decimal.from_float(float(w)) for w in weights]

        def integrate_distance(distance, width, double=False):
            # Split at the Gaussian peak and truncate at 14 widths. The omitted
            # Gaussian tail is below 1e-85 in scaled distance.
            bound = min(distance, 14 * width)
            return bound * sum(
                weight * (-(bound * t / width)**2).exp()
                * (2 * (1 - bound * t) if double else 1)
                for t, weight in quadrature_rule()
            )

        empty = scale * prod(integrate_distance(Decimal(1), width, double=True)
                             for width in widths)
        if not points:
            return empty, empty, scale - empty, ()
        sample = scale * sum(
            wi * wj * (-sum(((s - t) / width)**2
                            for s, t, width in zip(left, right, widths))).exp()
            for wi, left in zip(weights, points) for wj, right in zip(weights, points)
        )
        cross = scale * sum(
            weight * prod(integrate_distance(s, width) + integrate_distance(1 - s, width)
                          for s, width in zip(point, widths))
            for weight, point in zip(weights, points)
        )
        return sample - 2 * cross + empty, empty, scale - empty, (
            sample - scale, -2 * (cross - scale), empty - scale
        )


class GaussianSquaredDiscrepancyTest(unittest.TestCase):

    def test_batched_discrepancy_weights_and_normalizations(self):
        points = np.array([[0.0, 0.25], [0.5, 1.0]])
        scales = np.array([0.75, 2.5])[:, None, None]
        lengths = np.array([[0.375, 0.75], [1e-12, 3e-14], [1e8, 3e9]])
        modes = ("none", "empty", "one_iid")
        for weights in (None, [0.25, 0.75]):
            expected = np.empty((3, 2, 3))
            for i, j in np.ndindex(2, 3):
                raw, empty, iid, _ = discrepancy_reference(points, lengths[j], scales[i, 0, 0], weights)
                expected[:, i, j] = [raw, raw / empty, raw / iid]

            for kernel_class in KERNELS:
                kernel = kernel_class(d=2, scale=scales, lengthscales=lengths)
                for k, mode in enumerate(modes):
                    with self.subTest(kernel=kernel_class.__name__, weights=weights, mode=mode):
                        result = squared_discrepancy(points, kernel, weights, normalization=mode)
                        self.assertEqual(result.shape, (2, 3))
                        np.testing.assert_allclose(result, expected[k], rtol=1e-12, atol=0)
                        if mode != "none":
                            np.testing.assert_allclose(result[0], result[1], rtol=1e-12, atol=0)

    def test_one_point_matches_constant_diagonal_formula(self):
        point = np.array([[0.25]])
        scale, length = 2.5, 0.375
        # K(x,x) = C, so one point has discrepancy C - 2*m_K(x) + I_K.
        with localcontext() as context:
            context.prec = 80
            cross_term, double_remainder = discrepancy_reference(
                point, [length], scale
            )[-1][1:]
            expected = float(cross_term + double_remainder)
        for kernel_class in KERNELS:
            with self.subTest(kernel=kernel_class.__name__):
                kernel = kernel_class(d=1, scale=scale, lengthscales=length)
                np.testing.assert_allclose(squared_discrepancy(point, kernel), expected,
                                           rtol=1e-13, atol=0)

    def test_unsigned_endpoints_match_the_reference(self):
        points = np.array([[0], [1]], dtype=np.uint64)
        expected, _, _, _ = discrepancy_reference(points, [1.0], 1.0)
        for kernel_class in KERNELS:
            with self.subTest(kernel=kernel_class.__name__):
                kernel = kernel_class(d=1)
                np.testing.assert_allclose(squared_discrepancy(points, kernel),
                                           float(expected), rtol=1e-13, atol=0)

    def test_empty_point_set_uses_accurate_full_integral(self):
        points = np.empty((0, 2))
        scale = 2.5
        for width in (0.375, 1e-12, 1e12):
            empty, _, iid, _ = discrepancy_reference(points, [width] * 2, scale)
            for kernel_class in KERNELS:
                with self.subTest(kernel=kernel_class.__name__, width=width):
                    kernel = kernel_class(d=2, scale=scale, lengthscales=[width])
                    if width == 1e-12:
                        self.assertEqual(kernel.scale[0] + kernel.double_integral_minus_constant_01d(), 0)
                    np.testing.assert_allclose(squared_discrepancy(points, kernel, []), float(empty),
                                               rtol=1e-13, atol=0)
                    self.assertEqual(squared_discrepancy(points, kernel, normalization="empty"), 1.0)
                    np.testing.assert_allclose(
                        squared_discrepancy(points, kernel, normalization="one_iid"),
                        float(empty / iid), rtol=1e-13, atol=0,
                    )

    def test_gaussian_zero_denominators_are_rejected(self):
        for mode, lengthscale in (("empty", 1e-200), ("one_iid", 1e200)):
            with self.subTest(mode=mode):
                kernel = KernelGaussian(d=2, lengthscales=lengthscale,
                                        tfs_lengthscales=(tf_exp_inv, tf_exp))
                with self.assertRaisesRegex(ValueError, "denominator must be finite and positive"):
                    squared_discrepancy(np.empty((0, 2)), kernel, normalization=mode)


if __name__ == "__main__":
    unittest.main()
