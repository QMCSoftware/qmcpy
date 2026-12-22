from decimal import Decimal, localcontext
from inspect import signature
import unittest

import numpy as np

from qmcpy import KernelGaussian, KernelSquaredExponential


class GaussianRemainderTest(unittest.TestCase):

    def setUp(self):
        self.x0 = np.array([[0.0, 0.125, 0.75], [0.5, 0.125, 0.25]])[:, None, :]
        self.x1 = np.array([[0.25, 0.375, 0.5], [0.75, 0.625, 0.375],
                            [0.375, 0.25, 0.125]])[None, :, :]
        self.scales = np.array([0.75, 2.5])[:, None, None]
        self.lengthscales = np.array([[0.375, 0.625, 1.5], [1e9, 2e9, 3e9]])

        self.reference = np.empty((2, 2, 2, 3))
        with localcontext() as context:
            context.prec = 80
            for i, j, left, right in np.ndindex(self.reference.shape):
                z = -sum(
                    (Decimal.from_float(float(s)) - Decimal.from_float(float(t)))**2
                    / (2 * Decimal.from_float(float(lengthscale))**2)
                    for s, t, lengthscale in zip(
                        self.x0[left, 0], self.x1[0, right], self.lengthscales[j]
                    )
                )
                scale = Decimal.from_float(float(self.scales[i, 0, 0]))
                self.reference[i, j, left, right] = float(scale * (z.exp() - 1))

    def test_parsed_call_arguments(self):
        for kernel_class in (KernelGaussian, KernelSquaredExponential):
            kernel = kernel_class(d=3)
            # The override accepts both argument forms used by the base method.
            # The numerical helpers still enforce the Gaussian input requirements.
            sig = signature(kernel.parsed___call__)
            sig.bind()
            sig.bind(self.x0, self.x1, {}, None, extra=True)
            params = kernel.get_batch_params(2)
            for remainder in (False, True):
                with self.subTest(kernel=kernel_class.__name__, remainder=remainder):
                    call = kernel.parsed___call__
                    expected = call(self.x0, self.x1, params, _return_remainder=remainder)
                    actual = call(x0=self.x0, x1=self.x1, batch_params=params,
                                  _return_remainder=remainder)
                    np.testing.assert_array_equal(actual, expected)
                    with self.assertRaises(TypeError):
                        call(self.x0, self.x1, params, _return_remainder=remainder, typo=True)
                    with self.assertRaises(TypeError):
                        call(self.x0, self.x1, params, remainder)
                    with self.assertRaises(TypeError):
                        call(self.x0, self.x1, _return_remainder=remainder)

    def test_remainder_against_decimal_reference_with_batches(self):
        remainders = []
        for kernel_class in (KernelGaussian, KernelSquaredExponential):
            with self.subTest(kernel=kernel_class.__name__):
                kernel = kernel_class(d=3, scale=self.scales, lengthscales=self.lengthscales)
                remainder = kernel.kernel_minus_constant(self.x0, self.x1)
                self.assertEqual(remainder.shape, self.reference.shape)
                np.testing.assert_allclose(remainder, self.reference, rtol=1e-13, atol=0)

                constant = kernel.scale[..., 0, None, None]
                full_difference = kernel(self.x0, self.x1) - constant
                np.testing.assert_allclose(full_difference[:, 0], remainder[:, 0],
                                           rtol=1e-13, atol=1e-15)
                np.testing.assert_array_equal(full_difference[:, 1], 0.0)
                remainders.append(remainder)
        np.testing.assert_array_equal(*remainders)

    def test_univariate_remainder_and_zero_diagonal(self):
        points = np.array([[0.0], [1.0]])
        lengthscale, scale = 2e12, 2.5
        with localcontext() as context:
            context.prec = 80
            z = -1 / (2 * Decimal.from_float(lengthscale)**2)
            expected = float(Decimal.from_float(scale) * (z.exp() - 1))
        for kernel_class in (KernelGaussian, KernelSquaredExponential):
            with self.subTest(kernel=kernel_class.__name__):
                kernel = kernel_class(d=1, scale=scale, lengthscales=lengthscale)
                np.testing.assert_array_equal(kernel.kernel_minus_constant(points, points), [0, 0])
                np.testing.assert_allclose(
                    kernel.kernel_minus_constant(points[0], points[1]),
                    expected, rtol=1e-13, atol=0,
                )

    def test_torch_broadcasting_zero_diagonal_and_parameter_gradients(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        x0, x1 = map(torch.from_numpy, (self.x0, self.x1))
        for kernel_class in (KernelGaussian, KernelSquaredExponential):
            with self.subTest(kernel=kernel_class.__name__):
                kernel = kernel_class(
                    d=3,
                    scale=torch.from_numpy(self.scales),
                    lengthscales=torch.from_numpy(self.lengthscales),
                    torchify=True,
                )
                remainder = kernel.kernel_minus_constant(x0, x1)
                torch.testing.assert_close(remainder, torch.from_numpy(self.reference),
                                           rtol=1e-13, atol=0)
                points = x0[:, 0]
                diagonal = kernel.kernel_minus_constant(points, points)
                torch.testing.assert_close(diagonal, torch.zeros_like(diagonal), rtol=0, atol=0)
                remainder.sum().backward()
                for parameter in (kernel.raw_scale, kernel.raw_lengthscales):
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all().item())


if __name__ == "__main__":
    unittest.main()
