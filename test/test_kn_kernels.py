from decimal import Decimal, localcontext
from math import prod

from qmcpy import (
    KernelDigShiftInvar,
    KernelDigShiftInvarAdaptiveAlpha,
    KernelDigShiftInvarCombined,
    KernelGaussian,
    KernelShiftInvar,
    KernelShiftInvarCombined,
)
from qmcpy.kernel.si_dsi_kernels import AbstractSIDSIKernel
from qmcpy.util import MethodImplementationError
from qmcpy.util.transforms import tf_exp, tf_exp_eps, tf_exp_eps_inv, tf_exp_inv
import numpy as np
import unittest


class KernelsTest(unittest.TestCase):

    def test_get_per_dim_components_raises_on_abstract_base(self):
        kernel = KernelShiftInvar(d=2)
        with self.assertRaises(MethodImplementationError):
            AbstractSIDSIKernel.get_per_dim_components(kernel, None, None, None, None)

    def test_si_dsi_kernel_weights_alias_lengthscales(self):
        for KernelClass in [
            KernelShiftInvar,
            KernelShiftInvarCombined,
            KernelDigShiftInvar,
            KernelDigShiftInvarAdaptiveAlpha,
            KernelDigShiftInvarCombined,
            ]:
            d = 3
            kernel = KernelClass(
                d = d,
                weights = [1/j**2 for j in range(1,d+1)])
            with self.assertRaises(ValueError) as ae:
                kernel = KernelClass(
                d = d,
                lengthscales = [1/j**2 for j in range(1,d+1)],
                weights = [1/j**2 for j in range(1,d+1)],)
            kernel = KernelClass(
                d = d,
                shape_weights = [1,])
            with self.assertRaises(ValueError) as ae:
                kernel = KernelClass(
                    d = d,
                    shape_weights = [1,],
                    shape_lengthscales = [1,])
            kernel = KernelClass(
                d = d,
                tfs_weights = (tf_exp_eps_inv, tf_exp_eps),
            )
            with self.assertRaises(ValueError) as ae:
                kernel = KernelClass(
                d = d,
                tfs_weights = (tf_exp_eps_inv, tf_exp_eps),
                tfs_lengthscales = (tf_exp_eps_inv, tf_exp_eps),
                )
            kernel = KernelClass(
                d = d,
                requires_grad_weights = True,
                )
            with self.assertRaises(ValueError) as ae:
                kernel = KernelClass(
                    d = d,
                    requires_grad_weights = True,
                    requires_grad_lengthscales = True,
                )

    def test_si_remainder_matches_full_kernel_with_batches(self):
        x0 = np.array([[0.0, 0.0], [0.25, 0.75]])[:, None, :]
        x1 = np.array([[0.25, 0.25], [0.75, 0.5], [0.0, 0.0]])[None, :, :]
        kernel = KernelShiftInvar(
            d=2, alpha=1, scale=[[2.5], [0.75]], weights=[[0.125, 0.25], [0.25, 0.125]],
        )
        constant = kernel.scale[..., 0, None, None]
        full = kernel(x0, x1)
        remainder = kernel.kernel_minus_constant(x0, x1)
        self.assertEqual(remainder.shape, (2, 2, 3))
        np.testing.assert_allclose(remainder, full - constant, rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(kernel(x0, x1, stable=True), full, rtol=1e-13, atol=1e-15)

    def test_si_components_with_broadcast_parameter_batches(self):
        x0 = np.array([[0.0, 0.25], [0.5, 0.75]])[:, None, :]
        x1 = np.array([[0.25, 0.0], [0.75, 0.25], [0.0, 0.5]])[None, :, :]
        scales = np.array([2.5, 0.75])[:, None, None]
        gamma = np.array([[0.125, 0.25], [0.25, 0.125], [0.5, 0.25]])
        kernel = KernelShiftInvar(d=2, alpha=1, scale=scales, weights=gamma)
        constant, remainder = kernel(x0, x1, stable=True, return_components=True)

        # Expand the two factors independently using the order-two Bernoulli polynomial.
        u = (x0 - x1) % 1
        terms = 2 * np.pi**2 * gamma[:, None, None, :] * (u**2 - u + 1 / 6)
        a, b = terms[..., 0], terms[..., 1]
        expected = scales[..., None] * (a + b + a * b)
        self.assertEqual(constant.shape, (2, 1, 1, 1))
        self.assertEqual(remainder.shape, (2, 3, 2, 3))
        np.testing.assert_allclose(constant, scales[..., None], rtol=1e-14, atol=0)
        np.testing.assert_allclose(remainder, expected, rtol=1e-13, atol=1e-15)
        np.testing.assert_array_equal(remainder, kernel.kernel_minus_constant(x0, x1))
        np.testing.assert_array_equal(constant + remainder, kernel(x0, x1, stable=True))
        np.testing.assert_allclose(kernel(x0, x1), constant + expected, rtol=1e-13, atol=1e-15)

    def test_si_components_require_stable_ordinary_values(self):
        kernel = KernelShiftInvar(d=1, alpha=2)
        x, y = np.array([0.25]), np.array([0.0])
        with self.assertRaisesRegex(ValueError, "stable=True"):
            kernel(x, y, return_components=True)
        with self.assertRaisesRegex(TypeError, "return_components"):
            kernel(x, y, stable=True, return_components="yes")
        with self.assertRaisesRegex(TypeError, "stable"):
            kernel(x, y, stable="yes", return_components=True)
        for kwargs in (dict(beta0=[1]), dict(beta1=[1]), dict(c=[2.0]),
                       dict(beta0=[[0], [0]], beta1=[[0], [0]], c=[0.5, 0.5])):
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, "ordinary"):
                    kernel(x, y, stable=True, return_components=True, **kwargs)
        with self.assertRaisesRegex(ValueError, "_return_remainder"):
            kernel(x, y, stable=True, return_components=True, _return_remainder=True)
        np.testing.assert_allclose(
            kernel(x, y, beta0=[1], stable=True), kernel(x, y, beta0=[1]), rtol=1e-13, atol=0
        )
        with self.assertRaises(TypeError):
            KernelShiftInvarCombined(d=1)(x, y, stable=True, return_components=True)

    def test_si_remainder_preserves_tiny_weights(self):
        weight, scale = 1e-18, 2.5
        x0 = np.array([[0.0], [0.5]])
        x1 = np.zeros(1)
        kernel = KernelShiftInvar(
            d=1, alpha=1, scale=scale, weights=weight, tfs_weights=(tf_exp_inv, tf_exp),
        )

        # The alpha=1 component is 2*pi**2 * B2(u), with B2(0)=1/6 and B2(1/2)=-1/12.
        expected = scale * weight * np.pi**2 * np.array([1 / 3, -1 / 6])
        constant, remainder = kernel(x0, x1, stable=True, return_components=True)
        np.testing.assert_array_equal(kernel(x0, x1, stable=True) - kernel.scale[0], [0, 0])
        np.testing.assert_allclose(constant, scale, rtol=1e-14, atol=0)
        np.testing.assert_allclose(remainder, expected, rtol=1e-13, atol=0)
        np.testing.assert_array_equal(constant + remainder, kernel(x0, x1, stable=True))
        np.testing.assert_allclose(
            kernel.kernel_minus_constant(x0, x1), expected, rtol=1e-13, atol=0
        )

    def test_si_remainder_with_decaying_weights(self):
        x = np.tile([0.0, 0.25, 0.5, 0.75], 4)
        origin = np.zeros_like(x)
        coordinates = np.arange(1, x.size + 1, dtype=float)
        with localcontext() as context:
            context.prec = 80
            pi = Decimal(
                "3.141592653589793238462643383279502884197169399375105820974944592307816406286209"
            )
            deltas = [Decimal.from_float(float(value)) for value in x]
            terms = [2 * pi**2 * (u**2 - u + Decimal(1) / 6) for u in deltas]
            for first_weight in ("0.125", "1e-18"):
                for power in (2, 3, 4):
                    with self.subTest(first_weight=first_weight, power=power):
                        kernel = KernelShiftInvar(
                            d=x.size,
                            alpha=1,
                            scale=2.5,
                            weights=float(first_weight) / coordinates**power,
                            tfs_weights=(tf_exp_inv, tf_exp) if first_weight == "1e-18" else None,
                        )
                        # Form the product independently at high precision before subtracting 1.
                        product = prod(
                            1 + Decimal(first_weight) * term / j**power
                            for j, term in enumerate(terms, start=1)
                        )
                        expected = float(Decimal("2.5") * (product - 1))
                        np.testing.assert_allclose(
                            kernel.kernel_minus_constant(x, origin), expected, rtol=1e-13, atol=0
                        )

    def test_si_remainder_torch_batches_and_parameter_gradients(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        scale = torch.tensor([[2.5], [0.75]], dtype=torch.float64)
        weights = torch.tensor([[1e-18], [2e-18]], dtype=torch.float64)
        x0 = torch.tensor([0.0, 0.5], dtype=torch.float64).reshape(2, 1, 1)
        x1 = torch.tensor([0.0, 0.25, 0.75], dtype=torch.float64).reshape(1, 3, 1)
        kernel = KernelShiftInvar(
            d=1,
            alpha=torch.ones(1, dtype=torch.float64),
            scale=scale,
            weights=weights,
            tfs_weights=(tf_exp_inv, tf_exp),
            torchify=True,
        )

        delta = ((x0 - x1) % 1)[..., 0]
        expected = (2 * np.pi**2) * (scale * weights)[..., None] * (delta**2 - delta + 1 / 6)
        remainder = kernel.kernel_minus_constant(x0, x1)
        self.assertEqual(remainder.shape, (2, 2, 3))
        torch.testing.assert_close(remainder, expected, rtol=1e-13, atol=0)
        constant, direct = kernel(x0, x1, stable=True, return_components=True)
        torch.testing.assert_close(constant, scale[..., None], rtol=1e-13, atol=0)
        torch.testing.assert_close(direct, remainder, rtol=0, atol=0)
        torch.testing.assert_close(constant + direct, kernel(x0, x1, stable=True), rtol=0, atol=0)
        gradients = torch.autograd.grad(constant.sum() + direct.sum(),
                                        (kernel.raw_scale, kernel.raw_lengthscales))
        for gradient in gradients:
            self.assertTrue(torch.isfinite(gradient).all().item())
        remainder.sum().backward()
        for parameter in (kernel.raw_scale, kernel.raw_lengthscales):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all().item())

    def test_gaussian_kernel_torchify_matches_numpy_backend(self):
        """KernelGaussian.parsed_single_integral_01d has a torch branch (self.npt.distributions.Normal)
        and a SciPy branch (scipy.special.ndtr); both should agree on the same inputs."""
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        x = np.random.default_rng(7).uniform(0, 1, size=(4, 2))
        kernel_np = KernelGaussian(d=2, lengthscales=[0.5, 0.3])
        kernel_torch = KernelGaussian(d=2, lengthscales=[0.5, 0.3], torchify=True)
        kint_np = kernel_np.single_integral_01d(x)
        kint_torch = kernel_torch.single_integral_01d(torch.from_numpy(x)).detach().numpy()
        np.testing.assert_allclose(kint_np, kint_torch, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
