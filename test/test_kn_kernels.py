from decimal import Decimal, localcontext
from io import BytesIO
from math import prod

from qmcpy import (
    KernelCentered,
    KernelDigShiftInvar,
    KernelDigShiftInvarAdaptiveAlpha,
    KernelDigShiftInvarCombined,
    KernelGaussian,
    KernelMultiTask,
    KernelShiftInvar,
    KernelShiftInvarCombined,
    KernelSquaredExponential,
    KernelWarnock,
)
from qmcpy.kernel.si_dsi_kernels import AbstractSIDSIKernel
from qmcpy.util import MethodImplementationError
from qmcpy.util.transforms import (
    EPS64, tf_exp, tf_exp_eps, tf_exp_eps_inv, tf_exp_inv, tf_identity, tf_square, tf_square_inv,
)
import numpy as np
import unittest


class KernelsTest(unittest.TestCase):

    def test_unit_cube_aliases(self):
        full = ("single_integral", "double_integral")
        remainders = ("single_integral_minus_constant", "double_integral_minus_constant")
        diagonal = ("diagonal_integral", "diagonal_integral_minus_constant", "integral_components")
        for cls, methods in (
            (KernelCentered, full + remainders + diagonal),
            (KernelShiftInvar, full + diagonal),
            (KernelGaussian, full + remainders),
            (KernelSquaredExponential, full + remainders),
            (KernelWarnock, full),
            (KernelShiftInvarCombined, full),
            (KernelDigShiftInvar, full),
            (KernelMultiTask, full),
        ):
            with self.subTest(kernel=cls):
                for name in methods:
                    self.assertIs(getattr(cls, name + "_unit_cube"), getattr(cls, name + "_01d"))
        kernel = KernelMultiTask(KernelGaussian(2), num_tasks=2)
        x = np.array([[0.25, 0.75]])
        np.testing.assert_array_equal(kernel.single_integral_unit_cube(0, 1, x),
                                      kernel.single_integral_01d(0, 1, x))
        np.testing.assert_array_equal(kernel.double_integral_unit_cube(task0=0, task1=1),
                                      kernel.double_integral_01d(0, 1))
        self.assertRaises(TypeError, kernel.double_integral_unit_cube)
        self.assertRaises(TypeError, kernel.single_integral_unit_cube, x=x)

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

    def test_si_weight_domain_and_default_representation(self):
        above = np.nextafter(EPS64, np.inf)
        with np.errstate(invalid="raise", divide="raise"):
            for g in (0., 1e-18, np.nextafter(EPS64, 0.), EPS64):
                with self.subTest(weight=g):
                    with self.assertRaisesRegex(ValueError, "EPS64.*tf_exp_inv.*tf_identity.*tf_square_inv"):
                        KernelShiftInvar(2, weights=[0.125, g])
                    with self.assertRaisesRegex(ValueError, "EPS64"):
                        KernelShiftInvar(1, lengthscales=g, tfs_weights=(tf_exp_eps_inv, tf_exp_eps))
            for g in (-1., 1j, np.inf, -np.inf, np.nan):
                with self.subTest(weight=g), self.assertRaisesRegex(ValueError, "finite, real and nonnegative"):
                    KernelShiftInvar(2, weights=[g, 0.125], tfs_weights=(tf_square_inv, tf_square))
            for transforms in ((tf_exp_inv, tf_exp), (np.log, np.exp)):
                with self.assertRaisesRegex(ValueError, "strictly positive"):
                    KernelShiftInvar(1, weights=0., tfs_lengthscales=transforms)

        g = np.array([above, 0.125])
        kernel = KernelShiftInvar(2, weights=g)
        np.testing.assert_array_equal(kernel.raw_lengthscales, np.log(g - EPS64))
        np.testing.assert_allclose(kernel.lengthscales, g, rtol=1e-15, atol=0)
        default = KernelShiftInvar(3, shape_weights=[2, 1])
        np.testing.assert_array_equal(default.raw_lengthscales, np.full((2, 1), np.log(2**(1/3) - 1 - EPS64)))

    def test_si_weight_transforms_and_aliases(self):
        g = np.array([[0., 0.125], [1e-18, 0.]])
        for transforms in ((tf_identity, tf_identity), (tf_square_inv, tf_square),
                           (lambda v: 2 * v, lambda v: v / 2)):
            a = KernelShiftInvar(2, weights=g, tfs_lengthscales=transforms)
            b = KernelShiftInvar(2, lengthscales=g, tfs_weights=transforms)
            np.testing.assert_array_equal(a.raw_lengthscales, b.raw_lengthscales)
            np.testing.assert_allclose(a.lengthscales, g, rtol=1e-15, atol=0)
            self.assertIs(a.tfs_lengthscales, transforms)
        for bad in (np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "finite raw"):
                KernelShiftInvar(1, weights=0., tfs_weights=(lambda v: np.full_like(v, bad), tf_identity))
        # Nonnegative weights are specific to the ordinary SI class.
        for cls in (KernelShiftInvarCombined, KernelDigShiftInvar,
                    KernelDigShiftInvarCombined, KernelDigShiftInvarAdaptiveAlpha):
            with self.subTest(kernel=cls), self.assertRaisesRegex(AssertionError, "positive"):
                cls(d=2, weights=0., tfs_weights=(tf_identity, tf_identity))

    def test_si_torch_weight_domains_gradients_and_checkpoints(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        for g in (0., np.nextafter(EPS64, 0.), EPS64, -1., np.inf, np.nan, 1j):
            with self.subTest(weight=g), self.assertRaises(ValueError):
                KernelShiftInvar(1, weights=torch.tensor([g]), torchify=True)
        with self.assertRaisesRegex(ValueError, "strictly positive"):
            KernelShiftInvar(1, weights=0., tfs_weights=(tf_exp_inv, tf_exp), torchify=True)
        for g in (-1e-50, [-1e-50]):
            with self.assertRaises(ValueError):
                KernelShiftInvar(1, weights=g, tfs_weights=(tf_identity, tf_identity), torchify=True)
        if torch.get_default_dtype() == torch.float32:
            with self.assertRaisesRegex(ValueError, "torch.float64"):
                KernelShiftInvar(1, weights=1e-50, tfs_weights=(tf_square_inv, tf_square), torchify=True)
        above = torch.tensor([np.nextafter(EPS64, np.inf)], dtype=torch.float64)
        kernel = KernelShiftInvar(1, weights=above, torchify=True)
        torch.testing.assert_close(kernel.raw_lengthscales, (above - EPS64).log(), rtol=0, atol=0)
        frozen = KernelShiftInvar(3, weights=0., shape_lengthscales=[2, 1], requires_grad_weights=False,
                                  tfs_weights=(tf_identity, tf_identity), torchify=True)
        self.assertFalse(frozen.raw_lengthscales.requires_grad)
        self.assertEqual(frozen.lengthscales.shape, (2, 1))

        x = torch.zeros(2, dtype=torch.float64)
        for transforms, values in ((None, [[0.125, 0.25], [0.5, 1.]]),
                                   ((tf_square_inv, tf_square), [[0., 0.], [0., 1e-18]])):
            g = torch.tensor(values, dtype=x.dtype)
            options = dict(torchify=True, alpha=torch.ones_like(x), tfs_weights=transforms)
            kernel = KernelShiftInvar(2, weights=g, **options)
            constant, remainder = kernel(x, x, stable=True, return_components=True)
            torch.testing.assert_close(kernel.lengthscales, g, rtol=1e-14, atol=0)
            torch.testing.assert_close(constant + remainder, kernel(x, x), rtol=1e-14, atol=0)
            if transforms is not None:
                # At x=t, q=pi^2/3. Only one coordinate is active in the second batch.
                q = np.pi**2 / 3
                torch.testing.assert_close(remainder, g[:, 1] * q, rtol=1e-14, atol=0)
                grad = torch.autograd.grad(remainder.sum(), kernel.raw_lengthscales)[0]
                torch.testing.assert_close(grad, 2 * g.sqrt() * q, rtol=1e-14, atol=0)
            checkpoint = BytesIO()
            torch.save(kernel.state_dict(), checkpoint)
            checkpoint.seek(0)
            restored = KernelShiftInvar(2, lengthscales=torch.ones_like(g), **options)
            restored.load_state_dict(torch.load(checkpoint, weights_only=True), strict=True)
            torch.testing.assert_close(restored.raw_lengthscales, kernel.raw_lengthscales, rtol=0, atol=0)
            torch.testing.assert_close(restored.kernel_minus_constant(x, x), remainder, rtol=0, atol=0)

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
