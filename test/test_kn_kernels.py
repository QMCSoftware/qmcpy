from qmcpy import (
    KernelDigShiftInvar,
    KernelDigShiftInvarAdaptiveAlpha,
    KernelDigShiftInvarCombined,
    KernelGaussian,
    KernelMultiTask,
    KernelShiftInvar,
    KernelShiftInvarCombined,
)
from qmcpy.kernel.si_dsi_kernels import AbstractSIDSIKernel
from qmcpy.util import MethodImplementationError
from qmcpy.util.transforms import tf_exp_eps, tf_exp_eps_inv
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

    def test_shift_invariance(self):
        """A common shift preserves the Gram matrix, modulo one or by XOR."""
        bits = np.array([[0, 15], [9, 6], [4, 3], [10, 1]], dtype=np.uint64)
        shift = np.array([12, 4], dtype=np.uint64)
        for cls in (KernelShiftInvar, KernelDigShiftInvar, KernelDigShiftInvarCombined,
                    KernelDigShiftInvarAdaptiveAlpha):
            with self.subTest(kernel=cls.__name__):
                if cls is KernelShiftInvar:
                    kernel, x, shifted = cls(d=2), bits / 16, ((bits + shift) % 16) / 16
                else:
                    kernel, x, shifted = cls(d=2, t=4), bits, bits ^ shift
                gram = kernel(x[:, None], x)
                self.assertEqual(gram.shape, (4, 4))
                self.assertLess(gram[0, 1], gram[0, 0])
                np.testing.assert_allclose(gram, gram.T)
                self.assertGreaterEqual(np.linalg.eigvalsh(gram).min(), -1e-12)
                np.testing.assert_allclose(kernel(shifted[:, None], shifted), gram, atol=1e-12)
                np.testing.assert_allclose(kernel(x[:, None], x, stable=True), gram, atol=1e-12)

    def test_multitask_covariance(self):
        """Check both task factorizations against the Gaussian covariance blocks."""
        x = np.array([[0.0], [0.5], [1.0]])
        task = np.arange(2)
        gaussian = np.exp(-0.5 * ((x - x.T) / 0.5) ** 2)
        for method, factor, expected in (
            ("LOW RANK", [[1.0], [-2.0]], [[2, -2], [-2, 6]]),
            ("CHOLESKY", [-2.0], [[1, -2], [-2, 8]]),
        ):
            with self.subTest(method=method):
                kernel = KernelMultiTask(
                    KernelGaussian(d=1, lengthscales=0.5), num_tasks=2,
                    method=method, factor=np.array(factor), diag=[1.0, 2.0],
                )
                gram = kernel(task[:, None, None, None], task[None, :, None, None], x[:, None], x)
                np.testing.assert_allclose(gram, np.array(expected)[:, :, None, None] * gaussian)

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
