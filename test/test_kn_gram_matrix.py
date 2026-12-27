from decimal import Decimal, localcontext
from fractions import Fraction
from math import prod
import unittest

import numpy as np

import qmcpy as qp
from qmcpy.kernel import gram_matrix
from qmcpy.util.transforms import tf_exp, tf_exp_inv


PI = Decimal("3.141592653589793238462643383279502884197169399375105820974944592307816406286209")
PRODUCTS = (
    qp.KernelCentered, qp.KernelSymmetric, qp.KernelWrapAround,
    qp.KernelMixture, qp.KernelWeightedL2Star, qp.KernelUnanchored,
)
FULL_ONLY = (qp.KernelWarnock, qp.KernelGaussian, qp.KernelSquaredExponential)


def _periodic_contrast(a, b):
    # B4(t) - B4(0) = t^2 (1-t)^2. Use the actual stored coordinates.
    with localcontext() as ctx:
        ctx.prec = 80
        delta = abs(Decimal.from_float(float(a)) - Decimal.from_float(float(b)))
        return float(4 * PI**4 / 3 * delta**2 * (1 - delta)**2)


class GramMatrixTest(unittest.TestCase):

    def test_centered_rank_and_operations(self):
        self.assertIs(qp.gram_matrix, gram_matrix)
        x = np.array([[0.25], [0.5]])
        kernel = qp.KernelCentered(d=1, scale=1., weights=1.)
        full = gram_matrix(x, kernel)
        rem = gram_matrix(x, kernel, component="remainder")
        np.testing.assert_array_equal(full, [[1.25, 1.], [1., 1.]])
        np.testing.assert_array_equal(rem, [[0.25, 0.], [0., 0.]])
        self.assertEqual(np.linalg.matrix_rank(full), 2)
        self.assertEqual(np.linalg.matrix_rank(rem), 1)
        # The characteristic polynomial of the full matrix is t^2 - 9t/4 + 1/4.
        eig = (9 + np.array([-1., 1.]) * np.sqrt(65)) / 8
        np.testing.assert_allclose(np.linalg.eigvalsh(full), eig, rtol=1e-14, atol=0)
        np.testing.assert_array_equal(np.linalg.eigvalsh(rem), [0., 0.25])
        v = np.array([1., 2.])
        np.testing.assert_array_equal(full @ v, [3.25, 3.])
        np.testing.assert_array_equal(rem @ v, [0.25, 0.])
        self.assertEqual(v @ full @ v, 9.25)
        self.assertEqual(v @ rem @ v, 0.25)
        self.assertEqual(np.linalg.det(rem), 0.)

    def test_repeated_points_and_zero_weights(self):
        x = np.array([[0.125, 0.25], [0.125, 0.25], [0.75, 0.5]])
        for cls in (*PRODUCTS, qp.KernelShiftInvar, *FULL_ONLY):
            with self.subTest(kernel=cls):
                full = gram_matrix(x, cls(2))
                np.testing.assert_array_equal(full[0], full[1])
                self.assertLess(np.linalg.matrix_rank(full), len(x))
        for cls in PRODUCTS:
            with self.subTest(kernel=cls):
                kernel = cls(2, weights=0.)
                np.testing.assert_array_equal(gram_matrix(x, kernel), np.ones((3, 3)))
                np.testing.assert_array_equal(gram_matrix(x, kernel, component="remainder"),
                                              np.zeros((3, 3)))
                active = cls(2, weights=[0., 0.5])
                np.testing.assert_array_equal(gram_matrix(x, active),
                                              gram_matrix(x[:, 1:], cls(1, weights=0.5)))
                for product in (kernel, active):
                    constant, remainder = product(x[:, None], x[None], stable=True, return_components=True)
                    np.testing.assert_array_equal(remainder, gram_matrix(x, product, component="remainder"))
                    self.assertLess(np.linalg.matrix_rank(remainder), len(x))
                    np.testing.assert_array_equal(constant + remainder, gram_matrix(x, product))

    def test_signed_singular_remainder(self):
        x = np.array([[0.], [1.]])
        kernel = qp.KernelSymmetric(1, weights=2.)
        rem = gram_matrix(x, kernel, component="remainder")
        np.testing.assert_array_equal(rem, [[2., -2.], [-2., 2.]])
        np.testing.assert_array_equal(np.linalg.eigvalsh(rem), [0., 4.])

    def test_batched_decaying_weights_against_decimal(self):
        # At x=1/8, t=1/4 the same one-dimensional term occurs in every factor.
        x = np.full((2, 3), [[0.125], [0.25]])
        scales = np.array([2.5, 1e-18])
        powers = np.arange(2, 5)[:, None]
        with localcontext() as ctx:
            ctx.prec = 80
            terms = {
                qp.KernelCentered: Decimal(1) / 4,
                qp.KernelSymmetric: Decimal(3) / 4,
                qp.KernelWrapAround: Decimal(25) / 64,
                qp.KernelMixture: Decimal(81) / 128,
                qp.KernelWeightedL2Star: Decimal(3) / 4,
                qp.KernelUnanchored: Decimal(3) / 32,
                qp.KernelShiftInvar: 11 * PI**2 / 96,
            }
            for cls, term in terms.items():
                options = {}
                if cls is qp.KernelShiftInvar:
                    transforms = (tf_exp_inv, tf_exp)
                    options = dict(alpha=1, tfs_scale=transforms, tfs_weights=transforms)
                for first in (0.125, 1e-18):
                    with self.subTest(kernel=cls, first=first):
                        weights = first / np.arange(1., 4.) ** powers
                        kernel = cls(3, weights=weights, scale=scales[:, None, None], **options)
                        full = gram_matrix(x, kernel)
                        rem = gram_matrix(x, kernel, component="remainder")
                        self.assertEqual(rem.shape, (2, 3, 2, 2))
                        self.assertEqual(full.shape, rem.shape)
                        if cls in PRODUCTS:
                            constant, direct = kernel(x[:, None], x[None], stable=True, return_components=True)
                            self.assertEqual(constant.shape, (2, 1, 1, 1))
                            np.testing.assert_array_equal(constant, kernel.scale[..., None])
                            np.testing.assert_array_equal(direct, rem)
                            np.testing.assert_array_equal(kernel(x[:, None], x[None], stable=True), full)
                        factors = [prod(1 + Decimal.from_float(g) * term for g in row)
                                   for row in weights]
                        expected = np.array([[float(Decimal.from_float(s) * (f - 1))
                                              for f in factors] for s in scales])
                        self.assertTrue((expected > 0).all())
                        np.testing.assert_allclose(rem[..., 0, 1], expected, rtol=5e-14, atol=0)
                        np.testing.assert_allclose(full, scales[:, None, None, None] + rem,
                                                   rtol=5e-14, atol=0)
                        if first == 1e-18:
                            np.testing.assert_array_equal(full[..., 0, 1] - kernel.scale[..., 0], 0.)

    def test_periodic_close_points_and_permutations(self):
        kernel = qp.KernelShiftInvar(1, alpha=2, weights=1., scale=1.)
        v = np.array([1., -1.])
        order = [4, 2, 1, 0, 3]
        for dtype in (np.float16, np.float32, np.float64):
            x = np.array([[0.], [0.000109], [0.5], [0.5], [1.]], dtype=dtype)
            for component in ("full", "remainder"):
                with self.subTest(dtype=dtype, component=component):
                    gram = gram_matrix(x, kernel, component=component)
                    np.testing.assert_array_equal(gram, gram.T)
                    np.testing.assert_array_equal(gram[2], gram[3])
                    np.testing.assert_array_equal(gram[0], gram[4])
                    np.testing.assert_array_equal(gram_matrix(x[order], kernel, component=component),
                                                  gram[order][:, order])
                    for i in (0, 4):
                        pair = gram[np.ix_([i, 1], [i, 1])]
                        ref = _periodic_contrast(x[i, 0], x[1, 0])
                        np.testing.assert_allclose(v @ pair @ v, ref, rtol=2e-9, atol=0)

    def test_periodic_torch_precision_and_gradients(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch is unavailable")
        kernel = qp.KernelShiftInvar(1, alpha=2, weights=1., torchify=True)
        batched = qp.KernelShiftInvar(
            1, alpha=torch.tensor([2.], dtype=torch.float64), torchify=True,
            weights=torch.tensor([[1.], [0.5]], dtype=torch.float64),
        )
        for dtype in (torch.float16, torch.float32, torch.float64):
            x = torch.tensor([[0.], [0.000109]], dtype=dtype, requires_grad=True)
            delta = x[1, 0].item()
            ref = _periodic_contrast(0., delta)
            for component in ("full", "remainder"):
                with self.subTest(dtype=dtype, component=component):
                    gram = gram_matrix(x, kernel, component=component)
                    self.assertEqual(gram.dtype, torch.promote_types(dtype, torch.get_default_dtype()))
                    self.assertTrue(torch.equal(gram, gram.T))
                    q = 2 * (gram[0, 0] - gram[0, 1]).item()
                    self.assertGreater(q, 0.)
                    # The stored entries and the Bernoulli coefficient can differ in precision.
                    entry_error = 2 * torch.finfo(gram.dtype).eps * gram[0, 0].item()
                    coeff_error = 4 * torch.finfo(kernel.alpha.dtype).eps * ref
                    self.assertLessEqual(abs(q - ref), entry_error + coeff_error)

                    matrices = gram_matrix(x, batched, component=component)
                    self.assertEqual(matrices.dtype, torch.float64)
                    contrasts = 2 * (matrices[:, 0, 0] - matrices[:, 0, 1])
                    np.testing.assert_allclose(contrasts.detach().numpy(), [ref, ref / 2],
                                               rtol=2e-9, atol=0)
                    dx, = torch.autograd.grad(contrasts[0], x)
                    slope = 8 * np.pi**4 / 3 * delta * (1 - delta) * (1 - 2 * delta)
                    torch.testing.assert_close(dx, x.new_tensor([[-slope], [slope]]),
                                               rtol=torch.finfo(dtype).eps * 4, atol=0)

    def test_symmetric_amplification(self):
        for d, gap in ((56, 2.0**-55), (60, 1e-18)):
            kernel = qp.KernelSymmetric(d)
            exact = Fraction(gap) * 2**d
            for j in (0, d // 2, d - 1):
                with self.subTest(d=d, coordinate=j):
                    x = np.zeros((2, d))
                    x[:, j] = gap, 1.
                    full = gram_matrix(x, kernel)
                    rem = gram_matrix(x, kernel, component="remainder")
                    self.assertEqual(full[0, 1], float(exact))
                    self.assertEqual(rem[0, 1], float(exact - 1))
                    np.testing.assert_array_equal(rem, rem.T)
                    constant, direct = kernel(x[:, None], x[None], stable=True, return_components=True)
                    np.testing.assert_array_equal(direct, rem)
                    np.testing.assert_array_equal(kernel(x[:, None], x[None], stable=True), full)
                    self.assertEqual(constant.item(), 1.)

    def test_full_only_kernels(self):
        x = np.array([[0], [1]], dtype=np.uint8)
        for cls in FULL_ONLY:
            with self.subTest(kernel=cls):
                kernel = cls(1, scale=2.5)
                if cls is qp.KernelWarnock:
                    expected = [[2.5, 0.], [0., 0.]]
                    reason = "multiplicative scale"
                else:
                    expected = 2.5 * np.exp([[0., -0.5], [-0.5, 0.]])
                    reason = "indefinite"
                np.testing.assert_allclose(gram_matrix(x, kernel), expected, rtol=1e-14, atol=0)
                with self.assertRaisesRegex(ValueError, reason):
                    gram_matrix(x, kernel, component="remainder")

    def test_inputs_and_domains(self):
        kernel = qp.KernelCentered(1)
        x = np.array([[0.25]])
        for component in ("other", None, 1, np.array(["full"])):
            with self.assertRaisesRegex(ValueError, "component"):
                gram_matrix(x, kernel, component=component)
        with self.assertRaises(TypeError):
            gram_matrix(x, kernel, "full")
        with self.assertRaises(TypeError):
            gram_matrix(x, qp.KernelMatern12(1))
        for wrong in (x[0], x[:, None], np.zeros((2, 2))):
            with self.assertRaisesRegex(ValueError, "shape"):
                gram_matrix(wrong, kernel)
        for wrong in (x.astype(complex), x.astype(bool), x.astype(str)):
            with self.assertRaises(TypeError):
                gram_matrix(wrong, kernel)
        for cls in (qp.KernelCentered, qp.KernelShiftInvar, qp.KernelGaussian):
            for value in (np.nan, np.inf, -np.inf):
                with self.assertRaisesRegex(ValueError, "finite"):
                    gram_matrix(np.array([[value]]), cls(1))
        with self.assertRaisesRegex(ValueError, "unit cube"):
            gram_matrix(-x, kernel, component="remainder")
        np.testing.assert_allclose(gram_matrix(-x, qp.KernelGaussian(1)), [[1.]])

    def test_torch_cpu_batches_and_gradients(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch is unavailable")
        x = torch.tensor([[0.125], [0.25]], dtype=torch.float64, requires_grad=True)
        scales = torch.tensor([[2.5], [1e-18]], dtype=torch.float64)
        weights = torch.tensor([[1.], [1e-18]], dtype=torch.float64)
        for cls in (*PRODUCTS, qp.KernelShiftInvar, *FULL_ONLY):
            options = {}
            if cls not in FULL_ONLY:
                options["weights"] = weights
            if cls is qp.KernelShiftInvar:
                transforms = (tf_exp_inv, tf_exp)
                options.update(alpha=torch.ones(1, dtype=torch.float64),
                               tfs_scale=transforms, tfs_weights=transforms)
            if cls in (qp.KernelGaussian, qp.KernelSquaredExponential):
                options.update(tfs_scale=(tf_exp_inv, tf_exp),
                               lengthscales=torch.ones(1, dtype=torch.float64))
            kernel = cls(1, torchify=True, scale=scales, **options)
            modes = ("full",) if cls in FULL_ONLY else ("full", "remainder")
            for mode in modes:
                with self.subTest(kernel=cls, mode=mode):
                    matrix = gram_matrix(x, kernel, component=mode)
                    self.assertEqual(matrix.shape, (2, 2, 2))
                    self.assertEqual(matrix.device.type, "cpu")
                    self.assertEqual(matrix.dtype, x.dtype)
                    pair = kernel if mode == "full" else kernel.kernel_minus_constant
                    torch.testing.assert_close(matrix[:, 0, 1], pair(x[0], x[1]), rtol=1e-13, atol=0)
                    inputs = [x, kernel.raw_scale]
                    if cls is not qp.KernelWarnock:
                        inputs.append(kernel.raw_lengthscales)
                    grads = torch.autograd.grad(matrix[:, 0, 1].sum(), inputs)
                    for grad in grads:
                        self.assertTrue(torch.isfinite(grad).all().item())
                    if cls is qp.KernelCentered and mode == "remainder":
                        expected = scales * weights / 4
                        torch.testing.assert_close(grads[1], expected, rtol=1e-13, atol=0)
                        torch.testing.assert_close(grads[2], scales * weights.sqrt() / 2,
                                                   rtol=1e-13, atol=0)
                        self.assertAlmostEqual(grads[0][1, 0].item(), -2.5)
        ends = torch.tensor([[0], [1]], dtype=torch.uint8)
        gaussian = qp.KernelGaussian(1, torchify=True)
        torch.testing.assert_close(gram_matrix(ends, gaussian), gram_matrix(ends.double(), gaussian))
        with self.assertRaises(TypeError):
            gram_matrix(x, qp.KernelCentered(1))
        with self.assertRaises(TypeError):
            gram_matrix(x.detach().numpy(), qp.KernelCentered(1, torchify=True))
