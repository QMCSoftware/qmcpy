from decimal import Decimal, localcontext
from math import prod
import unittest
from unittest.mock import patch

import numpy as np

from qmcpy import (
    KernelCentered,
    KernelGaussian,
    KernelMatern32,
    KernelMixture,
    KernelShiftInvar,
    KernelSquaredExponential,
    KernelSymmetric,
    KernelUnanchored,
    KernelWarnock,
    KernelWeightedL2Star,
    KernelWrapAround,
    Lattice,
    gram_matrix,
    squared_discrepancy,
)
from qmcpy.util.transforms import tf_exp, tf_exp_inv, tf_identity


PI = Decimal("3.141592653589793238462643383279502884197169399375105820974944592307816406286209")


class EmptyPointSetTest(unittest.TestCase):

    weighted = (KernelCentered, KernelSymmetric, KernelWrapAround, KernelMixture,
                KernelWeightedL2Star, KernelUnanchored, KernelShiftInvar)

    def test_centered_empty_set(self):
        # I = (13/12)**d, H = (5/4)**d. The one-IID ratio is I / (H - I).
        for d, integral, ratio in ((1, 13 / 12, 13 / 2), (2, 169 / 144, 169 / 56)):
            kernel = KernelCentered(d)
            self.assertAlmostEqual(squared_discrepancy(None, kernel), integral)
            self.assertEqual(squared_discrepancy(None, kernel, normalization="empty"), 1.)
            self.assertAlmostEqual(squared_discrepancy(None, kernel, normalization="one_iid"), ratio)

    def test_none_matches_empty_array_with_batches(self):
        scales = np.array([0.75, 2.5])[:, None, None]
        for d in (1, 2, 5, 16):
            empty = np.empty((0, d))
            decay = 1 / np.arange(1., d + 1)**2
            weights = np.stack([0.125 * decay, 1e-18 * decay, decay * (np.arange(d) % 2 == 0)])
            for cls in (*self.weighted, KernelGaussian, KernelSquaredExponential, KernelWarnock):
                options = {}
                if cls in self.weighted:
                    options["weights"] = weights
                    if cls is KernelShiftInvar:
                        options["tfs_weights"] = (tf_identity, tf_identity)
                elif cls is not KernelWarnock:
                    options["lengthscales"] = np.array([[0.125], [1.], [1e12]])
                kernel = cls(d, scale=scales, **options)
                shape = (2, 1) if cls is KernelWarnock else (2, 3)
                for mode in ("none", "empty", "one_iid"):
                    with self.subTest(kernel=cls, d=d, mode=mode):
                        expected = squared_discrepancy(empty, kernel, normalization=mode)
                        actual = squared_discrepancy(None, kernel, normalization=mode)
                        self.assertEqual(actual.shape, shape)
                        self.assertTrue(np.isfinite(actual).all())
                        np.testing.assert_array_equal(actual, expected)
                        np.testing.assert_array_equal(
                            squared_discrepancy(None, kernel, weights=[], normalization=mode,
                                                memory_budget_mib=1e-6), expected)
                        if mode == "empty":
                            np.testing.assert_array_equal(actual, np.ones(shape))

    def test_zero_weights_and_undefined_normalization(self):
        for cls in self.weighted:
            options = dict(tfs_weights=(tf_identity, tf_identity)) if cls is KernelShiftInvar else {}
            for d in (1, 2, 5, 16):
                kernel = cls(d, scale=2.5, weights=0., **options)
                with self.subTest(kernel=cls, d=d):
                    for x in (None, np.empty((0, d))):
                        self.assertAlmostEqual(squared_discrepancy(x, kernel), 2.5)
                        self.assertEqual(squared_discrepancy(x, kernel, normalization="empty"), 1.)
                        with self.assertRaisesRegex(ValueError, "one_iid.*denominator"):
                            squared_discrepancy(x, kernel, normalization="one_iid")

    def test_none_keeps_validation(self):
        kernel = KernelCentered(2)
        for weights in ([1.], [0.], [np.nan], 1., [[]], np.empty(0, dtype=complex)):
            with self.subTest(weights=weights), self.assertRaisesRegex(ValueError, "quadrature weights"):
                squared_discrepancy(None, kernel, weights)
        with self.assertRaisesRegex(ValueError, "normalization"):
            squared_discrepancy(None, kernel, normalization="unknown")
        with self.assertRaisesRegex(ValueError, "memory_budget_mib"):
            squared_discrepancy(None, kernel, memory_budget_mib=0)
        with self.assertRaisesRegex(TypeError, "NumPy-backed"):
            squared_discrepancy(None, KernelMatern32(2))
        with self.assertRaisesRegex(ValueError, "shape"):
            squared_discrepancy([], kernel)


class SquaredDiscrepancyTest(unittest.TestCase):

    def test_periodic_lattice_with_ordinary_and_tiny_coordinate_weights(self):
        n, scale = 64, 2.5
        x = (np.arange(n) / n)[:, None]
        for gamma in (0.125, 1e-18):
            with self.subTest(gamma=gamma):
                kernel = KernelShiftInvar(
                    d=1,
                    alpha=1,
                    scale=scale,
                    weights=gamma,
                    tfs_weights=(tf_exp_inv, tf_exp) if gamma == 1e-18 else None,
                )
                empty_normalized = gamma * np.pi**2 / (3 * n**2)
                np.testing.assert_allclose(
                    squared_discrepancy(x, kernel), scale * empty_normalized, rtol=1e-10, atol=0
                )
                np.testing.assert_allclose(
                    squared_discrepancy(x, kernel, normalization="empty"),
                    empty_normalized, rtol=1e-10, atol=0,
                )
                np.testing.assert_allclose(
                    squared_discrepancy(x, kernel, normalization="one_iid"),
                    1 / n**2, rtol=1e-10, atol=0,
                )
                if gamma == 1e-18:
                    self.assertEqual(kernel(x[0], x[0], stable=True) - kernel.scale[0], 0.0)

    def test_si_zero_coordinate_removes_a_dimension(self):
        x = np.arange(8)[:, None] * [1, 3, 5] % 8 / 8
        active = x[:, [0, 2]]
        transforms = (tf_identity, tf_identity)
        kernel = KernelShiftInvar(3, scale=2.5, weights=[0.125, 0., 0.2], tfs_weights=transforms)
        reduced = KernelShiftInvar(2, scale=2.5, weights=[0.125, 0.2], tfs_weights=transforms)
        for component in ("full", "remainder"):
            np.testing.assert_array_equal(gram_matrix(x, kernel, component=component),
                                          gram_matrix(active, reduced, component=component))
        np.testing.assert_array_equal(kernel(x, x[0], beta0=[0, 1, 0]), 0.)
        # The first budget cannot fit even one pair. Unequal weights force blocks.
        w = np.array([1, 2, 3, 1, 2, 3, 1, 3]) / 16
        for weights, budget in ((None, 1e-6), (w, 0.002)):
            for mode in ("none", "empty", "one_iid"):
                options = dict(weights=weights, normalization=mode, memory_budget_mib=budget)
                np.testing.assert_allclose(squared_discrepancy(x, kernel, **options),
                                           squared_discrepancy(active, reduced, **options), rtol=1e-13, atol=0)

    def test_si_all_zero_weights(self):
        x = np.arange(8)[:, None] / 8
        kernel = KernelShiftInvar(1, scale=2.5, weights=0., tfs_weights=(tf_identity, tf_identity))
        constant, direct = kernel(x[:, None], x[None], stable=True, return_components=True)
        self.assertEqual(constant.item(), 2.5)
        np.testing.assert_array_equal(direct, np.zeros((8, 8)))
        np.testing.assert_array_equal(gram_matrix(x, kernel), np.full((8, 8), 2.5))
        np.testing.assert_array_equal(gram_matrix(x, kernel, component="remainder"), direct)
        for points, weights, raw, normalized in ((x, None, 0., 0.), (x, np.arange(1, 9) / 36, 0., 0.),
                                                (x[:0], None, 2.5, 1.)):
            options = dict(weights=weights, memory_budget_mib=0.001)
            self.assertEqual(squared_discrepancy(points, kernel, **options), raw)
            self.assertEqual(squared_discrepancy(points, kernel, normalization="empty", **options), normalized)
            with self.assertRaisesRegex(ValueError, "denominator"):
                squared_discrepancy(points, kernel, normalization="one_iid", **options)

    def test_periodic_lattice_precision(self):
        # The unit-weight diagonal is 2*zeta(2*alpha). Only frequencies
        # divisible by n survive the average over a complete grid.
        ratios = ((1, 3), (1, 45), (2, 945), (1, 4725), (2, 93555))
        for alpha, (num, den) in enumerate(ratios, start=1):
            # Use a smaller grid when n**(-2*alpha) approaches roundoff.
            n = 64 if alpha <= 3 else 4
            kernel = KernelShiftInvar(d=1, alpha=alpha, weights=1., scale=1.)
            with localcontext() as context:
                context.prec = 80
                diagonal = PI**(2 * alpha) * num / den
                expected = float(diagonal / n**(2 * alpha))
            # The rounding scale is the size of the entries being averaged.
            tol = 8 * np.finfo(float).eps * float(diagonal)
            w = np.full(n, 1 / n)
            for dtype in (np.float16, np.float32, np.float64):
                with self.subTest(alpha=alpha, dtype=dtype):
                    x = (np.arange(n) / n).astype(dtype)[:, None]
                    # Too small for a single pair if the lattice shortcut is lost.
                    actual = squared_discrepancy(x, kernel, memory_budget_mib=1e-6)
                    matrix = gram_matrix(x, kernel, component="remainder")
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=tol)
                    np.testing.assert_allclose(actual, w @ matrix @ w, rtol=0, atol=tol)

    def test_periodic_integer_endpoints(self):
        kernel = KernelShiftInvar(d=1, alpha=3, weights=1., scale=1.)
        # Both endpoints represent the same point on the circle.
        diagonal = 2 * np.pi**6 / 945
        for dtype in (np.uint8, np.int64):
            x = np.array([[0], [1]], dtype=dtype)
            for mode, expected in (("none", diagonal), ("empty", diagonal), ("one_iid", 1.)):
                with self.subTest(dtype=dtype, mode=mode):
                    actual = squared_discrepancy(x, kernel, normalization=mode)
                    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)

    def test_lattice_orders_shifts_and_permutations_use_one_column(self):
        n, d = 16, 3
        kernel = KernelShiftInvar(d=d, alpha=[1, 2, 1], scale=2.5)
        permutation = np.random.default_rng(7).permutation(n)
        for order in ("LINEAR", "RADICAL INVERSE", "GRAY"):
            for randomize in (False, "SHIFT"):
                lattice = Lattice(d, seed=7, order=order, randomize=randomize)
                x = lattice(n, warn=False)
                for points, weights in ((x, None), (x[permutation], np.full(n, 1 / n))):
                    with self.subTest(order=order, shift=randomize, permuted=weights is not None):
                        matrix = kernel.kernel_minus_constant(points[:, None, :], points[None, :, :])
                        with patch.object(kernel, "kernel_minus_constant",
                                          wraps=kernel.kernel_minus_constant) as evaluate:
                            actual = squared_discrepancy(points, kernel, weights)
                        evaluate.assert_called_once()
                        left, right = evaluate.call_args.args
                        self.assertEqual((left.shape, right.shape), ((n, d), (d,)))
                        np.testing.assert_allclose(actual, matrix.mean(), rtol=1e-12, atol=0)

    def test_product_weights_against_dense_and_decimal(self):
        n, d = 16, 4
        x = Lattice(d, randomize=False)(n, warn=False)
        powers = np.array([2, 3, 4])[:, None]
        coordinates = np.arange(1, d + 1, dtype=float)
        for first in (0.125, 1e-18):
            kernel = KernelShiftInvar(
                d=d, alpha=1, scale=2.5, weights=first / coordinates**powers,
                tfs_weights=(tf_exp_inv, tf_exp),
            )
            matrix = kernel.kernel_minus_constant(x[:, None, :], x[None, :, :])
            # Independent full products on the exact dyadic grid, using B2(u).
            with localcontext() as context:
                context.prec = 80
                factors = [[2 * PI**2 * (u**2 - u + Decimal(1) / 6)
                            for u in map(Decimal.from_float, row)] for row in x]
                expected = []
                for power in (2, 3, 4):
                    gamma = [Decimal(str(first)) / j**power for j in range(1, d + 1)]
                    column = [prod(1 + g * b for g, b in zip(gamma, row)) - 1 for row in factors]
                    mean = sum(column) / n
                    expected.append((Decimal("2.5") * mean, mean, mean / column[0]))

            for mode, reference, denominator in zip(
                ("none", "empty", "one_iid"), np.array(expected, dtype=float).T,
                (1, 2.5, matrix[:, 0, 0]),
            ):
                with self.subTest(first=first, mode=mode):
                    actual = squared_discrepancy(x, kernel, normalization=mode)
                    np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=0)
                    np.testing.assert_allclose(actual, matrix.mean(axis=(-2, -1)) / denominator,
                                               rtol=1e-12, atol=0)

    def test_lattice_can_be_indexed_by_a_later_coordinate(self):
        # The first coordinate only visits four positions. The second visits all eight.
        x = (np.arange(8)[:, None] * np.array([2, 3]) % 8) / 8
        kernel = KernelShiftInvar(d=2, alpha=1)
        with patch.object(kernel, "kernel_minus_constant", wraps=kernel.kernel_minus_constant) as evaluate:
            result = squared_discrepancy(x, kernel)
        self.assertEqual(evaluate.call_args.args[1].shape, (2,))
        matrix = kernel.kernel_minus_constant(x[:, None, :], x[None, :, :])
        np.testing.assert_allclose(result, matrix.mean(), rtol=1e-13, atol=0)

    def test_general_points_and_unequal_weights_use_dense_pairs(self):
        kernel = KernelShiftInvar(d=2, alpha=1)
        x = Lattice(2, randomize=False)(8, warn=False)
        mismatched = x.copy()
        mismatched[[2, 3], 1] = mismatched[[3, 2], 1]
        perturbed = x.copy()
        perturbed[1, 1] += 1e-10
        pooled = Lattice(2, replications=2, seed=7)(4).reshape(8, 2)
        cases = (
            ("partial prefix", x[:6], None),
            ("duplicate", x[[0, 1, 2, 3, 4, 5, 6, 6]], None),
            ("mismatched projections", mismatched, None),
            ("perturbed point", perturbed, None),
            ("pooled shifts", pooled, None),
            ("unequal weights", x, np.arange(1, 9) / 36),
        )
        for label, points, weights in cases:
            with self.subTest(case=label):
                n = len(points)
                w = np.full(n, 1 / n) if weights is None else weights
                matrix = kernel.kernel_minus_constant(points[:, None, :], points[None, :, :])
                with patch.object(kernel, "kernel_minus_constant",
                                  wraps=kernel.kernel_minus_constant) as evaluate:
                    actual = squared_discrepancy(points, kernel, weights)
                evaluate.assert_called_once()
                distance, origin = evaluate.call_args.args
                self.assertEqual(distance.shape, (n, n, 2))
                np.testing.assert_array_equal(origin, np.zeros(2))
                np.testing.assert_allclose(actual, w @ matrix @ w, rtol=1e-13, atol=0)

    def test_nonuniform_quadrature_with_decaying_coordinate_weights(self):
        d, scale = 8, 2.5
        x = np.array([np.zeros(d), np.full(d, 0.5)])
        coordinates = np.arange(1, d + 1, dtype=float)
        with localcontext() as context:
            context.prec = 80
            for first_weight in ("0.125", "1e-18"):
                for power in (2, 3, 4):
                    gamma = [Decimal(first_weight) / j**power for j in range(1, d + 1)]
                    # B2(0)=1/6 and B2(1/2)=-1/12 give the full diagonal and off-diagonal products.
                    diagonal = prod(1 + g * PI**2 / 3 for g in gamma) - 1
                    off_diagonal = prod(1 - g * PI**2 / 6 for g in gamma) - 1
                    kernel = KernelShiftInvar(
                        d=d,
                        alpha=1,
                        scale=scale,
                        weights=float(first_weight) / coordinates**power,
                        tfs_weights=(tf_exp_inv, tf_exp) if first_weight == "1e-18" else None,
                    )
                    for w0 in (0.25, -0.25):
                        with self.subTest(first_weight=first_weight, power=power, first_quad=w0):
                            weights = [w0, 1 - w0]
                            a, b = map(Decimal.from_float, weights)
                            weighted = (a**2 + b**2) * diagonal + 2 * a * b * off_diagonal
                            expected = (Decimal.from_float(scale) * weighted, weighted, weighted / diagonal)
                            for mode, value in zip(("none", "empty", "one_iid"), expected):
                                np.testing.assert_allclose(
                                    squared_discrepancy(x, kernel, weights, normalization=mode),
                                    float(value), rtol=1e-11, atol=0,
                                )

    def test_kernel_batches_and_scale_independent_normalization(self):
        scales = np.array([0.75, 2.5])[:, None]
        coordinate_weights = np.array([0.125, 0.25, 0.5])
        kernel = KernelShiftInvar(
            d=1,
            alpha=1,
            scale=scales[..., None],
            weights=coordinate_weights[:, None],
        )
        n = 8
        x = (np.arange(n) / n)[:, None]
        unit_diagonal = coordinate_weights * np.pi**2 / 3
        raw = squared_discrepancy(x, kernel)
        self.assertEqual(raw.shape, (2, 3))
        np.testing.assert_allclose(raw, scales * unit_diagonal / n**2, rtol=1e-12, atol=0)
        np.testing.assert_allclose(
            squared_discrepancy(x, kernel, normalization="empty"),
            np.broadcast_to(unit_diagonal / n**2, (2, 3)), rtol=1e-12, atol=0,
        )
        np.testing.assert_allclose(
            squared_discrepancy(x, kernel, normalization="one_iid"), 1 / n**2, rtol=1e-12, atol=0
        )

        empty = np.empty((0, 1))
        np.testing.assert_allclose(squared_discrepancy(empty, kernel, weights=[]),
                                   np.broadcast_to(scales, (2, 3)))
        np.testing.assert_array_equal(
            squared_discrepancy(empty, kernel, normalization="empty"), np.ones((2, 3))
        )
        np.testing.assert_allclose(
            squared_discrepancy(empty, kernel, normalization="one_iid"),
            np.broadcast_to(1 / unit_diagonal, (2, 3)), rtol=1e-12, atol=0,
        )

    def test_si_components_match_weighted_discrepancy(self):
        x = np.array([[0.0], [0.5]])
        weights = np.array([0.25, 0.75])
        kernel = KernelShiftInvar(d=1, alpha=1, scale=2.5, weights=0.125)
        constant, remainder = kernel(x[:, None, :], x[None, :, :], stable=True, return_components=True)
        raw = weights @ remainder @ weights
        # For these points R(0, 1/2) = -R(0, 0)/2, giving D^2 / R(0, 0) = 7/16.
        for mode, expected in (("none", raw), ("empty", raw / constant.item()), ("one_iid", 7 / 16)):
            with self.subTest(normalization=mode):
                actual = squared_discrepancy(x, kernel, weights, normalization=mode)
                np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0)

    def test_invalid_quadrature_weights(self):
        kernel = KernelShiftInvar(d=1)
        x = np.array([[0.0], [0.5]])
        for weights in ([0.25, 0.25], [0.4, 0.5], [0.5, 0.50000001], [], [1.0], [[0.5, 0.5]],
                        [np.nan, 1.0], [np.inf, 0.0], [0.5j, 1.0], ["0.5", "0.5"]):
            with self.subTest(weights=weights):
                with self.assertRaisesRegex(ValueError, "quadrature weights"):
                    squared_discrepancy(x, kernel, weights)
        with self.assertRaisesRegex(ValueError, "quadrature weights"):
            squared_discrepancy(np.empty((0, 1)), kernel, [1.0])
        # The exact mass is 2, although ordered float64 summation can give 1.
        with self.assertRaisesRegex(ValueError, "sum to one"):
            squared_discrepancy(np.zeros((4, 1)), kernel, [1e16, 1, -1e16, 1])

    def test_invalid_points_kernel_and_normalization(self):
        kernel = KernelShiftInvar(d=1)
        x = np.array([[0.0]])
        for points in ([0.0], [[0.0, 0.5]], [[np.nan]], [[np.inf]], [[1.5]], [[1j]]):
            with self.subTest(points=points):
                with self.assertRaisesRegex(ValueError, "x must"):
                    squared_discrepancy(points, kernel)
        with self.assertRaisesRegex(TypeError, "KernelShiftInvar"):
            squared_discrepancy(x, KernelMatern32(d=1))
        with self.assertRaisesRegex(ValueError, "normalization"):
            squared_discrepancy(x, kernel, normalization="unknown")

    def test_invalid_denominators_are_rejected(self):
        kernel = KernelShiftInvar(d=1)
        for mode, method in (
            ("empty", "double_integral_01d"),
            ("one_iid", "kernel_minus_constant"),
        ):
            for invalid in (0.0, -1.0, np.nan, np.inf):
                with self.subTest(mode=mode, denominator=invalid):
                    with patch.object(kernel, method, return_value=invalid):
                        with self.assertRaisesRegex(ValueError, "denominator"):
                            squared_discrepancy([[0.0]], kernel, normalization=mode)
                        with self.assertRaisesRegex(ValueError, "denominator"):
                            squared_discrepancy(None, kernel, normalization=mode)

    def test_negative_roundoff_is_returned(self):
        kernel = KernelShiftInvar(d=1, scale=2.5)
        # Simulate a negative roundoff result from the remainder matrix evaluation.
        with patch.object(kernel, "kernel_minus_constant", return_value=np.array([[-1e-18]])):
            self.assertEqual(squared_discrepancy([[0.0]], kernel), -1e-18)


class BlockedDiscrepancyTest(unittest.TestCase):

    def test_periodic_blocks_with_unequal_weights_against_decimal(self):
        scales = np.array([0.75, 2.5])[:, None]
        gamma = np.array([0.125, 1e-18])
        kernel = KernelShiftInvar(
            d=1, alpha=2, scale=scales[..., None], weights=gamma[:, None],
            tfs_weights=(tf_exp_inv, tf_exp),
        )
        w = np.array([1, 2, 3, 4, 6]) / 16
        for dtype in (np.float16, np.float32, np.float64):
            x = np.array([[0.], [0.000109], [0.72], [1.], [0.72]], dtype=dtype)
            # Evaluate B4 on the actual stored points, without folding distances.
            with localcontext() as context:
                context.prec = 80
                points = [Decimal.from_float(float(z)) for z in x[:, 0]]
                weights = list(map(Decimal.from_float, w))
                total = Decimal(0)
                for a, u in zip(weights, points):
                    for b, v in zip(weights, points):
                        r = abs(u - v)
                        total += a * b * (Decimal(1) / 30 - r**2 * (1 - r)**2)
                expected = scales * gamma * float(2 * PI**4 * total / 3)
                diagonal = scales * gamma * float(PI**4 / 45)

            matrix = gram_matrix(x, kernel, component="remainder")
            for mode, divisor in (("none", 1.), ("empty", scales), ("one_iid", diagonal)):
                with self.subTest(dtype=dtype, mode=mode):
                    # Four parameter combinations leave room for 2x2 blocks.
                    actual = squared_discrepancy(x, kernel, w, normalization=mode, memory_budget_mib=0.004)
                    np.testing.assert_allclose(actual, expected / divisor, rtol=5e-14, atol=0)
                    np.testing.assert_allclose(actual, (w @ matrix @ w) / divisor, rtol=5e-14, atol=0)

    def test_partial_blocks_cover_each_ordered_pair_once(self):
        x = np.random.default_rng(7).random((7, 2))
        weights = np.arange(1, 8) / 28
        kernel = KernelShiftInvar(d=2, alpha=1)
        matrix = kernel.kernel_minus_constant(x[:, None, :], x[None, :, :])
        with patch.object(kernel, "kernel_minus_constant", wraps=kernel.kernel_minus_constant) as evaluate:
            actual = squared_discrepancy(x, kernel, weights, memory_budget_mib=0.002)

        # Three blocks per axis, with a final single point on each edge.
        blocks = [x[i:i + 3] for i in range(0, len(x), 3)]
        self.assertEqual(evaluate.call_count, 9)
        for i, rows in enumerate(blocks):
            for j, columns in enumerate(blocks):
                distance, origin = evaluate.call_args_list[i * len(blocks) + j].args
                direct = np.abs(rows[:, None, :] - columns[None, :, :])
                np.testing.assert_array_equal(distance, np.minimum(direct, 1 - direct))
                np.testing.assert_array_equal(origin, np.zeros(2))
        np.testing.assert_allclose(actual, weights @ matrix @ weights, rtol=1e-13, atol=0)

    def test_batched_kernels_weights_and_normalizations(self):
        x = np.random.default_rng(73).random((11, 3))
        scales = np.array([0.75, 2.5])[:, None, None]
        gamma = np.array([0.125, 1e-18])[:, None] / np.arange(1, 4)**3
        lengths = np.array([[0.5, 0.7, 0.9], [0.1, 0.7, 0.2]])
        kernels = (
            KernelShiftInvar(d=3, scale=scales, alpha=1, weights=gamma,
                             tfs_weights=(tf_exp_inv, tf_exp)),
            KernelGaussian(d=3, scale=scales, lengthscales=lengths),
            KernelSquaredExponential(d=3, scale=scales, lengthscales=lengths),
        )
        for kernel in kernels:
            for weights in (None, np.arange(1, 12) / 66):
                for mode in ("none", "empty", "one_iid"):
                    with self.subTest(kernel=type(kernel).__name__, equal=weights is None, mode=mode):
                        dense = squared_discrepancy(x, kernel, weights, normalization=mode)
                        blocked = squared_discrepancy(x, kernel, weights, normalization=mode,
                                                      memory_budget_mib=0.016)
                        self.assertEqual(blocked.shape, (2, 2))
                        np.testing.assert_allclose(blocked, dense, rtol=1e-12, atol=0)

    def test_broadcast_batches_limit_gaussian_blocks(self):
        x = np.random.default_rng(7).random((11, 3)).astype(np.float32)
        kernel = KernelGaussian(
            d=3, scale=np.array([1.0, 2.5])[:, None, None],
            lengthscales=np.array([[0.5], [0.75]]),
        )
        # Four parameter combinations and 16 float64 entries per pair give
        # 512 bytes per pair. This budget fits a 4x4 block, leaving 3 points.
        with patch.object(kernel, "kernel_minus_constant", wraps=kernel.kernel_minus_constant) as pair, \
                patch.object(kernel, "single_integral_minus_constant_01d",
                             wraps=kernel.single_integral_minus_constant_01d) as single, \
                patch.object(kernel, "double_integral_minus_constant_01d",
                             wraps=kernel.double_integral_minus_constant_01d) as double:
            squared_discrepancy(x, kernel, memory_budget_mib=0.016)
        sizes = [4, 4, 3]
        shapes = [(left.shape[0], right.shape[1]) for left, right in
                  (call.args for call in pair.call_args_list)]
        self.assertEqual(shapes, [(i, j) for i in sizes for j in sizes])
        self.assertEqual([len(call.args[0]) for call in single.call_args_list], sizes)
        double.assert_called_once_with()

    def test_one_column_precedes_block_sizing(self):
        x = Lattice(3, seed=7)(32)
        kernel = KernelShiftInvar(d=3, alpha=1)
        with patch.object(kernel, "kernel_minus_constant", wraps=kernel.kernel_minus_constant) as evaluate:
            actual = squared_discrepancy(x, kernel, memory_budget_mib=0.001)
        evaluate.assert_called_once()
        left, right = evaluate.call_args.args
        self.assertEqual((left.shape, right.shape), ((32, 3), (3,)))
        column = gram_matrix(x, kernel, component="remainder")[:, 0]
        self.assertEqual(actual, column.copy().mean())

    def test_budget_validation_and_empty_set(self):
        kernel = KernelGaussian(d=2)
        x = [[0.2, 0.8]]
        for budget in (0, -1, np.inf, np.nan, True, "1", None):
            with self.subTest(budget=budget), self.assertRaisesRegex(ValueError, "memory_budget_mib"):
                squared_discrepancy(x, kernel, memory_budget_mib=budget)
        with self.assertRaisesRegex(MemoryError, "one estimated point pair"):
            squared_discrepancy(x, kernel, memory_budget_mib=1e-6)
        self.assertEqual(squared_discrepancy(np.empty((0, 2)), kernel,
                                             normalization="empty", memory_budget_mib=1e-6), 1.0)

    def test_single_pair_blocks_preserve_signed_roundoff(self):
        kernel = KernelShiftInvar(d=1)
        with patch.object(kernel, "kernel_minus_constant", return_value=np.array([[-1e-18]])) as evaluate:
            result = squared_discrepancy([[0.0], [0.3]], kernel, memory_budget_mib=0.0002)
        self.assertEqual(evaluate.call_count, 4)
        self.assertEqual(result, -1e-18)


if __name__ == "__main__":
    unittest.main()
