import inspect
import re
import sys
import unittest
from unittest.mock import patch

import numpy as np
import numpy.testing as npt

from qmcpy import (
    Kronecker,
    kronecker_vector_search_mobius_transform,
    Lattice,
    lattice_vector_wssd_search,
)
from qmcpy.util import ParameterError

######################################################
# Helper functions
######################################################
def _bern2(x):
    return x * (x - 1) + 1 / 6


def _pkern(x, coord_weights):
    return np.prod(1 + _bern2(x) * coord_weights, axis=-1)


def _direct_disc(points, coord_weights):
    """Evaluate the periodic-kernel definition directly for small prefixes."""
    return np.array(
        [
            _pkern(
                (points[:n, None] - points[None, :n]) % 1, coord_weights
            ).mean()
            - 1
            for n in range(1, len(points) + 1)
        ]
    )


######################################################
# Test class for Lattice and Kronecker methods
######################################################
class TestLatKron(unittest.TestCase):

    def test_lat_disc_wssd(self):
        n, coord_weights = 8, np.array([1.0, 0.25])
        lattice = Lattice(2, randomize=False, order="RADICAL_INVERSE")
        expected = _direct_disc(
            lattice.gen_samples(n=n, warn=False), coord_weights
        )

        for actual in (
            lattice.expected_squared_periodic_discrepancies(n),
            lattice.expected_squared_periodic_discrepancies(
                n, coord_weights=coord_weights, kernel=_bern2
            ),
        ):
            self.assertEqual(actual.shape, (n,))
            self.assertTrue(np.isfinite(actual).all())
            npt.assert_allclose(actual, expected, rtol=0, atol=5e-15)

        npt.assert_allclose(
            lattice.wssd(n), np.arange(1, n + 1) @ expected, rtol=0, atol=5e-14
        )
        sample_weights = np.linspace(0.5, 1.5, n)
        npt.assert_allclose(
            lattice.wssd(
                n, coord_weights=coord_weights, sample_weights=sample_weights
            ),
            sample_weights @ expected,
            rtol=0,
            atol=5e-14,
        )

    def test_lat_vectors(self):
        vectors = np.array([[1, 1], [1, 3]], dtype=np.uint64)
        lattice = Lattice(2, randomize=False, replications=2, generating_vector=vectors, m_max=4)
        points = lattice.gen_samples(8, warn=False)
        expected = np.array([_direct_disc(x[:7], [1.0, 0.25]) for x in points])
        npt.assert_allclose(
            lattice.expected_squared_periodic_discrepancies(7), expected, rtol=0, atol=5e-15
        )
        npt.assert_allclose(lattice.wssd(7), expected @ np.arange(1, 8), rtol=0, atol=5e-14)

    def test_lat_valid(self):
        lattice = Lattice(2, randomize=False)
        with self.assertRaisesRegex(ValueError, "coord_weights"):
            lattice.expected_squared_periodic_discrepancies(8, coord_weights=[1.0])
        with self.assertRaisesRegex(ValueError, "coord_weights"):
            lattice.wssd(8, coord_weights=[1.0])
        for bad in (np.ones(7), np.ones(9), np.ones((8, 1)), np.ones((8, 2))):
            with self.subTest(sample_weights_shape=bad.shape), self.assertRaisesRegex(ValueError, "sample_weights"):
                lattice.wssd(8, sample_weights=bad)
        with self.assertRaisesRegex(NotImplementedError, "linear order"):
            Lattice(2, randomize=False, order="LINEAR").expected_squared_periodic_discrepancies(8)
        with self.assertRaisesRegex(ValueError, "n_max must be at least 8"):
            lattice_vector_wssd_search(3, 3)
        with self.assertRaisesRegex(ValueError, "candidate pool"):  # d_max > CBC pool, once an infinite loop
            lattice_vector_wssd_search(8, 3)

    def test_lat_discrepancy_limits(self):
        lattice = Lattice(
            2, randomize=False, generating_vector=np.array([1, 3], dtype=np.uint64), m_max=4
        )
        self.assertEqual(lattice.n_limit, 16)
        self.assertEqual(lattice.expected_squared_periodic_discrepancies(np.int64(16)).shape, (16,))
        self.assertEqual(np.shape(lattice.wssd(16)), ())
        for n in (17, 0, -1, 1.5):
            for method in (lattice.expected_squared_periodic_discrepancies, lattice.wssd):
                with self.subTest(n=n, method=method.__name__):
                    with self.assertRaisesRegex(ParameterError, "n_max.*n_limit"):
                        method(n)

    def test_lat_wssd_kernel(self):
        # wssd must forward a custom kernel through to expected_squared_periodic_discrepancies
        lattice = Lattice(3, randomize=False, order="RADICAL_INVERSE")
        n = 16
        bern4 = lambda x: x**4 - 2 * x**3 + x**2 - 1 / 30
        npt.assert_allclose(
            lattice.wssd(n, kernel=bern4),
            np.arange(1, n + 1) @ lattice.expected_squared_periodic_discrepancies(n, kernel=bern4),
            rtol=0, atol=5e-14,
        )
        self.assertFalse(np.isclose(lattice.wssd(n), lattice.wssd(n, kernel=bern4)))

    def test_lat_search(self):
        with np.errstate(all="raise"):
            before = np.geterr()
            default = lattice_vector_wssd_search(16, 4, None, None)
            self.assertEqual(np.geterr(), before)
        npt.assert_array_equal(default, [1, 5, 3, 7])
        # passing the built-in weights and kernel explicitly must reproduce the default
        npt.assert_array_equal(
            lattice_vector_wssd_search(16, 4, np.array([1.0, 0.25, 1 / 9, 1 / 16]), _bern2),
            default,
        )
        # coord_weights[0] and kernel= must each reach the search (both were once ignored)
        bern6 = lambda x: x**6 - 3 * x**5 + 2.5 * x**4 - 0.5 * x**2 + 1 / 42
        w = np.array([1.0, 0.25, 1 / 9, 1 / 16])
        base = lattice_vector_wssd_search(64, 4, w)
        self.assertFalse(np.array_equal(base, lattice_vector_wssd_search(64, 4, np.array([1e-6, 0.25, 1 / 9, 1 / 16]))))
        self.assertFalse(np.array_equal(base, lattice_vector_wssd_search(64, 4, w, bern6)))
        # selection is deterministic and yields a valid generating vector
        v = lattice_vector_wssd_search(2**6, 5, kernel=bern6)
        npt.assert_array_equal(v, lattice_vector_wssd_search(2**6, 5, kernel=bern6))
        self.assertEqual(v[0], 1)
        self.assertEqual(len(np.unique(v)), 5)
        self.assertTrue(np.all((v % 2 == 1) & (0 < v) & (v < 2**6)))

    def test_import_conventions(self):
        mod = lambda name: inspect.getsource(sys.modules["qmcpy.discrete_distribution." + name])
        # importing qmcpy must not need optional sympy: no top-level `import sympy`
        self.assertIsNone(re.search(r"(?m)^(import sympy|from sympy)\b", mod("kronecker.kronecker_search_methods")))
        # the discrepancy code must not use np.vecmat (a NumPy >= 2.2 only API)
        self.assertNotIn("np.vecmat", mod("lattice.lattice"))

    def test_kron_disc_wssd(self):
        n = 8
        kronecker = Kronecker(
            2, generating_vector="SUZUKI", randomize="SHIFT", shift=[0.1, 0.2]
        )
        points = (np.arange(n)[:, None] * kronecker.gen_vec[0]) % 1
        sample_weights = np.arange(1, n + 1)
        expected = _direct_disc(points, np.ones(2))
        default_expected = expected
        actual = kronecker.periodic_discrepancy(n) ** 2
        self.assertEqual(actual.shape, (n,))
        npt.assert_allclose(actual, expected, rtol=0, atol=5e-15)
        npt.assert_allclose(
            kronecker.wssd_discrepancy(n, sample_weights),
            sample_weights @ expected,
            rtol=0,
            atol=5e-14,
        )

        coord_weights, kernel = np.array([1.0, 0.25]), (_pkern, 1)
        expected = _direct_disc(points, coord_weights)
        for actual in (
            kronecker._square_periodic_discrepancies(n, kernel, coord_weights),
            kronecker.periodic_discrepancy(
                n, k_tilde=kernel, gamma=coord_weights
            )
            ** 2,
        ):
            self.assertEqual(actual.shape, (n,))
            npt.assert_allclose(actual, expected, rtol=0, atol=5e-15)
        npt.assert_allclose(
            kronecker.wssd_discrepancy(
                n, sample_weights=sample_weights, k_tilde=kernel, gamma=coord_weights
            ),
            sample_weights @ expected,
            rtol=0,
            atol=5e-14,
        )

        explicit = Kronecker(
            2, replications=1, generating_vector="SUZUKI",
            randomize="SHIFT", shift=[0.1, 0.2]
        )
        self.assertEqual(explicit.periodic_discrepancy(n).shape, (1, n))
        self.assertEqual(explicit.wssd_discrepancy(n, sample_weights).shape, (1,))
        npt.assert_allclose(explicit.periodic_discrepancy(n) ** 2, default_expected[None], rtol=0, atol=5e-15)

    def test_kron_weights(self):
        k = Kronecker(2, randomize=False, seed=7)
        w = np.arange(1, 8)
        expected = k.wssd_discrepancy(7, sample_weights=w)
        with self.assertWarnsRegex(DeprecationWarning, "sample_weights"):
            npt.assert_equal(k.wssd_discrepancy(7, weights=w), expected)
        with self.assertRaises(TypeError):
            k.wssd_discrepancy(7, sample_weights=w, weights=w)
        with self.assertRaises(TypeError):
            k.wssd_discrepancy(7)

    def test_kron_kernel(self):
        def kernel(x, gamma):
            return np.prod(1 + gamma * _bern2(x), axis=1)

        k = Kronecker(2, generating_vector=np.array([0.25, 0.5]), randomize=False, seed=7)
        gamma = np.array([1.0, 0.5])
        kw = dict(k_tilde=(kernel, 1), gamma=gamma)
        for n in (2, 7):
            with self.subTest(n=n):
                w = np.arange(1, n + 1)
                expected = _direct_disc(k(n), gamma)
                with self.assertWarnsRegex(DeprecationWarning, "sample_weights"):
                    score = k.wssd_discrepancy(n, weights=w, **kw)
                npt.assert_allclose(score, w @ expected, rtol=0, atol=5e-14)
                npt.assert_equal(score, k.wssd_discrepancy(n, sample_weights=w, **kw))
                npt.assert_allclose(k.periodic_discrepancy(n, **kw)**2, expected, rtol=0, atol=5e-15)

    def test_kron_vectors(self):
        vectors = np.array([[0.25, 0.5], [0.375, 0.625]])
        k = Kronecker(2, generating_vector=vectors, replications=2, randomize=False, seed=7)
        for n in (1, 7):
            expected = np.array([_direct_disc(x, np.ones(2)) for x in k.gen_samples(n)])
            w = np.arange(1, n + 1)
            npt.assert_allclose(k.periodic_discrepancy(n)**2, expected, rtol=0, atol=5e-15)
            npt.assert_allclose(k.wssd_discrepancy(n, w), expected @ w, rtol=0, atol=5e-14)

    def test_cbc_mt_fallback(self):
        kronecker = Kronecker(3, generating_vector="CBC_MT", randomize=False)
        self.assertEqual(kronecker.gen_vec_source, "CBC_MT")
        self.assertEqual(kronecker.gen_vec.shape, (1, 3))
        self.assertTrue(np.isfinite(kronecker.gen_vec).all())

        with self.assertWarnsRegex(RuntimeWarning, "CBC_MT.*dimension <= 100"):
            fallback = Kronecker(101, generating_vector="CBC_MT", randomize=False)
        self.assertEqual(fallback.gen_vec_source, "RICHTMYER")
        self.assertEqual(fallback.gen_vec.shape, (1, 101))

    def test_kron_search(self):
        n = 8
        coord_weights = np.array([1.0, 0.25, 1 / 9])  # == the j^-2 default for d=3
        # coord_weights also accepts a plain list, not only an ndarray
        vector, wssd, discrepancies, coefficients = (
            kronecker_vector_search_mobius_transform(n, 3, 3, coord_weights=list(coord_weights))
        )
        self.assertEqual(vector.shape, (3,))
        self.assertEqual(discrepancies.shape, (n,))
        self.assertEqual(coefficients.shape, (2, 4))
        a, b, c, d = coefficients.T
        x = vector[:-1]
        npt.assert_allclose(vector[1:], ((a * x + b) / (c * x + d)) % 1)
        self.assertTrue(np.isfinite(vector).all())
        self.assertTrue(np.isfinite(discrepancies).all())
        self.assertTrue(np.all((0 <= vector) & (vector < 1)))
        self.assertGreater(wssd, 0)
        npt.assert_allclose(
            wssd, np.arange(1, n + 1) @ discrepancies, rtol=0, atol=5e-14
        )

        points = (np.arange(n)[:, None] * vector) % 1
        npt.assert_allclose(
            discrepancies,
            _direct_disc(points, coord_weights),
            rtol=0,
            atol=5e-15,
        )

        vector, wssd, discrepancies, coefficients = (
            kronecker_vector_search_mobius_transform(
                n_max=n,
                d_max=3,
                searchsize=3,
                kernel=_bern2,
                coord_weights=coord_weights,
                gen_vec_init=1.25,
            )
        )
        self.assertAlmostEqual(vector[0], 0.25, delta=0.25 * 1e-6)
        self.assertEqual(coefficients.shape, (2, 4))
        npt.assert_allclose(
            wssd, np.arange(1, n + 1) @ discrepancies, rtol=0, atol=5e-14
        )

        vector, wssd, discrepancies, coefficients = (
            kronecker_vector_search_mobius_transform(
                n_max=n,
                d_max=3,
                searchsize=3,
                kernel=lambda x: 3 * _bern2(x),
                coord_weights=coord_weights,
                gen_vec_init=1.25,
            )
        )
        self.assertGreater(wssd, 0)

    def test_kron_extra_weights(self):
        weights = np.array([1.0, 0.5, 0.25, 2.0])
        search = kronecker_vector_search_mobius_transform
        expected = search(8, 3, 3, coord_weights=weights[:3])
        for actual, ref in zip(search(8, 3, 3, coord_weights=weights), expected):
            npt.assert_array_equal(actual, ref)

    def test_kron_search_1d(self):
        # d_max == 1 skips the CBC loop; best_wssd was once left unbound (UnboundLocalError)
        n = 16
        vector, wssd, discrepancies, coeff = kronecker_vector_search_mobius_transform(n, 1, 3)
        self.assertEqual(vector.shape, (1,))
        self.assertEqual(discrepancies.shape, (n,))
        self.assertEqual(coeff.shape, (0, 4))
        npt.assert_allclose(wssd, np.arange(1, n + 1) @ discrepancies, rtol=0, atol=5e-14)

    def test_kron_search_no_sympy(self):
        # the missing-sympy branch must warn (filterable), not print or call input()
        with patch.dict(sys.modules, {"sympy": None}), self.assertWarnsRegex(UserWarning, "sympy"):
            vector, *_ = kronecker_vector_search_mobius_transform(8, 2, 2)
        self.assertEqual(vector.shape, (2,))
        self.assertTrue(np.isfinite(vector).all())

    def test_kron_search_valid(self):
        cases = [
            ({"n_max": 8, "d_max": 2, "searchsize": 1}, "searchsize"),
            ({"n_max": 1, "d_max": 2, "searchsize": 2}, "n_max must"),
            ({"n_max": 8, "d_max": 0, "searchsize": 2}, "d_max"),
            (
                {
                    "n_max": 8,
                    "d_max": 3,
                    "searchsize": 2,
                    "coord_weights": np.ones(2),
                },
                "coord_weights",
            ),
        ]
        for kwargs, message in cases:
            # xdist serializes subtest metadata; keep NumPy inputs in kwargs only.
            with self.subTest(case=message), self.assertRaisesRegex(ValueError, message):
                kronecker_vector_search_mobius_transform(**kwargs)
