from qmcpy import (
    AbstractTrueMeasure,
    BernoulliCont,
    BrownianMotion,
    CubQMCCLT,
    CustomFun,
    DigitalNetB2,
    Gaussian,
    GeometricBrownianMotion,
    Halton,
    IIDStdUniform,
    ImportanceSampling,
    JohnsonsSU,
    Kumaraswamy,
    Lattice,
    Lebesgue,
    MaternGP,
    SciPyWrapper,
    SimplexUniform,
    StudentT,
    Uniform,
    ZeroInflatedExpUniform,
)
from qmcpy.util import DimensionError, ParameterError, ParameterWarning
from math import ulp
import numpy as np
import re
import scipy.stats
from scipy.sparse import issparse
import unittest
import warnings
from qmcpy.true_measure.uniform_triangle import UniformTriangle, _UniformTriangleAdapter


def dense_covariance(covariance):
    return covariance.toarray() if issparse(covariance) else np.asarray(covariance)


def assert_sample_mean_and_covariance(measure):
    samples = measure.gen_samples(2**15)
    sample_mean = samples.mean(axis=0)
    centered_samples = samples - sample_mean
    sample_covariance = centered_samples.T @ centered_samples / len(samples)

    np.testing.assert_allclose(sample_mean, measure.mean, rtol=0, atol=1e-5)
    np.testing.assert_allclose(
        sample_covariance, dense_covariance(measure.covariance), rtol=0, atol=1e-5
    )


class TestTrueMeasure(unittest.TestCase):
    """General tests for TrueMeasures"""

    def test_range_in_domain(self):
        cases = [
            ("exact equality", [[0, 1]], [[0, 1]], True),
            ("strict finite inclusion", [[0.25, 0.75]], [[0, 1]], True),
            (
                "compatible unbounded interval",
                [[-np.inf, np.inf]],
                [[-np.inf, np.inf]],
                True,
            ),
            ("infinite domain", [[-5, 5]], [[-np.inf, np.inf]], True),
            ("positive half-line", [[1, 3]], [[0, np.inf]], True),
            ("lower-bound failure", [[-0.1, 0.75]], [[0, 1]], False),
            ("upper-bound failure", [[0.25, 1.1]], [[0, 1]], False),
            (
                "multidimensional box",
                [[0.1, 0.8], [0.2, 0.9]],
                [[0, 1], [0, 1]],
                True,
            ),
            (
                "failure in one coordinate",
                [[0.1, 0.8], [0.2, 1.1]],
                [[0, 1], [0, 1]],
                False,
            ),
            (
                "broadcast domain",
                [[0.1, 0.8], [0.2, 0.9]],
                [[0, 1]],
                True,
            ),
            (
                "broadcast transform range",
                [[0.25, 0.75]],
                [[0, 1], [-1, 2]],
                True,
            ),
            (
                "non-broadcastable rows",
                [[0.1, 0.8], [0.2, 0.9]],
                [[0, 1], [0, 1], [0, 1]],
                False,
            ),
        ]

        for name, transform_range, domain, expected in cases:
            with self.subTest(name=name):
                self.assertIs(
                    AbstractTrueMeasure._range_in_domain(transform_range, domain),
                    expected,
                )

    def test_range_in_domain_rejects_invalid_bounds(self):
        invalid_cases = [
            ("one-dimensional range", [0, 1], [[0, 1]]),
            ("three-column range", [[0, 0.5, 1]], [[0, 1]]),
            ("ragged range", [[0, 1], [0, 0.5, 1]], [[0, 1]]),
            ("one-dimensional domain", [[0, 1]], [0, 1]),
            ("three-column domain", [[0, 1]], [[0, 0.5, 1]]),
            (
                "reversed transform range",
                np.array([[0.8, 0.2]]),
                np.array([[0.0, 1.0]]),
            ),
            ("reversed domain", [[0, 1]], [[0.8, 0.2]]),
            (
                "reversed multidimensional transform range",
                [[0.1, 0.8], [0.9, 0.2]],
                [[0, 1], [0, 1]],
            ),
            (
                "reversed multidimensional domain",
                [[0.1, 0.8], [0.2, 0.9]],
                [[0, 1], [0.9, 0.2]],
            ),
            ("empty transform range", np.empty((0, 2)), [[0, 1]]),
            ("empty domain", [[0, 1]], np.empty((0, 2))),
            (
                "string bounds",
                np.array([["a", "z"]]),
                np.array([["a", "z"]]),
            ),
            (
                "object bounds",
                np.array([[0, 1]], dtype=object),
                np.array([[0, 1]], dtype=object),
            ),
            ("complex bounds", [[0 + 0j, 1 + 0j]], [[0 + 0j, 1 + 0j]]),
            ("boolean bounds", [[False, True]], [[False, True]]),
            ("NaN transform range", [[np.nan, 1]], [[0, 1]]),
            ("NaN domain", [[0, 1]], [[np.nan, 1]]),
        ]

        for name, transform_range, domain in invalid_cases:
            with self.subTest(name=name):
                self.assertIs(
                    AbstractTrueMeasure._range_in_domain(transform_range, domain),
                    False,
                )

    def test_strict_range_in_domain_chain(self):
        inner = Uniform(
            DigitalNetB2(1, seed=7), lower_bound=0.25, upper_bound=0.75
        )
        outer = Kumaraswamy(inner)

        self.assertFalse(outer.sub_compatibility_error)
        samples = outer.gen_samples(8)
        self.assertEqual(samples.shape, (8, 1))
        self.assertTrue(np.isfinite(samples).all())

    def test_multidimensional_range_in_domain_chain_broadcasts(self):
        inner = Uniform(
            DigitalNetB2(2, seed=7),
            lower_bound=[0.1, 0.2],
            upper_bound=[0.8, 0.9],
        )
        outer = Kumaraswamy(inner)

        self.assertFalse(outer.sub_compatibility_error)
        samples = outer.gen_samples(8)
        self.assertEqual(samples.shape, (8, 2))
        self.assertTrue(np.isfinite(samples).all())

    def test_recursive_transform_applies_each_layer(self):
        # This records current recursive execution only; it does not assert
        # correctness of nominal range or moment metadata.
        points = np.array([[0.1], [0.25], [0.5], [0.75], [0.9]])

        uniform_inner = Uniform(
            DigitalNetB2(1, seed=7), lower_bound=0.25, upper_bound=0.75
        )
        uniform_outer = Uniform(
            uniform_inner, lower_bound=0.25, upper_bound=0.75
        )

        kumaraswamy_inner = Uniform(
            DigitalNetB2(1, seed=7), lower_bound=0.25, upper_bound=0.75
        )
        kumaraswamy_outer = Kumaraswamy(kumaraswamy_inner)

        gaussian_inner = Uniform(
            DigitalNetB2(1, seed=7), lower_bound=0.25, upper_bound=0.75
        )
        gaussian_outer = Gaussian(gaussian_inner)

        bernoulli_inner = BernoulliCont(DigitalNetB2(1, seed=7), lam=0.9)
        bernoulli_outer = Kumaraswamy(bernoulli_inner, a=2.0, b=2.0)

        cases = [
            ("1(a) Uniform -> Uniform", uniform_inner, uniform_outer),
            (
                "1(b) Uniform -> Kumaraswamy",
                kumaraswamy_inner,
                kumaraswamy_outer,
            ),
            ("1(c) Uniform -> Gaussian", gaussian_inner, gaussian_outer),
            (
                "1(d) BernoulliCont -> Kumaraswamy",
                bernoulli_inner,
                bernoulli_outer,
            ),
        ]

        for name, inner, outer in cases:
            with self.subTest(name=name):
                transformed = outer._jacobian_transform_r(
                    points, return_weights=False
                )
                expected = outer._transform(inner._transform(points))
                np.testing.assert_allclose(transformed, expected)

                if name.startswith("1(a)"):
                    np.testing.assert_allclose(
                        transformed, 0.375 + 0.25 * points
                    )
                if name.startswith("1(d)"):
                    np.testing.assert_array_equal(inner.range, outer.domain)

    def test_effective_range_preserves_local_range_for_supported_chains(self):
        points = np.array([[0.1], [0.25], [0.5], [0.75], [0.9]])
        inner = Uniform(
            DigitalNetB2(1, seed=7), lower_bound=0.25, upper_bound=0.75
        )

        uniform_outer = Uniform(
            inner, lower_bound=0.25, upper_bound=0.75
        )
        np.testing.assert_array_equal(uniform_outer.range, [[0.25, 0.75]])
        np.testing.assert_allclose(
            uniform_outer.effective_range, [[0.375, 0.625]]
        )
        np.testing.assert_allclose(
            uniform_outer._jacobian_transform_r(points, False),
            0.375 + 0.25 * points,
        )

        kumaraswamy_outer = Kumaraswamy(inner, a=2.0, b=3.0)
        np.testing.assert_array_equal(kumaraswamy_outer.range, [[0, 1]])
        expected_kumaraswamy = kumaraswamy_outer._transform(
            np.array([[0.25], [0.75]])
        ).T
        np.testing.assert_allclose(
            kumaraswamy_outer.effective_range, expected_kumaraswamy
        )

        gaussian_outer = Gaussian(inner)
        np.testing.assert_array_equal(
            gaussian_outer.range, [[-np.inf, np.inf]]
        )
        np.testing.assert_allclose(
            gaussian_outer.effective_range,
            [scipy.stats.norm.ppf([0.25, 0.75])],
        )
        self.assertFalse(gaussian_outer.effective_range.flags.writeable)
        with self.assertRaises(ValueError):
            gaussian_outer.effective_range[0, 0] = 0

    def test_effective_range_propagates_through_three_layers(self):
        inner = Uniform(
            DigitalNetB2(1, seed=7), lower_bound=0.25, upper_bound=0.75
        )
        middle = Uniform(inner, lower_bound=0.25, upper_bound=0.75)
        outer = Kumaraswamy(middle, a=2.0, b=3.0)

        expected = outer._transform(np.array([[0.375], [0.625]])).T
        np.testing.assert_allclose(middle.effective_range, [[0.375, 0.625]])
        np.testing.assert_allclose(outer.effective_range, expected)

    def test_effective_range_avoids_false_rejection(self):
        restricted_uniform = Uniform(
            DigitalNetB2(1, seed=7), lower_bound=0.5, upper_bound=0.75
        )
        gaussian = Gaussian(restricted_uniform)
        outer = Kumaraswamy(gaussian)

        np.testing.assert_array_equal(gaussian.range, [[-np.inf, np.inf]])
        np.testing.assert_allclose(
            gaussian.effective_range,
            [[0.0, scipy.stats.norm.ppf(0.75)]],
        )
        self.assertFalse(outer.sub_compatibility_error)
        self.assertTrue(np.isfinite(outer.gen_samples(8)).all())

    def test_unknown_effective_range_is_deferred_and_cannot_be_extended(self):
        restricted_uniform = Uniform(
            DigitalNetB2(2, seed=7), lower_bound=0.25, upper_bound=0.75
        )
        gaussian = Gaussian(
            restricted_uniform,
            covariance=[[1.0, 0.5], [0.5, 1.0]],
        )
        outer = Kumaraswamy(gaussian)

        self.assertIsNone(gaussian.effective_range)
        self.assertTrue(outer.sub_compatibility_error)
        with self.assertRaisesRegex(
            ParameterError,
            "sub-transform effective range cannot be established",
        ):
            outer.gen_samples(8)
        with self.assertRaisesRegex(
            ParameterError,
            "nested sub-transform effective range cannot be established",
        ):
            Kumaraswamy(outer)

    def test_scipy_wrapper_effective_range_is_unknown_in_recursive_chain(self):
        scipy_wrapper = SciPyWrapper(
            DigitalNetB2(2, seed=7),
            [scipy.stats.triang(c=0.1), scipy.stats.uniform()],
        )
        kumaraswamy = Kumaraswamy(scipy_wrapper)

        self.assertIsNone(scipy_wrapper.effective_range)
        self.assertIsNone(kumaraswamy.effective_range)
        with self.assertRaisesRegex(
            ParameterError,
            "sub-transform effective range cannot be established",
        ):
            kumaraswamy.gen_samples(8)
        with self.assertRaisesRegex(
            ParameterError,
            "nested sub-transform effective range cannot be established",
        ):
            Uniform(kumaraswamy)

    def test_effective_range_spawn_recomputes_supported_chain(self):
        measure = Kumaraswamy(
            Uniform(
                DigitalNetB2(1, seed=7),
                lower_bound=0.25,
                upper_bound=0.75,
            ),
            a=2.0,
            b=3.0,
        )

        spawned = measure.spawn(s=2, dimensions=[1, 2])

        np.testing.assert_allclose(
            spawned[0].effective_range, measure.effective_range
        )
        np.testing.assert_allclose(
            spawned[1].effective_range,
            np.tile(measure.effective_range, (2, 1)),
        )

    def test_exact_marginal_effective_ranges(self):
        bernoulli = BernoulliCont(DigitalNetB2(1, seed=7), lam=0.9)
        johnsons_su = JohnsonsSU(DigitalNetB2(1, seed=7))

        np.testing.assert_allclose(bernoulli.effective_range, [[0.0, 1.0]])
        np.testing.assert_array_equal(
            johnsons_su.effective_range, [[-np.inf, np.inf]]
        )

    def test_unrandomized_inverse_cdf_paths_are_finite(self):
        cases = [
            (
                "JohnsonsSU",
                JohnsonsSU(DigitalNetB2(1, randomize="FALSE")),
            ),
            (
                "BrownianMotion BrownianBridge",
                BrownianMotion(
                    DigitalNetB2(2, randomize="FALSE"),
                    decomp_type="BROWNIANBRIDGE",
                ),
            ),
            (
                "SciPyWrapper marginal",
                SciPyWrapper(
                    DigitalNetB2(1, randomize="FALSE"),
                    scipy.stats.norm(),
                ),
            ),
            (
                "SciPyWrapper MVN",
                SciPyWrapper(
                    DigitalNetB2(2, randomize="FALSE"),
                    scipy.stats.multivariate_normal(
                        mean=[0.0, 0.0],
                        cov=[[1.0, 0.5], [0.5, 1.0]],
                    ),
                ),
            ),
            (
                "StudentT",
                StudentT(
                    DigitalNetB2(2, randomize="FALSE"),
                    loc=[0.0, 0.0],
                    shape=[[1.0, 0.25], [0.25, 1.0]],
                    df=5,
                ),
            ),
        ]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ParameterWarning)
            for name, measure in cases:
                with self.subTest(name=name):
                    samples = measure.gen_samples(2)
                    self.assertTrue(np.isfinite(samples).all())

    def test_inverse_cdf_clipping_preserves_interior_values(self):
        endpoints_1d = np.array([[0.0], [1.0]])
        points_1d = np.array([[0.1], [0.25], [0.5], [0.75], [0.9]])

        johnsons_su = JohnsonsSU(DigitalNetB2(1, seed=7))
        self.assertTrue(np.isfinite(johnsons_su._transform(endpoints_1d)).all())
        johnsons_expected = johnsons_su._lam * np.sinh(
            (scipy.stats.norm.ppf(points_1d) - johnsons_su._gamma)
            / johnsons_su._delta
        ) + johnsons_su._xi
        np.testing.assert_allclose(
            johnsons_su._transform(points_1d),
            johnsons_expected,
            rtol=0,
            atol=0,
        )

        scipy_wrapper = SciPyWrapper(DigitalNetB2(1, seed=7), scipy.stats.norm())
        self.assertTrue(np.isfinite(scipy_wrapper._transform(endpoints_1d)).all())
        np.testing.assert_allclose(
            scipy_wrapper._transform(points_1d),
            scipy.stats.norm.ppf(points_1d),
            rtol=0,
            atol=0,
        )

        points_2d = np.array(
            [[0.1, 0.25], [0.25, 0.5], [0.5, 0.75], [0.75, 0.9]]
        )
        brownian_bridge = BrownianMotion(
            DigitalNetB2(2, seed=7),
            decomp_type="BROWNIANBRIDGE",
        )
        endpoints_2d = np.array([[0.0, 0.0], [1.0, 1.0]])
        self.assertTrue(
            np.isfinite(brownian_bridge._transform(endpoints_2d)).all()
        )
        bridge_normals = scipy.stats.norm.ppf(points_2d)
        bridge_expected = (
            brownian_bridge.drift_time_vec_plus_init
            + np.sqrt(brownian_bridge.diffusion)
            * brownian_bridge._bridge_transform(bridge_normals)
        )[..., brownian_bridge._output_order]
        np.testing.assert_allclose(
            brownian_bridge._transform(points_2d),
            bridge_expected,
            rtol=0,
            atol=0,
        )

    def test_out_of_domain_chain_preserves_deferred_errors(self):
        inner = Uniform(
            DigitalNetB2(1, seed=7), lower_bound=-0.1, upper_bound=0.75
        )
        incompatible = Kumaraswamy(inner)

        self.assertTrue(incompatible.sub_compatibility_error)
        with self.assertRaisesRegex(
            ParameterError,
            re.escape(
                "The sub-transform effective range must be contained within the transform domain."
            ),
        ):
            incompatible.gen_samples(8)

        with self.assertRaisesRegex(
            ParameterError,
            re.escape(
                "The nested sub-transform effective range must be contained within its transform domain."
            ),
        ):
            Kumaraswamy(incompatible)

    def test_abstract_methods(self):
        d = 2
        tms = [
            Uniform(DigitalNetB2(d, seed=7)),
            Uniform(DigitalNetB2(d, seed=7), lower_bound=[1, 2], upper_bound=[2, 3]),
            Kumaraswamy(DigitalNetB2(d, seed=7)),
            Kumaraswamy(DigitalNetB2(d, seed=7), a=[2, 4], b=[1, 3]),
            JohnsonsSU(DigitalNetB2(d, seed=7)),
            JohnsonsSU(
                DigitalNetB2(d, seed=7),
                gamma=[1, 2],
                xi=[4, 5],
                delta=[7, 8],
                lam=[10, 11],
            ),
            Gaussian(DigitalNetB2(d, seed=7)),
            Gaussian(
                DigitalNetB2(d, seed=7),
                mean=[1, 2],
                covariance=[[9, 5], [5, 9]],
                decomp_type="Cholesky",
            ),
            Gaussian(Kumaraswamy(Kumaraswamy(DigitalNetB2(d, seed=7)))),
            BrownianMotion(DigitalNetB2(d, seed=7)),
            BrownianMotion(
                DigitalNetB2(d, seed=7), t_final=2, drift=3, decomp_type="Cholesky"
            ),
            BrownianMotion(DigitalNetB2(d, seed=7), decomp_type="BrownianBridge"),
            BernoulliCont(DigitalNetB2(d, seed=7)),
            BernoulliCont(DigitalNetB2(d, seed=7), lam=[0.25, 0.75]),
            SciPyWrapper(
                DigitalNetB2(2, seed=7),
                [scipy.stats.triang(c=0.1), scipy.stats.uniform(loc=1, scale=2)],
            ),
            SciPyWrapper(
                DigitalNetB2(2, seed=7), scipy.stats.triang(c=0.1, loc=1, scale=2)
            ),
        ]
        for tm in tms:
            for _tm in [tm] + tm.spawn(1):
                t = _tm.gen_samples(4)
                self.assertEqual(t.shape, (4, 2))
                self.assertEqual(t.dtype, np.float64)
                x = _tm.discrete_distrib.gen_samples(4)
                xtf, jtf = _tm._jacobian_transform_r(x, return_weights=True)
                self.assertTrue(xtf.shape == (4, d), jtf.shape == (4,))
                w = _tm._weight(x)
                self.assertEqual(w.shape, (4,))
                s = str(_tm)

    def test_spawn(self):
        d = 3
        tms = [
            Uniform(DigitalNetB2(d, seed=7)),
            Lebesgue(Uniform(DigitalNetB2(d, seed=7))),
            Lebesgue(Gaussian(DigitalNetB2(d, seed=7))),
            Kumaraswamy(DigitalNetB2(d, seed=7)),
            JohnsonsSU(DigitalNetB2(d, seed=7)),
            Gaussian(DigitalNetB2(d, seed=7)),
            Gaussian(Kumaraswamy(Kumaraswamy(DigitalNetB2(d, seed=7)))),
            BrownianMotion(DigitalNetB2(d, seed=7)),
            BernoulliCont(DigitalNetB2(d, seed=7)),
            SciPyWrapper(
                DigitalNetB2(2, seed=7), scipy.stats.triang(c=0.1, loc=1, scale=2)
            ),
        ]
        for tm in tms:
            s = 3
            for spawn_dim in [4, [1, 4, 6]]:
                spawns = tm.spawn(s=s, dimensions=spawn_dim)
                self.assertEqual(len(spawns), s)
                self.assertTrue(all(type(spawn) == type(tm) for spawn in spawns))
                self.assertTrue(
                    (np.array([spawn.d for spawn in spawns]) == spawn_dim).all()
                )
                self.assertTrue(
                    (
                        np.array([spawn.transform.d for spawn in spawns]) == spawn_dim
                    ).all()
                )
                self.assertTrue(
                    (
                        np.array([spawn.transform.transform.d for spawn in spawns])
                        == spawn_dim
                    ).all()
                )
                self.assertTrue(
                    (
                        np.array([spawn.discrete_distrib.d for spawn in spawns])
                        == spawn_dim
                    ).all()
                )
                self.assertTrue(
                    (
                        all(
                            spawn.discrete_distrib != tm.discrete_distrib
                            for spawn in spawns
                        )
                    )
                )
                self.assertTrue(
                    all(spawn.transform != tm.transform for spawn in spawns)
                )

    def test_moment_attributes_are_public_and_consistent(self):
        measures = [
            Uniform(
                DigitalNetB2(2, seed=7),
                lower_bound=[-1, 2],
                upper_bound=[3, 8],
            ),
            Kumaraswamy(
                DigitalNetB2(2, seed=7), a=[1, 2], b=[3, 4]
            ),
            Gaussian(
                DigitalNetB2(2, seed=7),
                mean=[1, -1],
                covariance=[[4, 1], [1, 9]],
            ),
            BrownianMotion(
                DigitalNetB2(2, seed=7),
                t_final=2,
                diffusion=3,
            ),
        ]
        moment_parameters = [
            "mean",
            "variance",
            "standard_deviation",
            "covariance",
        ]

        for measure in measures:
            with self.subTest(measure=type(measure).__name__):
                for parameter in moment_parameters:
                    self.assertIn(parameter, measure.parameters)
                    self.assertIn(parameter, str(measure))
                self.assertEqual(measure.mean.shape, (measure.d,))
                self.assertEqual(measure.variance.shape, (measure.d,))
                self.assertEqual(
                    measure.standard_deviation.shape, (measure.d,)
                )
                self.assertEqual(
                    measure.covariance.shape, (measure.d, measure.d)
                )
                np.testing.assert_allclose(
                    measure.standard_deviation**2, measure.variance
                )
                np.testing.assert_allclose(
                    np.diag(dense_covariance(measure.covariance)), measure.variance
                )

    def test_moment_attributes_are_read_only(self):
        measures = [
            Uniform(DigitalNetB2(2, seed=7)),
            Kumaraswamy(DigitalNetB2(2, seed=7)),
            Gaussian(DigitalNetB2(2, seed=7), covariance=np.eye(2)),
            BrownianMotion(DigitalNetB2(2, seed=7)),
        ]

        for measure in measures:
            with self.subTest(measure=type(measure).__name__):
                for parameter in (
                    "mean",
                    "variance",
                    "standard_deviation",
                    "covariance",
                ):
                    value = getattr(measure, parameter)
                    if issparse(value):
                        # Diagonal covariances are stored sparsely; their
                        # backing data must still be read only.
                        self.assertFalse(value.data.flags.writeable)
                        with self.assertRaises(ValueError):
                            value.data[0] = 9
                    else:
                        self.assertFalse(value.flags.writeable)
                        with self.assertRaises(ValueError):
                            value.flat[0] = 9
                        with self.assertRaises(ValueError):
                            value.setflags(write=True)
                    with self.assertRaises(AttributeError):
                        setattr(measure, parameter, np.zeros_like(value))

    def test_diagonal_covariance_is_sparse(self):
        d = 500
        for measure in (
            Uniform(IIDStdUniform(d, seed=7)),
            Kumaraswamy(IIDStdUniform(d, seed=7)),
        ):
            with self.subTest(measure=type(measure).__name__):
                covariance = measure.covariance
                self.assertTrue(issparse(covariance))
                self.assertEqual(covariance.format, "dia")
                self.assertEqual(covariance.shape, (d, d))
                # Only the diagonal is stored: O(d), not O(d^2).
                self.assertEqual(covariance.data.size, d)
                np.testing.assert_allclose(
                    covariance.diagonal(), measure.variance
                )
                # Off-diagonal entries are exactly zero.
                dense = covariance.toarray()
                np.testing.assert_array_equal(
                    dense - np.diag(np.diag(dense)), np.zeros((d, d))
                )


class TestMatern(unittest.TestCase):
    def test_spawn(self):
        points = np.linspace(0, 1, 3)[:, None]
        matern = MaternGP(
            IIDStdUniform(3, seed=7),
            points=points,
            variance=0.01,
            nugget=0.002,
        )

        direct_spawn = matern._spawn(IIDStdUniform(3, seed=8))
        public_spawn = matern.spawn(1)[0]

        for spawned in (direct_spawn, public_spawn):
            self.assertIsInstance(spawned, MaternGP)
            np.testing.assert_array_equal(spawned.points, points)
            np.testing.assert_allclose(spawned.mean, matern.mean)
            np.testing.assert_allclose(spawned.covariance, matern.covariance)

        with self.assertRaises(DimensionError):
            matern.spawn(1, dimensions=4)

    def test_sklearn_equivalence(self):
        points = np.array([[5, 4], [1, 2], [0, 0]])
        mean = np.full(3, 1.1)

        m2 = MaternGP(
            Lattice(dimension=3, seed=7),
            points,
            length_scale=4,
            nu=2.5,
            variance=0.01,
            mean=mean,
            nugget=1e-6,
        )
        from sklearn import gaussian_process as gp  # checking against scikit's Matern

        kernel2 = gp.kernels.Matern(length_scale=4, nu=2.5)
        cov2 = 0.01 * kernel2.__call__(points) + 1e-6 * np.eye(m2.covariance.shape[-1])
        assert np.allclose(cov2, m2.covariance)


class TestUniform(unittest.TestCase):
    def test_sample_mean_and_covariance(self):
        uniform = Uniform(
            DigitalNetB2(2, seed=7),
            lower_bound=[-2, 1],
            upper_bound=[4, 10],
        )

        assert_sample_mean_and_covariance(uniform)

    def test_upper_bound_must_exceed_lower_bound(self):
        for lower_bound, upper_bound in [([1], [0]), ([1], [1])]:
            with self.subTest(
                lower_bound=lower_bound, upper_bound=upper_bound
            ):
                with self.assertRaisesRegex(
                    ParameterError,
                    "upper bound must be strictly greater than lower bound",
                ):
                    Uniform(
                        IIDStdUniform(1, seed=7),
                        lower_bound=lower_bound,
                        upper_bound=upper_bound,
                    )

    def test_bounds_must_be_finite(self):
        for lower_bound, upper_bound in [
            (np.nan, 1),
            (0, np.nan),
            (-np.inf, 1),
            (0, np.inf),
        ]:
            with self.subTest(
                lower_bound=lower_bound, upper_bound=upper_bound
            ):
                with self.assertRaisesRegex(
                    ParameterError,
                    "upper bound and lower bound must be finite",
                ):
                    Uniform(
                        IIDStdUniform(1, seed=7),
                        lower_bound=lower_bound,
                        upper_bound=upper_bound,
                    )

    def test_moment_attributes_with_scalar_bounds(self):
        uniform = Uniform(
            DigitalNetB2(3, seed=7), lower_bound=-2, upper_bound=4
        )

        np.testing.assert_allclose(uniform.mean, [1.0, 1.0, 1.0])
        np.testing.assert_allclose(uniform.variance, [3.0, 3.0, 3.0])
        np.testing.assert_allclose(
            uniform.standard_deviation, np.sqrt([3.0, 3.0, 3.0])
        )
        np.testing.assert_allclose(
            dense_covariance(uniform.covariance),
            np.diag([3.0, 3.0, 3.0]),
        )

    def test_moment_attributes_with_vector_bounds(self):
        uniform = Uniform(
            DigitalNetB2(2, seed=7),
            lower_bound=[-2, 1],
            upper_bound=[4, 10],
        )

        np.testing.assert_allclose(uniform.mean, [1.0, 5.5])
        np.testing.assert_allclose(uniform.variance, [3.0, 6.75])
        np.testing.assert_allclose(
            uniform.standard_deviation, np.sqrt([3.0, 6.75])
        )
        np.testing.assert_allclose(
            dense_covariance(uniform.covariance),
            np.diag([3.0, 6.75]),
        )

    def test_spawn_recomputes_moment_attributes(self):
        uniform = Uniform(
            DigitalNetB2(2, seed=7), lower_bound=-2, upper_bound=4
        )
        spawn = uniform.spawn(1, dimensions=4)[0]

        np.testing.assert_allclose(spawn.mean, np.full(4, 1.0))
        np.testing.assert_allclose(spawn.variance, np.full(4, 3.0))
        np.testing.assert_allclose(
            spawn.standard_deviation, np.full(4, np.sqrt(3.0))
        )
        np.testing.assert_allclose(dense_covariance(spawn.covariance), 3.0 * np.eye(4))

    def test_weight_is_zero_outside_support(self):
        uniform = Uniform(DigitalNetB2(1, seed=7), 0.25, 0.75)
        points = np.array([[0.1], [0.25], [0.3], [0.5], [0.75], [0.9]])

        np.testing.assert_allclose(
            uniform._weight(points),
            [0.0, 2.0, 2.0, 2.0, 2.0, 0.0],
        )

    def test_weight_support_mask_handles_dimensions_and_batches(self):
        uniform = Uniform(
            DigitalNetB2(2, seed=7),
            lower_bound=[0.0, -1.0],
            upper_bound=[1.0, 1.0],
        )
        points = np.array(
            [
                [[0.0, -1.0], [0.5, 0.0], [1.0, 1.0]],
                [[-0.1, 0.0], [0.5, 1.1], [0.5, 0.0]],
            ]
        )

        weights = uniform._weight(points)

        self.assertEqual(weights.shape, (2, 3))
        np.testing.assert_allclose(weights, [[0.5, 0.5, 0.5], [0.0, 0.0, 0.5]])
        self.assertTrue(np.all(weights >= 0))


class TestKumaraswamy(unittest.TestCase):
    def test_sample_mean_and_covariance(self):
        kumaraswamy = Kumaraswamy(
            DigitalNetB2(2, seed=7), a=[1, 2], b=[3, 4]
        )

        assert_sample_mean_and_covariance(kumaraswamy)

    def test_moment_attributes_with_scalar_parameters(self):
        kumaraswamy = Kumaraswamy(DigitalNetB2(3, seed=7), a=1, b=3)
        expected_mean = np.full(3, 0.25)
        expected_variance = np.full(3, 0.0375)

        np.testing.assert_allclose(kumaraswamy.mean, expected_mean)
        np.testing.assert_allclose(kumaraswamy.variance, expected_variance)
        np.testing.assert_allclose(
            kumaraswamy.standard_deviation, np.sqrt(expected_variance)
        )
        np.testing.assert_allclose(
            dense_covariance(kumaraswamy.covariance), np.diag(expected_variance)
        )

    def test_moment_attributes_with_vector_parameters(self):
        kumaraswamy = Kumaraswamy(
            DigitalNetB2(2, seed=7), a=[1, 2], b=[3, 4]
        )
        expected_mean = np.array([0.25, 128 / 315])
        expected_variance = np.array(
            [0.0375, 0.2 - (128 / 315) ** 2]
        )

        np.testing.assert_allclose(kumaraswamy.mean, expected_mean)
        np.testing.assert_allclose(kumaraswamy.variance, expected_variance)
        np.testing.assert_allclose(
            kumaraswamy.standard_deviation, np.sqrt(expected_variance)
        )
        np.testing.assert_allclose(
            dense_covariance(kumaraswamy.covariance), np.diag(expected_variance)
        )

    def test_uniform_special_case(self):
        kumaraswamy = Kumaraswamy(
            DigitalNetB2(2, seed=7), a=1, b=1
        )
        expected_variance = np.full(2, 1 / 12)

        np.testing.assert_allclose(kumaraswamy.mean, np.full(2, 0.5))
        np.testing.assert_allclose(kumaraswamy.variance, expected_variance)
        np.testing.assert_allclose(
            kumaraswamy.standard_deviation, np.sqrt(expected_variance)
        )
        np.testing.assert_allclose(
            dense_covariance(kumaraswamy.covariance), np.diag(expected_variance)
        )

    def test_weight_is_zero_outside_support(self):
        kumaraswamy = Kumaraswamy(DigitalNetB2(1, seed=7), a=2, b=2)
        points = np.array([[-0.5], [0.0], [0.5], [1.0], [1.5]])

        weights = kumaraswamy._weight(points)

        np.testing.assert_allclose(weights, [0.0, 0.0, 1.5, 0.0, 0.0])
        self.assertTrue(np.all(weights >= 0))

        singular_boundaries = Kumaraswamy(
            DigitalNetB2(1, seed=7), a=0.5, b=0.5
        )._weight(np.array([[0.0], [1.0]]))
        self.assertTrue(np.isposinf(singular_boundaries).all())

    def test_weight_support_mask_handles_dimensions_and_batches(self):
        kumaraswamy = Kumaraswamy(DigitalNetB2(2, seed=7), a=2, b=2)
        points = np.array(
            [
                [[0.5, 0.5], [0.25, 0.75]],
                [[-0.1, 0.5], [0.5, 1.1]],
            ]
        )

        weights = kumaraswamy._weight(points)

        self.assertEqual(weights.shape, (2, 2))
        np.testing.assert_allclose(weights[0], [2.25, 1.23046875])
        np.testing.assert_allclose(weights[1], [0.0, 0.0])
        self.assertTrue(np.all(weights >= 0))

    def test_spawn_recomputes_moment_attributes(self):
        kumaraswamy = Kumaraswamy(
            DigitalNetB2(2, seed=7), a=1, b=3
        )
        spawn = kumaraswamy.spawn(1, dimensions=4)[0]
        expected_variance = np.full(4, 0.0375)

        np.testing.assert_allclose(spawn.mean, np.full(4, 0.25))
        np.testing.assert_allclose(spawn.variance, expected_variance)
        np.testing.assert_allclose(
            spawn.standard_deviation, np.sqrt(expected_variance)
        )
        np.testing.assert_allclose(
            dense_covariance(spawn.covariance), np.diag(expected_variance)
        )

    def test_variance_shape(self):
        # Univariate (d==1) measures return scalar moments; multivariate
        # measures return length-d arrays.
        for d, a, b in [(1, 2, 3), (2, [1, 2], [3, 4]), (4, 3, 5)]:
            with self.subTest(d=d):
                kumaraswamy = Kumaraswamy(DigitalNetB2(d, seed=7), a=a, b=b)
                variance = kumaraswamy.variance

                if d == 1:
                    self.assertIsInstance(variance, float)
                    self.assertEqual(np.ndim(variance), 0)
                else:
                    self.assertEqual(variance.shape, (d,))
                    self.assertEqual(variance.ndim, 1)
                self.assertTrue(np.all(variance > 0))

    def test_covariance_is_d_by_d_matrix(self):
        for d, a, b in [(1, 2, 3), (2, [1, 2], [3, 4]), (4, 3, 5)]:
            with self.subTest(d=d):
                kumaraswamy = Kumaraswamy(DigitalNetB2(d, seed=7), a=a, b=b)
                covariance = kumaraswamy.covariance

                self.assertEqual(covariance.shape, (d, d))
                self.assertEqual(covariance.ndim, 2)
                # Independent marginals: covariance is diagonal with the
                # per-dimension variances on the diagonal. It is stored sparsely.
                dense = dense_covariance(covariance)
                np.testing.assert_allclose(
                    np.diag(dense), kumaraswamy.variance
                )
                np.testing.assert_allclose(
                    dense, np.diag(np.diag(dense))
                )

    def test_variance_matches_closed_form(self):
        # Kumaraswamy raw moments: M_n = b * B(1 + n/a, b), so
        # variance = M_2 - M_1**2. Compare the quadrature-based variance
        # against this closed form evaluated with scipy's beta function.
        from scipy.special import beta as beta_function

        a = np.array([0.01, 1.0, 2.0, 3.5])
        b = np.array([1, 3.0, 4.0, 1.5])
        kumaraswamy = Kumaraswamy(DigitalNetB2(4, seed=7), a=a, b=b)

        m1 = b * beta_function(1 + 1 / a, b)
        m2 = b * beta_function(1 + 2 / a, b)
        expected_variance = m2 - m1**2

        np.testing.assert_allclose(
            kumaraswamy.variance, expected_variance, rtol=1e-10
        )


class TestZeroInflatedExpUniform(unittest.TestCase):
    """Moment tests for the (1D) zero-inflated exponential true measure.

    The distribution has probability mass ``p_zero`` at 0 and, otherwise,
    an exponential with rate ``lam``. Its closed-form moments are
    ``mean = (1 - p) / lam`` and ``variance = (1 - p**2) / lam**2``.
    """

    @staticmethod
    def _closed_form(p_zero, lam):
        mean = (1.0 - p_zero) / lam
        variance = (1.0 - p_zero**2) / lam**2
        return mean, variance

    def test_moment_attributes_match_closed_form(self):
        for p_zero, lam in [(0.4, 1.5), (0.1, 0.5), (0.75, 3.0)]:
            with self.subTest(p_zero=p_zero, lam=lam):
                tm = ZeroInflatedExpUniform(
                    DigitalNetB2(1, seed=7), p_zero=p_zero, lam=lam
                )
                mean, variance = self._closed_form(p_zero, lam)

                np.testing.assert_allclose(tm.mean, [mean])
                np.testing.assert_allclose(tm.variance, [variance])
                np.testing.assert_allclose(
                    tm.standard_deviation, [np.sqrt(variance)]
                )

    def test_moment_attributes_are_scalars(self):
        tm = ZeroInflatedExpUniform(
            DigitalNetB2(1, seed=7), p_zero=0.4, lam=1.5
        )
        self.assertEqual(tm.d, 1)
        # Univariate measures return scalar (0-d) moments rather than length-1 arrays.
        for value in (tm.mean, tm.variance, tm.standard_deviation):
            self.assertIsInstance(value, float)
            self.assertEqual(np.ndim(value), 0)
        np.testing.assert_allclose(
            tm.standard_deviation**2, tm.variance
        )

    def test_covariance_is_not_exposed(self):
        # Covariance is intentionally omitted for this 1D measure: it would
        # be a 1x1 matrix equal to the variance, so it adds no information.
        tm = ZeroInflatedExpUniform(
            DigitalNetB2(1, seed=7), p_zero=0.4, lam=1.5
        )
        self.assertNotIn("covariance", tm.parameters)
        self.assertNotIn("covariance", str(tm))
        self.assertFalse(hasattr(tm, "covariance"))
        with self.assertRaises(AttributeError):
            tm.covariance

    def test_moment_parameters_are_public_and_in_repr(self):
        tm = ZeroInflatedExpUniform(
            DigitalNetB2(1, seed=7), p_zero=0.4, lam=1.5
        )
        for parameter in (
            "mean",
            "variance",
            "standard_deviation",
        ):
            self.assertIn(parameter, tm.parameters)
            self.assertIn(parameter, str(tm))

    def test_moment_attributes_are_read_only(self):
        tm = ZeroInflatedExpUniform(
            DigitalNetB2(1, seed=7), p_zero=0.4, lam=1.5
        )
        for parameter in (
            "mean",
            "variance",
            "standard_deviation",
        ):
            with self.subTest(parameter=parameter):
                value = getattr(tm, parameter)
                # Univariate moments are returned as immutable Python floats,
                # and the attribute has no setter.
                self.assertIsInstance(value, float)
                with self.assertRaises(AttributeError):
                    setattr(tm, parameter, 0.0)

    def test_sample_mean_and_variance(self):
        tm = ZeroInflatedExpUniform(
            DigitalNetB2(1, seed=7), p_zero=0.4, lam=1.5
        )
        samples = tm.gen_samples(2**18)
        sample_mean = samples.mean(axis=0)
        sample_variance = samples.var(axis=0)

        np.testing.assert_allclose(
            sample_mean, tm.mean, rtol=0, atol=1e-4
        )
        np.testing.assert_allclose(
            sample_variance, tm.variance, rtol=0, atol=1e-3
        )

    def test_spawn_preserves_type_and_moments(self):
        tm = ZeroInflatedExpUniform(
            DigitalNetB2(1, seed=7), p_zero=0.4, lam=1.5
        )
        spawn = tm.spawn(1)[0]

        self.assertIsInstance(spawn, ZeroInflatedExpUniform)
        np.testing.assert_allclose(spawn.mean, tm.mean)
        np.testing.assert_allclose(spawn.variance, tm.variance)
        np.testing.assert_allclose(
            spawn.standard_deviation, tm.standard_deviation
        )
        self.assertFalse(hasattr(spawn, "covariance"))

    def test_deprecated_2d_omits_moments(self):
        # The deprecated 2D y_split construction does not define moments.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            tm = ZeroInflatedExpUniform(
                DigitalNetB2(2, seed=7),
                p_zero=0.4,
                lam=1.5,
                y_split=0.5,
            )
        for parameter in (
            "mean",
            "variance",
            "standard_deviation",
            "covariance",
        ):
            self.assertNotIn(parameter, tm.parameters)


class TestBernoulliCont(unittest.TestCase):
    def test_weight_is_zero_outside_support(self):
        lam = 0.9
        bernoulli = BernoulliCont(DigitalNetB2(1, seed=7), lam=lam)
        points = np.array([[-0.1], [0.0], [0.5], [1.0], [1.1]])

        weights = bernoulli._weight(points)
        normalizer = 2 * np.arctanh(1 - 2 * lam) / (1 - 2 * lam)
        expected_in_support = (
            normalizer
            * lam ** points[1:4, 0]
            * (1 - lam) ** (1 - points[1:4, 0])
        )

        np.testing.assert_allclose(weights[[0, 4]], 0.0)
        np.testing.assert_allclose(weights[1:4], expected_in_support)
        self.assertTrue(np.all(weights >= 0))

    def test_weight_support_mask_handles_dimensions_and_batches(self):
        bernoulli = BernoulliCont(
            DigitalNetB2(2, seed=7),
            lam=[0.9, 0.8],
        )
        points = np.array(
            [
                [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]],
                [[-0.1, 0.5], [0.5, 1.1], [0.25, 0.75]],
            ]
        )

        weights = bernoulli._weight(points)

        self.assertEqual(weights.shape, (2, 3))
        self.assertTrue(np.all(weights[0] > 0))
        np.testing.assert_allclose(weights[1, :2], 0.0)
        self.assertGreater(weights[1, 2], 0.0)
        self.assertTrue(np.all(weights >= 0))


class TestUniformTriangle(unittest.TestCase):
    """Tests for UniformTriangle and _UniformTriangleAdapter."""

    def test_basic_usage_and_dim_error(self):
        tm = UniformTriangle(sampler=DigitalNetB2(2, seed=7))
        x = tm(8)
        self.assertEqual(x.shape, (8, 2))
        self.assertTrue(np.all(x[:, 1] <= x[:, 0]))

        with self.assertRaises(DimensionError):
            tm._joint.transform(np.ones((4, 3)))

    def test_adapter_transform(self):
        adapter = _UniformTriangleAdapter()
        u = np.array([[0.25, 0.5], [0.64, 0.75], [0.01, 0.9]])
        x = adapter.transform(u)
        self.assertEqual(x.shape, (3, 2))
        # y = u2 * sqrt(u1) <= sqrt(u1) = x  always since u2 in [0,1]
        self.assertTrue(np.all(x[:, 1] <= x[:, 0] + 1e-12))

    def test_adapter_transform_dim_error(self):
        adapter = _UniformTriangleAdapter()
        # Wrong last dimension (3 instead of 2)
        self.assertRaises(DimensionError, adapter.transform, np.ones((4, 3)))

    def test_adapter_logpdf_inside(self):
        adapter = _UniformTriangleAdapter()
        # Points inside the triangle (y <= x, x in [0,1])
        x = np.array([[0.5, 0.3], [0.8, 0.0], [1.0, 0.5]])
        lp = adapter.logpdf(x)
        self.assertEqual(lp.shape, (3,))
        self.assertTrue(np.all(np.isfinite(lp)))

    def test_adapter_logpdf_outside(self):
        adapter = _UniformTriangleAdapter()
        # Points outside the triangle (y > x)
        x = np.array([[0.3, 0.5]])
        lp = adapter.logpdf(x)
        self.assertEqual(lp[0], -np.inf)

    def test_adapter_logpdf_dim_error(self):
        adapter = _UniformTriangleAdapter()
        self.assertRaises(DimensionError, adapter.logpdf, np.ones((4, 3)))

    def test_adapter_logpdf_batched(self):
        adapter = _UniformTriangleAdapter()
        u = np.random.default_rng(42).uniform(size=(5, 2))
        x = adapter.transform(u)
        lp = adapter.logpdf(x)
        self.assertEqual(lp.shape, (5,))


class TestSimplexTransforms(unittest.TestCase):
    """Unit tests for the direct SimplexUniform transforms."""

    def test_drop_examples_1d_to_4d(self):
        examples = {
            1: (np.array([0.3]), np.array([[0.3]])),
            2: (np.array([[0.3, 0.7], [0.8, 0.4]]), np.array([[0.3, 0.7]])),
            3: (np.array([[0.1, 0.4, 0.9], [0.6, 0.2, 0.8]]), np.array([[0.1, 0.4, 0.9]])),
            4: (np.array([[0.1, 0.2, 0.3, 0.4], [0.2, 0.1, 0.3, 0.4]]), np.array([[0.1, 0.2, 0.3, 0.4]])),
        }
        for dim, (points, expected) in examples.items():
            with self.subTest(dimension=dim):
                result = SimplexUniform.drop(points)
                np.testing.assert_allclose(result, expected)

    def test_sort_examples_1d_to_4d(self):
        examples = {
            1: (np.array([0.8]), np.array([[0.8]])),
            2: (np.array([[0.8, 0.4], [0.3, 0.7]]), np.array([[0.4, 0.8], [0.3, 0.7]])),
            3: (np.array([[0.7, 0.2, 0.9], [0.6, 0.2, 0.8]]), np.array([[0.2, 0.7, 0.9], [0.2, 0.6, 0.8]])),
            4: (np.array([[0.9, 0.1, 0.4, 0.2], [0.2, 0.1, 0.3, 0.4]]), np.array([[0.1, 0.2, 0.4, 0.9], [ 0.1, 0.2, 0.3, 0.4]])),
        }
        for dim, (points, expected) in examples.items():
            with self.subTest(dimension=dim):
                result = SimplexUniform.sort(points)
                np.testing.assert_allclose(result, expected)

    def test_root_examples_1d_to_4d(self):
        examples = {
            1: (np.array([0.8]), np.array([[0.8]])),
            2: (np.array([[0.8, 0.4], [0.3, 0.7]]),
                np.array([[0.50596443, 0.63245553], [0.25099801, 0.83666003]])),
            3: (np.array([[0.7, 0.2, 0.9], [0.6, 0.2, 0.8]]),
                np.array([[0.30224599, 0.43177998, 0.96548938], [0.2490938, 0.41515633, 0.92831777]])),
            4: (np.array([[0.9, 0.1, 0.4, 0.2], [0.2, 0.1, 0.3, 0.4]]),
                np.array([[0.14023401, 0.15581556, 0.49273207, 0.6687403], [0.03367069, 0.16835347, 0.53238043, 0.79527073]])),
        }
        for dim, (points, expected) in examples.items():
            with self.subTest(dimension=dim):
                result = SimplexUniform.root(points)
                np.testing.assert_allclose(result, expected, atol=1e-8)
        # Pillards & Cools (2005), Sec. 2.5, and Pillards (2006), Sec. 4.3.5.
        np.testing.assert_allclose(SimplexUniform.root(np.array([0.5, 0.01])), [[0.05, 0.1]])
        np.testing.assert_allclose(SimplexUniform.root(np.array([0.5, 0.99])), [[0.497494, 0.994987]], atol=1e-6)

    def test_mirror_examples_1d_to_4d(self):
        examples = {
            1: (np.array([0.8]), np.array([[0.8]])),
            2: (np.array([[0.8, 0.4], [0.3, 0.7]]), np.array([[0.2, 0.6], [0.3, 0.7]])),
            3: (np.array([[0.7, 0.2, 0.9], [0.6, 0.2, 0.8]]), np.array([[0.2, 0.7, 0.9], [0.2, 0.6, 0.8]])),
        }
        for dim, (points, expected) in examples.items():
            with self.subTest(dimension=dim):
                result = SimplexUniform.mirror(points)
                np.testing.assert_allclose(result, expected)
        with self.subTest(dimension=4), self.assertRaises(NotImplementedError):
            SimplexUniform.mirror(np.array([[0.9, 0.1, 0.4, 0.2]]))

    def test_origami_examples_1d_to_4d(self):
        examples = {
            1: (np.array([0.8]), np.array([[0.8]])),
            2: (np.array([[0.8, 0.4], [0.3, 0.7]]), np.array([[0.4, 0.8], [0.2, 0.8]])),
            3: (np.array([[0.7, 0.2, 0.9], [0.6, 0.2, 0.8]]), np.array([[0.2, 0.7, 0.9], [0.2, 0.6, 0.8]])),
            4: (np.array([[0.9, 0.1, 0.4, 0.2], [0.2, 0.1, 0.3, 0.4]]), np.array([[0.2, 0.4, 0.4, 0.6], [0.1, 0.2, 0.3, 0.4]])),
        }
        for dim, (points, expected) in examples.items():
            with self.subTest(dimension=dim):
                result = SimplexUniform.origami(points, base=2, depth=1)
                np.testing.assert_allclose(result, expected)
        # depth=0 has no coarser scale above the base grid, i.e. plain Sort.
        np.testing.assert_allclose(
            SimplexUniform.origami(points, base=2, depth=0), SimplexUniform.sort(points)
        )

    def test_shift_examples_1d_to_4d(self):
        # This locks in Pillards's 2006 generalized I^d -> K_d -> T_d map.
        # In particular, the original 2005 two-dimensional Shift would map
        # (0.8, 0.4) to (0.5, 0.7), rather than (0.6, 0.8) below.
        examples = {
            1: (np.array([0.8]), np.array([[0.8]])),
            2: (np.array([[0.8, 0.4], [0.3, 0.7]]), np.array([[0.6, 0.8], [0.15, 0.7]])),
            3: (np.array([[0.7, 0.2, 0.9], [0.6, 0.2, 0.8]]),
                np.array([[0.31666667, 0.38333333, 0.9], [0.26666667, 0.33333333, 0.8]])),
            4: (np.array([[0.9, 0.1, 0.4, 0.2], [0.2, 0.1, 0.3, 0.4]]),
                np.array([[0.65833333, 0.68333333, 0.84166667, 0.9], [0.05833333, 0.08333333, 0.19166667, 0.4]])),
        }
        for dim, (points, expected) in examples.items():
            with self.subTest(dimension=dim):
                result = SimplexUniform.shift(points)
                np.testing.assert_allclose(result, expected, atol=1e-8)

    def test_transforms_stay_in_simplex(self):
        # Broader than the fixed 1D-4D examples above: random points across more
        # dimensions should always come out ascending and within [0, 1).
        rng = np.random.default_rng(0)
        for dim in range(1, 6):
            points = rng.random((50, dim))
            for name, kwargs in [("root", {}), ("shift", {}), ("origami", {"base": 3, "depth": 2})]:
                with self.subTest(dimension=dim, transform=name):
                    result = getattr(SimplexUniform, name)(points, **kwargs)
                    self.assertTrue(np.all((result >= 0) & (result < 1)))
                    self.assertTrue(np.all(result[:, :-1] <= result[:, 1:] + 1e-12))
            if dim <= 3:
                with self.subTest(dimension=dim, transform="mirror"):
                    result = SimplexUniform.mirror(points)
                    self.assertTrue(np.all((result >= 0) & (result < 1)))
                    self.assertTrue(np.all(result[:, :-1] <= result[:, 1:] + 1e-12))

    def test_replicated_points_use_last_axis(self):
        points = DigitalNetB2(3, seed=7, replications=2).gen_samples(4)
        for name, kwargs in [
            ("sort", {}),
            ("root", {}),
            ("mirror", {}),
            ("origami", {"base": 2, "depth": 1}),
            ("shift", {}),
        ]:
            with self.subTest(transform=name):
                result = getattr(SimplexUniform, name)(points, **kwargs)
                self.assertEqual(result.shape, points.shape)
                self.assertTrue(
                    np.all(result[..., :-1] <= result[..., 1:] + 1e-12)
                )

        mask = np.all(points[..., :-1] <= points[..., 1:], axis=-1)
        expected = points.reshape(-1, 3)[mask.reshape(-1)]
        np.testing.assert_allclose(SimplexUniform.drop(points), expected)

    def test_input_and_domain_validation(self):
        for case, points in (
            ("scalar", np.array(0.5)),
            ("empty final axis", np.empty((2, 0))),
            ("nonnumeric value", np.array([["x", "y"]])),
            ("outside unit cube", np.array([[1.1, 0.2]])),
            ("nonfinite value", np.array([[np.nan, 0.2]])),
            ("complex value", np.array([[0.1 + 0.2j, 0.2]])),
            ("complex dtype with real values", np.array([[0.1, 0.2]], dtype=complex)),
        ):
            with self.subTest(case=case), self.assertRaises(ParameterError):
                SimplexUniform.root(points)
        with self.assertRaises(ParameterError):
            SimplexUniform.origami(np.array([[0.1, 0.2]]), base=1)
        with self.assertRaises(ParameterError):
            SimplexUniform.origami(np.array([[0.1, 0.2]]), depth=-1)

    def test_uniform_simplex_moments(self):
        rng = np.random.default_rng(0)
        n, dim = 2**16, 4
        points = rng.random((n, dim))
        expected = np.arange(1, dim + 1) / (dim + 1)
        variances = (
            np.arange(1, dim + 1)
            * np.arange(dim, 0, -1)
            / ((dim + 1) ** 2 * (dim + 2))
        )
        for name in ("sort", "root", "shift", "origami"):
            with self.subTest(transform=name):
                result = getattr(SimplexUniform, name)(points)
                z_scores = np.abs(result.mean(axis=0) - expected) / np.sqrt(
                    variances / n
                )
                self.assertLess(np.max(z_scores), 4)


class TestSimplexUniform(unittest.TestCase):
    """Tests for SimplexUniform."""

    def test_basic_usage(self):
        tm = SimplexUniform(DigitalNetB2(4, seed=7))
        x = tm(8)
        self.assertEqual(x.shape, (8, 4))
        self.assertTrue(np.all(x >= -1e-12))
        self.assertTrue(np.all(x.sum(axis=-1) <= 1 + 1e-12))

    def test_effective_range_supports_composition(self):
        simplex = SimplexUniform(DigitalNetB2(3, seed=7))
        np.testing.assert_array_equal(
            simplex.effective_range, np.tile([0.0, 1.0], (3, 1))
        )
        composed = Uniform(simplex, lower_bound=0.25, upper_bound=0.75)
        samples = composed(8)
        self.assertTrue(np.all((samples >= 0.25) & (samples <= 0.75)))

        restricted = SimplexUniform(
            Uniform(DigitalNetB2(3, seed=7), lower_bound=0.25, upper_bound=0.75)
        )
        self.assertIsNone(restricted.effective_range)

    def test_defaults(self):
        tm = SimplexUniform(DigitalNetB2(3, seed=7))
        self.assertEqual(tm.transform_method, "root")
        self.assertEqual(tm.simplex_type, "corner")

    def test_all_methods_run(self):
        for method in ("root", "sort", "shift", "origami"):
            tm = SimplexUniform(DigitalNetB2(3, seed=7), transform_method=method)
            x = tm(8)
            self.assertEqual(x.shape, (8, 3))
            self.assertTrue(np.all(x >= -1e-12))
            self.assertTrue(np.all(x.sum(axis=-1) <= 1 + 1e-12))

    def test_mirror_warns_and_dimension_limit(self):
        # 'mirror' folds a symmetric point set (e.g. a lattice) onto itself,
        # so it's accepted but warns; the direct transform still rejects
        # dimension > 3 (at transform time, not construction).
        with self.assertWarns(UserWarning):
            tm = SimplexUniform(DigitalNetB2(3, seed=7), transform_method="mirror")
        x = tm(8)
        self.assertEqual(x.shape, (8, 3))
        self.assertTrue(np.all(x >= -1e-12))
        self.assertTrue(np.all(x.sum(axis=-1) <= 1 + 1e-12))
        with self.assertWarns(UserWarning):
            ordered_tm = SimplexUniform(
                DigitalNetB2(3, seed=7),
                transform_method="mirror",
                simplex_type="ordered",
            )
        ordered = ordered_tm(8)
        self.assertTrue(np.all(np.diff(ordered, axis=-1) >= -1e-12))
        with self.assertWarns(UserWarning):
            tm4 = SimplexUniform(DigitalNetB2(4, seed=7), transform_method="mirror")
        with self.assertRaises(NotImplementedError):
            tm4(8)

    def test_origami_boundary_point_stays_nonnegative(self):
        # A coordinate exactly at the cube's upper boundary used to floor into an
        # out-of-range grid cell, leaving the result unsorted and the later gap
        # difference negative.
        w = SimplexUniform.transform_points(np.array([[1.0, 0.0]]), "origami")
        np.testing.assert_allclose(w, [[0.5, 0.0]])
        self.assertTrue(np.all(w >= 0))
        continuous = SimplexUniform.transform_points(np.array([[1.0 - 1e-9, 0.0]]), "origami")
        np.testing.assert_allclose(w, continuous, atol=1e-6)

    def test_ordered(self):
        for method in ("root", "sort", "shift", "origami"):
            with self.subTest(transform_method=method):
                tm = SimplexUniform(
                    DigitalNetB2(3, seed=7, replications=2),
                    transform_method=method,
                    simplex_type="ordered",
                )
                x = tm(8)
                self.assertEqual(x.shape, (2, 8, 3))
                self.assertTrue(np.all((x >= 0) & (x <= 1)))
                self.assertTrue(np.all(np.diff(x, axis=-1) >= -1e-12))

    def test_transform_types(self):
        cube = DigitalNetB2(3, seed=7, replications=2)(8)
        direct = SimplexUniform.root(cube)
        ordered = SimplexUniform.transform_points(
            cube, transform_method="root", simplex_type="ordered"
        )
        corner = SimplexUniform.transform_points(
            cube, transform_method="root", simplex_type="corner"
        )
        np.testing.assert_allclose(direct, ordered, atol=0, rtol=0)
        np.testing.assert_allclose(
            corner, np.diff(ordered, axis=-1, prepend=0), atol=0, rtol=0
        )

    def test_moments_match_dirichlet_theory(self):
        d = 3
        tm = SimplexUniform(DigitalNetB2(d, seed=7))
        theo_mean = 1 / (d + 1)
        theo_var = d / ((d + 1) ** 2 * (d + 2))
        theo_cov = -1 / ((d + 1) ** 2 * (d + 2))
        np.testing.assert_allclose(tm.mean, theo_mean)
        np.testing.assert_allclose(tm.variance, theo_var)
        np.testing.assert_allclose(tm.standard_deviation, theo_var ** 0.5)
        expected_cov = np.full((d, d), theo_cov)
        np.fill_diagonal(expected_cov, theo_var)
        np.testing.assert_allclose(dense_covariance(tm.covariance), expected_cov)
        for name in ("mean", "variance", "standard_deviation", "covariance"):
            self.assertIn(name, tm.parameters)
        with self.assertRaises(ValueError):
            tm._mean[0] = 99
        spawned = tm.spawn(s=1, dimensions=[5])[0]
        d2 = 5
        np.testing.assert_allclose(spawned.mean, 1 / (d2 + 1))
        np.testing.assert_allclose(spawned.variance, d2 / ((d2 + 1) ** 2 * (d2 + 2)))

    def test_ordered_moments(self):
        d = 4
        tm = SimplexUniform(DigitalNetB2(d, seed=7), simplex_type="ordered")
        indices = np.arange(1, d + 1)
        denominator = (d + 1) ** 2 * (d + 2)
        expected_mean = indices / (d + 1)
        expected_variance = indices * (d - indices + 1) / denominator
        expected_covariance = (
            np.minimum.outer(indices, indices)
            * (d - np.maximum.outer(indices, indices) + 1)
            / denominator
        )
        np.testing.assert_allclose(tm.mean, expected_mean)
        np.testing.assert_allclose(tm.variance, expected_variance)
        np.testing.assert_allclose(
            tm.standard_deviation, np.sqrt(expected_variance)
        )
        np.testing.assert_allclose(
            dense_covariance(tm.covariance), expected_covariance
        )

    def test_invalid_options(self):
        # 'drop' rejects rather than mapping 1:1, so it does not fit the
        # _transform/_weight contract at all.
        with self.assertRaises(ParameterError):
            SimplexUniform(DigitalNetB2(3, seed=7), transform_method="drop")
        with self.assertRaises(ParameterError):
            SimplexUniform(DigitalNetB2(3, seed=7), simplex_type="probability")
        with self.assertRaises(ParameterError):
            SimplexUniform.transform_points(
                np.array([[0.25, 0.75]]), simplex_type="probability"
            )

    def test_uniform_on_simplex(self):
        # Appending 1-sum(w) makes w the first d of d+1 Dirichlet(1,...,1)
        # weights, each with mean 1/(d+1) (exchangeable, so every coordinate
        # shares the same mean, unlike the old ordered-simplex output). Check
        # every dimension-general method end to end; mirror is limited to d<=3.
        d = 4
        theory = 1 / (d + 1)
        for method in ("root", "sort", "shift", "origami"):
            with self.subTest(transform_method=method):
                tm = SimplexUniform(
                    DigitalNetB2(d, seed=7, replications=16),
                    transform_method=method,
                )
                x = tm(2**10)
                np.testing.assert_allclose(
                    x.mean(axis=(0, 1)), np.full(d, theory), atol=0.02
                )

    def test_second_moment_weights(self):
        # Catches a wrong joint shape (e.g. right marginals, wrong covariance)
        # that a first-moment-only check would miss. For w ~ Dirichlet(1,...,1)
        # with d+1 categories, E[w_i^2] = 2 / ((d+1)(d+2)) for every i.
        d = 4
        tm = SimplexUniform(DigitalNetB2(d, seed=7, replications=16))
        x = tm(2**10)
        theory = 2 / ((d + 1) * (d + 2))
        np.testing.assert_allclose((x**2).mean(), theory, atol=0.01)

    def test_weight_is_constant_density(self):
        d = 4
        tm = SimplexUniform(DigitalNetB2(d, seed=7))
        x = tm(8)
        density = tm._weight(x)
        np.testing.assert_allclose(density, 24.0)  # d! = 1 / Vol(T_d)
        _, jacobian = tm(8, return_weights=True)
        np.testing.assert_allclose(jacobian, 1 / 24.0)

    def test_weight_off_support(self):
        # _weight must vanish off K_d, not stay a constant d! Direct construction
        # never exercises this (self-generated points are always on-support); composition does.
        d = 2
        tm = SimplexUniform(DigitalNetB2(d, seed=7))
        off_support = np.array([[0.8, 0.5], [-0.1, 0.8], [0.2, 1.2]])  # sum>1, <0, sum>1
        np.testing.assert_allclose(tm._weight(off_support), 0.0)
        on_support = np.array([[0.2, 0.3], [0.0, 0.0], [0.5, 0.5]])  # sum<1, sum<1, sum==1
        np.testing.assert_allclose(tm._weight(on_support), 2.0)  # unchanged: d! = 2! = 2
        composed = SimplexUniform(Uniform(DigitalNetB2(d, seed=7)))
        mean = CustomFun(composed, lambda x: np.ones(x.shape[:-1]))(2**12).mean()
        self.assertAlmostEqual(mean, 1.0, delta=0.05)  # any true measure integrates to 1

    def test_ordered_support(self):
        tm = SimplexUniform(DigitalNetB2(2, seed=7), simplex_type="ordered")
        on_support = np.array([[0.2, 0.3], [0.0, 1.0], [0.5, 0.5]])
        off_support = np.array([[0.3, 0.2], [-0.1, 0.8], [0.2, 1.2]])
        np.testing.assert_allclose(tm._weight(on_support), 2.0)
        np.testing.assert_allclose(tm._weight(off_support), 0.0)

    def test_density_overflow(self):
        # d! overflows float64 above d=170; must surface as ParameterError, not OverflowError.
        self.assertEqual(SimplexUniform(DigitalNetB2(170, seed=7))(2).shape, (2, 170))
        with self.assertRaises(ParameterError):
            SimplexUniform(DigitalNetB2(171, seed=7))

    def test_spawn(self):
        tm = SimplexUniform(
            DigitalNetB2(3, seed=7),
            transform_method="shift",
            simplex_type="ordered",
        )
        spawns = tm.spawn(s=2)
        self.assertEqual(len(spawns), 2)
        self.assertTrue(all(isinstance(s, SimplexUniform) for s in spawns))
        self.assertTrue(all(s.transform_method == "shift" for s in spawns))
        self.assertTrue(all(s.simplex_type == "ordered" for s in spawns))
        self.assertEqual(spawns[0](4).shape, (4, 3))

    def test_integration_exact_value(self):
        # E[sum(w)] = d/(d+1) (d of the d+1 Dirichlet(1,...,1) weights, each
        # with mean 1/(d+1)); verify a real QMC integration (not just
        # sampling) reproduces it: the actual point of making this a
        # TrueMeasure instead of a standalone transform.
        d = 3
        tm = SimplexUniform(DigitalNetB2(d, seed=11, replications=16), transform_method="root")
        integrand = CustomFun(tm, lambda x: x.sum(axis=-1))
        solution, _ = CubQMCCLT(integrand, abs_tol=1e-3).integrate()
        exact = d / (d + 1)
        self.assertAlmostEqual(solution, exact, delta=5e-3)


class TestGaussian(unittest.TestCase):
    def setUp(self):
        """Set up test fixtures with fixed seeds for reproducibility."""
        self.seed = 42

    def test_sample_mean_and_covariance(self):
        gaussian = Gaussian(
            DigitalNetB2(2, seed=7),
            mean=[1, 2],
            covariance=[[0.09, 0.04], [0.04, 0.05]],
        )

        assert_sample_mean_and_covariance(gaussian)

    def test_transform_clips_unit_interval_endpoints(self):
        gaussian = Gaussian(DigitalNetB2(1, seed=7))
        endpoints = gaussian._transform(np.array([[0.0], [1.0]]))
        interior = np.array([[0.25], [0.5], [0.75]])

        self.assertTrue(np.isfinite(endpoints).all())
        np.testing.assert_allclose(
            gaussian._transform(interior),
            scipy.stats.norm.ppf(interior),
            rtol=0,
            atol=0,
        )

    def test_unrandomized_direct_and_composed_samples_are_finite(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ParameterWarning)
            direct = Gaussian(
                DigitalNetB2(1, randomize="FALSE")
            ).gen_samples(2)
            composed = Gaussian(
                Uniform(
                    DigitalNetB2(1, randomize="FALSE"),
                    0.0,
                    0.75,
                )
            ).gen_samples(2)

        self.assertTrue(np.isfinite(direct).all())
        self.assertTrue(np.isfinite(composed).all())

    def test_gaussian_basic_output_reproducibility(self):
        """Test that basic Gaussian sample generation produces expected values with fixed seed."""
        gaussian = Gaussian(Lattice(4, seed=self.seed), mean=0, covariance=1)

        samples = gaussian.gen_samples(2)

        # Expected output based on fixed seed
        expected_samples = np.array(
            [
                [0.0751091, -0.3100827, 1.60190625, -0.19901344],
                [-1.88173437, 1.16627832, -0.13726206, 1.41268702],
            ]
        )

        np.testing.assert_array_almost_equal(
            samples,
            expected_samples,
            decimal=6,
            err_msg="Gaussian sample generation output changed unexpectedly",
        )

    def test_gaussian_transformation_consistency(self):
        """Test that Gaussian transformation is mathematically consistent."""
        n_paths = 4
        d = 8
        sampler = Lattice(d, seed=self.seed)

        # Create Gaussian measure
        gaussian = Gaussian(sampler, mean=0, covariance=1)

        # Generate uniform samples
        uniform_samples = sampler.gen_samples(n_paths)

        # Manual original transformation
        from scipy.stats import norm

        normal_samples = norm.ppf(uniform_samples)
        original_result = gaussian.mu + np.einsum(
            "...ij,kj->...ik", normal_samples, gaussian.a
        )

        # Optimized transformation
        optimized_result = gaussian._transform(uniform_samples)

        # Check consistency
        np.testing.assert_array_almost_equal(
            original_result,
            optimized_result,
            decimal=10,
            err_msg="Gaussian transformation methods are inconsistent",
        )

    def test_gaussian_custom_mean_covariance(self):
        """Test Gaussian with custom mean and covariance parameters."""
        custom_mean = np.array([1.0, 2.0])
        custom_cov = np.array([[4.0, 1.0], [1.0, 3.0]])

        gaussian = Gaussian(
            Lattice(2, seed=self.seed), mean=custom_mean, covariance=custom_cov
        )

        samples = gaussian.gen_samples(2)

        # Expected output with custom parameters
        expected_samples = np.array(
            [[0.88570154, 2.49195225], [-1.49352915, -1.65710039]]
        )

        np.testing.assert_array_almost_equal(
            samples,
            expected_samples,
            decimal=6,
            err_msg="Gaussian with custom parameters output changed unexpectedly",
        )

    def test_float32_cholesky_precision_shape(self):
        """Single-precision inputs use a double-precision Gaussian transform."""
        gaussian = Gaussian(
            DigitalNetB2(2, seed=self.seed),
            mean=[10000.0, -10000.0],
            covariance=np.array([[1.0, 0.8], [0.8, 1.0]], dtype=np.float32),
            decomp_type="Cholesky",
        )
        uniforms = np.array(
            [[[0.001, 0.1], [0.2, 0.99]], [[0.25, 0.75], [0.6, 0.4]]],
            dtype=np.float32,
        )
        for x in (uniforms[0], uniforms):
            with self.subTest(shape=x.shape):
                expected = gaussian.mu + np.einsum(
                    "...ij,kj->...ik",
                    scipy.stats.norm.ppf(x.astype(np.float64)),
                    gaussian.a,
                )
                actual = gaussian._transform(x)
                self.assertEqual(actual.shape, x.shape)
                self.assertEqual(actual.dtype, np.dtype(np.float64))
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-11)

    def test_float32_integrand_large_mean(self):
        """A finite double-precision mean must not overflow during the transform."""
        gaussian = Gaussian(
            DigitalNetB2(1, seed=self.seed),
            mean=1e40,
            covariance=np.array([[1.0]], dtype=np.float32),
            decomp_type="Cholesky",
        )
        integrand = CustomFun(gaussian, lambda t: t[..., 0])
        with np.errstate(over="raise", invalid="raise"):
            actual = integrand.f(np.array([[0.5]], dtype=np.float32))
        self.assertTrue(np.isfinite(actual).all())
        np.testing.assert_array_equal(actual, [1e40])

    def test_gaussian_weight_computation(self):
        """Test that Gaussian PDF weight computation produces expected values."""
        gaussian = Gaussian(
            Lattice(2, seed=self.seed), mean=np.array([0.0, 0.0]), covariance=np.eye(2)
        )

        # Test with specific known samples
        test_samples = np.array([[0.0, 0.0], [1.0, 1.0], [-1.0, 1.0]])

        weights = gaussian._weight(test_samples)

        # Expected weights for standard bivariate normal
        expected_weights = np.array([0.15915494, 0.05854983, 0.05854983])

        np.testing.assert_array_almost_equal(
            weights,
            expected_weights,
            decimal=6,
            err_msg="Gaussian weight computation changed unexpectedly",
        )

    def test_gaussian_decomposition_types(self):
        """Test different decomposition types for Gaussian."""
        custom_cov = np.array([[4.0, 2.0], [2.0, 3.0]])

        # Test Cholesky decomposition
        gaussian_chol = Gaussian(
            Lattice(2, seed=self.seed),
            mean=0,
            covariance=custom_cov,
            decomp_type="Cholesky",
        )

        # Test PCA decomposition
        gaussian_pca = Gaussian(
            Lattice(2, seed=self.seed), mean=0, covariance=custom_cov, decomp_type="PCA"
        )

        samples_chol = gaussian_chol.gen_samples(2)
        samples_pca = gaussian_pca.gen_samples(2)

        # Both should produce valid samples (different due to decomposition method)
        self.assertEqual(samples_chol.shape, (2, 2))
        self.assertEqual(samples_pca.shape, (2, 2))
        self.assertEqual(samples_chol.dtype, np.float64)
        self.assertEqual(samples_pca.dtype, np.float64)

    def test_gaussian_mean_covariance_properties(self):
        """Test that Gaussian maintains correct mean and covariance properties."""
        custom_mean = np.array([1.0, -1.0, 2.0])
        custom_cov = np.array([[2.0, 0.5, 0.0], [0.5, 1.5, -0.3], [0.0, -0.3, 3.0]])
        expected_variance = np.array([2.0, 1.5, 3.0])

        gaussian = Gaussian(
            Lattice(3, seed=self.seed), mean=custom_mean, covariance=custom_cov
        )

        np.testing.assert_allclose(gaussian.mean, custom_mean)
        np.testing.assert_allclose(gaussian.variance, expected_variance)
        np.testing.assert_allclose(
            gaussian.standard_deviation, np.sqrt(expected_variance)
        )
        np.testing.assert_allclose(gaussian.covariance, custom_cov)

        # Verify the internal mean and decomposition remain consistent.
        np.testing.assert_array_almost_equal(
            gaussian.mu,
            custom_mean,
            decimal=10,
            err_msg="Gaussian mean property changed unexpectedly",
        )

        # Verify covariance reconstruction
        reconstructed_cov = gaussian.a @ gaussian.a.T
        np.testing.assert_array_almost_equal(
            reconstructed_cov,
            custom_cov,
            decimal=10,
            err_msg="Gaussian covariance reconstruction changed unexpectedly",
        )

    def test_gaussian_scalar_parameters(self):
        """Test Gaussian with scalar mean and covariance parameters."""
        gaussian = Gaussian(Lattice(3, seed=self.seed), mean=2.5, covariance=1.5)

        np.testing.assert_allclose(gaussian.mean, np.full(3, 2.5))
        np.testing.assert_allclose(gaussian.variance, np.full(3, 1.5))
        np.testing.assert_allclose(
            gaussian.standard_deviation, np.full(3, np.sqrt(1.5))
        )
        np.testing.assert_allclose(gaussian.covariance, 1.5 * np.eye(3))

        samples = gaussian.gen_samples(2)

        # Expected samples with scalar parameters
        expected_samples = np.array(
            [[2.59198948, 2.1202278, 4.46192646], [0.19535548, 3.92839339, 2.33188899]]
        )

        np.testing.assert_array_almost_equal(
            samples,
            expected_samples,
            decimal=6,
            err_msg="Gaussian with scalar parameters output changed unexpectedly",
        )

    def test_moments_with_diagonal_covariance(self):
        gaussian = Gaussian(
            Lattice(3, seed=self.seed),
            mean=[-1, 0, 1],
            covariance=[1, 4, 9],
        )

        np.testing.assert_allclose(gaussian.mean, [-1, 0, 1])
        np.testing.assert_allclose(gaussian.variance, [1, 4, 9])
        np.testing.assert_allclose(
            gaussian.standard_deviation, [1, 2, 3]
        )
        np.testing.assert_allclose(
            gaussian.covariance, np.diag([1, 4, 9])
        )

    def test_spawn_recomputes_moment_attributes(self):
        gaussian = Gaussian(
            Lattice(2, seed=self.seed), mean=2.5, covariance=1.5
        )
        spawn = gaussian.spawn(1, dimensions=4)[0]

        np.testing.assert_allclose(spawn.mean, np.full(4, 2.5))
        np.testing.assert_allclose(spawn.variance, np.full(4, 1.5))
        np.testing.assert_allclose(
            spawn.standard_deviation, np.full(4, np.sqrt(1.5))
        )
        np.testing.assert_allclose(spawn.covariance, 1.5 * np.eye(4))


class TestBrownianMotion(unittest.TestCase):
    def setUp(self):
        """Set up test fixtures with fixed seeds for reproducibility."""
        self.seed = 7

    def test_brownian_motion_parent_values(self):
        """Test that underlying Brownian Motion values are correct."""
        gbm = GeometricBrownianMotion(
            DigitalNetB2(4, seed=self.seed), t_final=1, drift=0.1, diffusion=0.2
        )

        # Test time vector from parent
        expected_time_vec = np.array([0.25, 0.5, 0.75, 1.0])
        np.testing.assert_array_almost_equal(
            gbm.time_vec,
            expected_time_vec,
            decimal=10,
            err_msg="Time vector from parent BrownianMotion changed unexpectedly",
        )

        # Test parent's covariance matrix
        expected_parent_cov = gbm.diffusion * np.minimum.outer(
            gbm.time_vec, gbm.time_vec
        )

        # Access parent's covariance
        if hasattr(gbm, "covariance"):
            np.testing.assert_array_almost_equal(
                gbm.covariance,
                expected_parent_cov,
                decimal=10,
                err_msg="Parent BrownianMotion covariance changed unexpectedly",
            )

    def test_brownian_bridge_output_reproducibility(self):
        """Test that Brownian Bridge construction produces expected values with fixed seed."""
        bb = BrownianMotion(DigitalNetB2(4, seed=self.seed), decomp_type="BrownianBridge")

        samples = bb.gen_samples(2)

        # Expected output based on fixed seed
        expected_samples = np.array(
            [
                [-0.02048429,  0.41054648, -0.13899299,  0.3095377 ],
                [-0.38732442, -1.19527027, -1.12175754, -1.58454187],
            ]
        )

        np.testing.assert_array_almost_equal(
            samples,
            expected_samples,
            decimal=6,
            err_msg="Brownian Bridge sample generation output changed unexpectedly",
        )

    def test_brownian_bridge_decomp_type(self):
        """Test BrownianBridge as a decomposition type for BrownianMotion."""
        bm = BrownianMotion(
            DigitalNetB2(4, seed=self.seed, replications=2),
            decomp_type="BrownianBridge")
        samples = bm.gen_samples(2)
        self.assertEqual(samples.shape, (2, 2, 4))
        self.assertEqual(samples.dtype, np.float64)

    def test_brownian_bridge_no_matrix_decomp(self):
        """BrownianBridge raises ParameterError when matrix decomposition is called."""
        bm = BrownianMotion(DigitalNetB2(4, seed=self.seed), decomp_type="BrownianBridge")
        with self.assertRaises(ParameterError):
            bm._compute_decomposition()

    def test_brownian_bridge_manual_replications_d4(self):
        """Manually construct a d=4 BrownianBridge path and compare with the automated version."""
        d, n, reps = 4, 4, 2
        t = np.linspace(1 / d, 1.0, d)

        # Automated result
        automated = BrownianMotion(
            DigitalNetB2(d, seed=self.seed, replications=reps),
            decomp_type="BrownianBridge"
        ).gen_samples(n)

        # Manual construction
        u = DigitalNetB2(d, seed=self.seed, replications=reps).gen_samples(n)
        z = scipy.stats.norm.ppf(u)

        w_0 = np.zeros((reps, n, 1))

        z_1 = z[..., 0:1]
        z_2 = z[..., 1:2]
        z_3 = z[..., 2:3]
        z_4 = z[..., 3:4]

        w_4 = np.sqrt(t[3]) * z_1

        mean = w_0 + (t[1] - 0.0) / (t[3] - 0.0) * (w_4 - w_0)
        std = np.sqrt((t[1] - 0.0) * (t[3] - t[1]) / (t[3] - 0.0))
        w_2 = mean + std * z_2

        mean = w_0 + (t[0] - 0.0) / (t[1] - 0.0) * (w_2 - w_0)
        std  = np.sqrt((t[0] - 0.0) * (t[1] - t[0]) / (t[1] - 0.0))
        w_1  = mean + std * z_4

        mean = w_2 + (t[2] - t[1]) / (t[3] - t[1]) * (w_4 - w_2)
        std  = np.sqrt((t[2] - t[1]) * (t[3] - t[2]) / (t[3] - t[1]))
        w_3  = mean + std * z_3

        expected = np.concatenate([w_1, w_2, w_3, w_4], axis=-1)

        # Check consistency
        self.assertEqual(automated.shape, (reps, n, d))
        np.testing.assert_array_almost_equal(
            expected, automated, decimal=10,
            err_msg="Manual d=4 BrownianBridge path with replications does not match automated version."
        )

    def test_brownian_bridge_manual_replications_d3(self):
        """Manually construct a d=3 BrownianBridge path and compare with the automated version."""
        d, n, reps = 3, 4, 2
        # default sampling order is van der Corput [1, 1/2, 3/4]

        # Automated result (suppress warning)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            automated = BrownianMotion(
                DigitalNetB2(d, seed=self.seed, replications=reps),
                decomp_type="BrownianBridge"
            ).gen_samples(n)

        # Manual construction
        u = DigitalNetB2(d, seed=self.seed, replications=reps).gen_samples(n)
        z = scipy.stats.norm.ppf(u)

        w_0 = np.zeros((reps, n, 1))

        z_1 = z[..., 0:1]
        z_2 = z[..., 1:2]
        z_3 = z[..., 2:3]

        w_3 = np.sqrt(1.0) * z_1

        mean = w_0 + (0.5 - 0.0) / (1.0 - 0.0) * (w_3 - w_0)
        std = np.sqrt((0.5 - 0.0) * (1.0 - 0.5) / (1.0 - 0.0))
        w_1 = mean + std * z_2

        mean = w_1 + (0.75 - 0.5) / (1.0 - 0.5) * (w_3 - w_1)
        std = np.sqrt((0.75 - 0.5) * (1.0 - 0.75) / (1.0 - 0.5))
        w_2 = mean + std * z_3

        expected = np.concatenate([w_1, w_2, w_3], axis=-1)

        # Check consistency
        self.assertEqual(automated.shape, (reps, n, d))
        np.testing.assert_array_almost_equal(
            expected, automated, decimal=10,
            err_msg="Manual d=3 BrownianBridge path with replications does not match automated version."
        )

    def test_brownian_default_dyadic_horizon_types(self):
        sampler = IIDStdUniform(8, seed=7)
        ends = [0.501]
        for dtype in (np.float16, np.float32, np.float64):
            ends.extend([dtype(0.501), np.array(0.501, dtype=dtype)])
        for end in ends:
            grid = np.linspace(float(end) / 8, float(end), 8)
            for method in ("PCA", "Cholesky", "BrownianBridge"):
                with self.subTest(end=repr(end), method=method), np.errstate(all="raise"):
                    law = BrownianMotion(sampler, t_final=end, drift=2, decomp_type=method)
                    np.testing.assert_array_equal(law.time_vec, grid)
                    np.testing.assert_array_equal(law.drift_time_vec_plus_init, 2 * grid)
                    if method == "BrownianBridge":
                        np.testing.assert_array_equal(law.bridge_construction_times, grid[[7, 3, 5, 1, 2, 6, 4, 0]])
                        np.testing.assert_array_equal(law.bridge_output_times, grid)
                        paths = law._bridge_transform(np.eye(8))
                        np.testing.assert_allclose(paths.T @ paths, np.minimum.outer(grid, grid), rtol=3e-15, atol=0)

    def test_brownian_subnormal_spacing(self):
        unit = ulp(0.)
        for d in (2, 4, 8, 16, 32, 64):
            sampler = IIDStdUniform(d, seed=7)
            for n in (d, d + 1, d + 5):
                # Round each date independently in units of the smallest positive float.
                end = n * unit
                grid = np.array([round(n * j / d) * unit for j in range(1, d + 1)])
                covariance = 1e308 * np.minimum.outer(grid, grid)
                with self.subTest(d=d, n=n), np.errstate(all="raise"):
                    params = dict(t_final=end, drift=0., diffusion=1e308)
                    bridge = BrownianMotion(sampler, decomp_type="BrownianBridge", **params)
                    np.testing.assert_array_equal(bridge.bridge_output_times, grid)
                    if d == 8:
                        np.testing.assert_array_equal(bridge.bridge_construction_times, grid[[7, 3, 5, 1, 2, 6, 4, 0]])
                    # Scale before taking the Gram matrix to avoid subnormal products.
                    paths = bridge._bridge_transform(np.eye(d)) * np.sqrt(1e308)
                    np.testing.assert_allclose(paths.T @ paths, covariance, rtol=4e-15, atol=0)
                    target = GeometricBrownianMotion(sampler, **params)
                    for method in ("PCA", "Cholesky", "BrownianBridge"):
                        law = GeometricBrownianMotion(sampler, decomp_type=method, **params)
                        np.testing.assert_array_equal(law.time_vec, grid)
                        self.assertEqual(law.time_vec[-1], end)
                        self.assertTrue(np.all(law.time_vec <= end))
                        self.assertTrue(np.all(np.diff(law.time_vec, prepend=0.) > 0))
                        np.testing.assert_array_equal(law.covariance, covariance)
                        _, weights = ImportanceSampling(target, law)(16, return_weights=True)
                        np.testing.assert_array_equal(weights, np.ones(16))

    def test_brownian_unrepresentable_spacing_and_zero_horizon(self):
        sampler = IIDStdUniform(8, seed=7)
        for method in ("PCA", "Cholesky", "BrownianBridge"):
            with self.subTest(method=method), np.errstate(all="raise"):
                for end in (ulp(0.), 7 * ulp(0.)):
                    with self.assertRaisesRegex(ParameterError, "distinct"):
                        BrownianMotion(sampler, t_final=end, decomp_type=method)
                law = BrownianMotion(sampler, t_final=0., decomp_type=method)
                np.testing.assert_array_equal(law.time_vec, np.zeros(8))
                if method != "Cholesky":  # A zero covariance has no Cholesky factor.
                    np.testing.assert_array_equal(law(4), np.zeros((4, 8)))

    def test_brownian_bridge_default_grid_and_covariance(self):
        for d in (8, 32):
            end = 0.501
            grid = np.linspace(end / d, end, d)
            with self.subTest(d=d), np.errstate(all="raise"):
                bridge = BrownianMotion(
                    DigitalNetB2(d, seed=7), t_final=end, drift=2, diffusion=0.25,
                    decomp_type="BrownianBridge",
                )
                if d == 8:
                    np.testing.assert_array_equal(
                        bridge.bridge_construction_times, grid[[7, 3, 5, 1, 2, 6, 4, 0]]
                    )
                np.testing.assert_array_equal(bridge.bridge_output_times, grid)
                np.testing.assert_array_equal(bridge.drift_time_vec_plus_init, 2 * grid)
                # Each row is the path from one unit normal innovation.
                paths = bridge._bridge_transform(np.eye(d))
                covariance = np.minimum.outer(grid, grid)
                np.testing.assert_allclose(paths.T @ paths, covariance, rtol=3e-15, atol=0)
                np.testing.assert_array_equal(bridge.covariance, 0.25 * covariance)

    def test_brownian_bridge_custom_monitoring_times(self):
        """Manually construct a BrownianBridge path with custom monitoring times and compare with the automated version."""
        d, n, reps = 4, 4, 2
        # times in an order that hits all four anchor cases
        times = [0.6, 1.0, 0.3, 0.8]

        automated = BrownianMotion(
            DigitalNetB2(d, seed=self.seed, replications=reps),
            decomp_type="BrownianBridge", monitoring_times=times, bridge_vdc_gray_ordering=False
        )
        samples = automated.gen_samples(n)

        np.testing.assert_array_almost_equal(
            automated.time_vec, [0.3, 0.6, 0.8, 1.0],
            err_msg="time_vec should be sorted into increasing order"
        )

        u = DigitalNetB2(d, seed=self.seed, replications=reps).gen_samples(n)
        z = scipy.stats.norm.ppf(u)

        w_0 = np.zeros((reps, n, 1))

        z_1 = z[..., 0:1]
        z_2 = z[..., 1:2]
        z_3 = z[..., 2:3]
        z_4 = z[..., 3:4]

        w_2 = np.sqrt(0.6) * z_1

        w_4 = w_2 + np.sqrt(1.0 - 0.6) * z_2

        mean = w_0 + (0.3 - 0.0) / (0.6 - 0.0) * (w_2 - w_0)
        std = np.sqrt((0.3 - 0.0) * (0.6 - 0.3) / (0.6 - 0.0))
        w_1 = mean + std * z_3

        mean = w_2 + (0.8 - 0.6) / (1.0 - 0.6) * (w_4 - w_2)
        std = np.sqrt((0.8 - 0.6) * (1.0 - 0.8) / (1.0 - 0.6))
        w_3 = mean + std * z_4

        expected = np.concatenate([w_1, w_2, w_3, w_4], axis=-1)

        self.assertEqual(samples.shape, (reps, n, d))
        np.testing.assert_array_almost_equal(
            expected, samples, decimal=10,
            err_msg="Manual BrownianBridge path with custom monitoring times does not match automated version."
        )

    def test_brownian_bridge_vdc_ordering_matches_default(self):
        """Use 4 evenly spaced custom times and compare to van der Corput ordering"""
        d, n = 4, 4

        default = BrownianMotion(
            DigitalNetB2(d, seed=self.seed), decomp_type='BrownianBridge'
        ).gen_samples(n)

        reordered = BrownianMotion(
            DigitalNetB2(d, seed=self.seed),
            decomp_type='BrownianBridge', monitoring_times=np.linspace(1/d, 1.0, d)
        ).gen_samples(n)

        np.testing.assert_almost_equal(
            default, reordered, decimal=10,
            err_msg="4 evenly spaced custom times should match van der Corput ordering"
        )

    def test_brownian_bridge_chronological_grid_is_sequential(self):
        """An increasing monitoring_times grid with bridge_vdc_gray_ordering=False gives every
        point exactly one (left) anchor, collapsing Owen's bisection tree into a linear chain
        (each depth level holds a single index). _bridge_transform must fall back to the
        original scalar per-dimension loop for this case (see _bridge_max_level_size /
        _BRIDGE_LEVEL_BATCH_MIN in brownian_motion.py) rather than pay vectorization overhead
        for zero batching benefit -- this pins the *result*, independent of that internal
        implementation choice, against the closed-form sequential Brownian increment
        construction the chain degenerates to: W(s_j) = W(s_{j-1}) + sqrt(s_j - s_{j-1}) * Z_j.
        """
        d, n = 16, 4
        t = np.linspace(1 / d, 1.0, d)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bm = BrownianMotion(
                DigitalNetB2(d, seed=self.seed),
                decomp_type="BrownianBridge", monitoring_times=t, bridge_vdc_gray_ordering=False
            )
        self.assertEqual([len(level) for level in bm._bridge_levels], [1] * d)
        self.assertEqual(bm._bridge_max_level_size, 1)

        u = DigitalNetB2(d, seed=self.seed).gen_samples(n)
        automated = bm._transform(u)

        z = scipy.stats.norm.ppf(u)
        increments = np.diff(np.r_[0.0, bm.time_vec])
        expected = np.cumsum(np.sqrt(increments) * z, axis=-1)

        np.testing.assert_array_almost_equal(
            expected, automated, decimal=10,
            err_msg="chronological BrownianBridge grid should match sequential increment construction"
        )

    def test_brownian_bridge_large_d_matches_reference_loop(self):
        """At d=16 (default van der Corput ordering, levels [1,1,2,4,8]) _bridge_max_level_size
        lands exactly on the _BRIDGE_LEVEL_BATCH_MIN boundary; at d=64 it's comfortably past it.
        Either way, _bridge_transform's level-batched path mixes vectorized levels (size >=
        _BRIDGE_LEVEL_BATCH_MIN) with per-level scalar fallback for the smaller early-depth
        levels. Check both branches together, at both d, against a direct, unoptimized
        transcription of Owen's Algorithm 6.2."""
        n = 4
        for d, expected_max_level_size in [(16, 8), (64, 32)]:
            bm = BrownianMotion(DigitalNetB2(d, seed=self.seed), decomp_type="BrownianBridge")
            level_sizes = [len(level) for level in bm._bridge_levels]
            self.assertEqual(bm._bridge_max_level_size, expected_max_level_size)
            self.assertGreaterEqual(bm._bridge_max_level_size, 8)  # exercises the vectorized branch
            self.assertTrue(any(size < 8 for size in level_sizes))  # ...and the per-level fallback

            u = DigitalNetB2(d, seed=self.seed).gen_samples(n)
            automated = bm._transform(u)

            z = scipy.stats.norm.ppf(u)
            left, right = bm._bridge_left, bm._bridge_right
            a, b, w = bm._bridge_a, bm._bridge_b, bm._bridge_w
            paths = np.empty(z.shape[:-1] + (d,))
            for j in range(d):
                paths[..., j] = w[j] * z[..., j]
                if left[j] >= 0:
                    paths[..., j] += a[j] * paths[..., left[j]]
                if right[j] >= 0:
                    paths[..., j] += b[j] * paths[..., right[j]]
            expected = paths[..., bm._increasing_order]

            np.testing.assert_array_almost_equal(
                expected, automated, decimal=10,
                err_msg=f"level-batched BrownianBridge transform (d={d}) should match the unoptimized reference loop"
            )

    def test_brownian_bridge_large_d_with_replications_matches_reference_loop(self):
        """test_brownian_bridge_large_d_matches_reference_loop only ever uses n=4, no
        replications; test_brownian_bridge_manual_replications_d3/d4 only ever use d=3/4, well
        under _BRIDGE_LEVEL_BATCH_MIN. Neither combination exercises the level-batched path
        (Cases 2/3 of _bridge_transform) on a 3-D (replications, n, d) array -- the extra batch
        axis both _bridge_scalar_step's idx_of and the vectorized reshape/broadcast need to
        handle correctly. This pins that combination directly."""
        d, n, reps = 64, 4, 3
        bm = BrownianMotion(DigitalNetB2(d, seed=self.seed, replications=reps), decomp_type="BrownianBridge")
        level_sizes = [len(level) for level in bm._bridge_levels]
        self.assertGreaterEqual(bm._bridge_max_level_size, 8)  # exercises the vectorized branch
        self.assertTrue(any(size < 8 for size in level_sizes))  # ...and the per-level fallback

        u = DigitalNetB2(d, seed=self.seed, replications=reps).gen_samples(n)
        self.assertEqual(u.shape, (reps, n, d))
        automated = bm._transform(u)
        self.assertEqual(automated.shape, (reps, n, d))

        z = scipy.stats.norm.ppf(u)
        left, right = bm._bridge_left, bm._bridge_right
        a, b, w = bm._bridge_a, bm._bridge_b, bm._bridge_w
        paths = np.empty(z.shape[:-1] + (d,))
        for j in range(d):
            paths[..., j] = w[j] * z[..., j]
            if left[j] >= 0:
                paths[..., j] += a[j] * paths[..., left[j]]
            if right[j] >= 0:
                paths[..., j] += b[j] * paths[..., right[j]]
        expected = paths[..., bm._increasing_order]

        np.testing.assert_array_almost_equal(
            expected, automated, decimal=10,
            err_msg="level-batched BrownianBridge transform with replications should match "
                    "the unoptimized reference loop"
        )

    def test_brownian_bridge_output_order(self):
        """Test that custom ordered output matches given input and contains same values as increasing output"""
        times = [0.6, 1.0, 0.3, 0.8]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            increasing_output = BrownianMotion(DigitalNetB2(4, seed=self.seed),
                decomp_type="BrownianBridge", monitoring_times=times).gen_samples(8)
            custom_output = BrownianMotion(DigitalNetB2(4, seed=self.seed),
                decomp_type="BrownianBridge", monitoring_times=times,
                bridge_output_order="input").gen_samples(8)

        np.testing.assert_allclose(
            custom_output[..., np.argsort(times)], increasing_output,
            err_msg="custom ordered output should match given input and contain equivalent values to increasing output"
        )

    def test_brownian_bridge_warning_for_non_power_of_2(self):
        """BrownianBridge issues ParameterWarning for suboptimal d but still produces valid output."""
        with self.assertWarns(ParameterWarning):
            bm = BrownianMotion(DigitalNetB2(6, seed=self.seed), decomp_type='BrownianBridge')
        samples = bm.gen_samples(4)
        self.assertEqual(samples.shape, (4, 6))
        self.assertEqual(samples.dtype, np.float64)

    def test_brownian_bridge_lazy_decomp_false(self):
        """BrownianBridge proceeds with lazy_decomp=False"""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bm = BrownianMotion(DigitalNetB2(6, seed=self.seed),
                decomp_type="BrownianBridge", lazy_decomp=False
            )
            samples = bm.gen_samples(4)
        self.assertEqual(samples.shape, (4,6))

    def test_brownian_bridge_spawn_matches_parent(self):
        """Spawn must match parent"""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bm = BrownianMotion(
                DigitalNetB2(4, seed=self.seed),
                decomp_type="BrownianBridge",
                initial_value=2, drift=3, diffusion=4,
                monitoring_times=[0.6, 1.0, 0.3, 0.8],
                bridge_vdc_gray_ordering=True,
                bridge_output_order="input",
            )
            child = bm._spawn(DigitalNetB2(4, seed=self.seed), 4)
            parent_samples = bm.gen_samples(8)
            child_samples = child.gen_samples(8)
        np.testing.assert_array_equal(
            parent_samples, child_samples,
            err_msg="samples of a same dimension spawn should match parent samples"
        )

    def test_brownian_bridge_invalid_decomp_lazy_false(self):
        with self.assertRaises(ParameterError) as context:
            BrownianMotion(DigitalNetB2(4, seed=self.seed), decomp_type="invalid", lazy_decomp=False)
        self.assertIn("BrownianBridge", str(context.exception))

    def test_brownian_bridge_times_exceed_t_final(self):
        with self.assertRaises(ParameterError):
            BrownianMotion(DigitalNetB2(4, seed=self.seed), t_final=1.0,
                           decomp_type="BrownianBridge",
                           monitoring_times=[0.1, 0.2, 0.3, 5.0])

    def test_brownian_bridge_monitoring_times_nan(self):
        with self.assertRaises(ParameterError):
            BrownianMotion(DigitalNetB2(4, seed=self.seed), t_final=1.0,
                           decomp_type="BrownianBridge",
                           monitoring_times=[0.1, 0.2, np.nan, 1.0])

    def test_brownian_motion_invalid_t_final(self):
        with self.assertRaises(ParameterError):
            BrownianMotion(DigitalNetB2(4, seed=self.seed), t_final=-8,
                           decomp_type="BrownianBridge")
        with self.assertRaises(ParameterError):
            BrownianMotion(DigitalNetB2(4, seed=self.seed), t_final=np.nan,
                           decomp_type="BrownianBridge")
    def test_moment_attributes(self):
        brownian_motion = BrownianMotion(
            DigitalNetB2(4, seed=self.seed),
            t_final=2,
            initial_value=3,
            drift=0.5,
            diffusion=2,
        )
        expected_variance = np.array([1.0, 2.0, 3.0, 4.0])

        np.testing.assert_allclose(
            brownian_motion.variance, expected_variance
        )
        np.testing.assert_allclose(
            brownian_motion.standard_deviation,
            np.sqrt(expected_variance),
        )
        np.testing.assert_allclose(
            np.diag(brownian_motion.covariance),
            brownian_motion.variance,
        )

    def test_spawn_recomputes_moment_attributes(self):
        brownian_motion = BrownianMotion(
            DigitalNetB2(2, seed=self.seed),
            t_final=2,
            initial_value=3,
            drift=0.5,
            diffusion=2,
        )
        spawn = brownian_motion.spawn(1, dimensions=4)[0]
        expected_variance = np.array([1.0, 2.0, 3.0, 4.0])

        np.testing.assert_allclose(
            spawn.mean, np.array([3.25, 3.5, 3.75, 4.0])
        )
        np.testing.assert_allclose(spawn.variance, expected_variance)
        np.testing.assert_allclose(
            spawn.standard_deviation, np.sqrt(expected_variance)
        )
        np.testing.assert_allclose(
            spawn.covariance,
            2 * np.minimum.outer(spawn.time_vec, spawn.time_vec),
        )


class TestGeometricBrownianMotion(unittest.TestCase):

    @staticmethod
    def _increment_log_jacobian(gbm, prices):
        # Independent Brownian increments give the Gaussian density in log
        # price coordinates. Transform that density back to price coordinates.
        dt = np.diff(gbm.time_vec, prepend=0.0)
        dy = np.diff(np.log(prices / gbm.initial_value), axis=-1, prepend=0.0)
        variance = gbm.diffusion * dt
        mean = (gbm.drift - gbm.diffusion / 2) * dt
        log_density = scipy.stats.norm.logpdf(dy, loc=mean, scale=np.sqrt(variance))
        return (np.log(prices) - log_density).sum(axis=-1)

    def test_standalone_jacobian_reviewer_configuration(self):
        sampler = DigitalNetB2(512, seed=7)
        gbm = GeometricBrownianMotion(sampler, initial_value=30, drift=0.05, diffusion=0.25)
        with np.errstate(all="raise"):
            prices = gbm(4)
            self.assertEqual(prices.shape, (4, 512))
            self.assertTrue((np.isfinite(prices) & (prices > 0)).all())
            expected = self._increment_log_jacobian(gbm, prices)
            np.testing.assert_allclose(-gbm._log_weight(prices), expected, rtol=0, atol=1e-8)
            # Classify the generated paths independently of which reviewer
            # samples overflowed.
            finite = expected <= np.log(np.finfo(np.float64).max)
            if finite.all():
                weighted_prices, weights = gbm(4, return_weights=True)
            else:
                with self.assertRaisesRegex(ParameterError, "outside the positive float64 range"):
                    gbm(4, return_weights=True)
                weighted_prices, weights = gbm._jacobian_transform_r(sampler(4)[finite], True)
            np.testing.assert_allclose(weighted_prices, prices[finite], rtol=2e-14, atol=0)
            self.assertEqual(weights.shape, (finite.sum(),))
            self.assertTrue(np.isfinite(weights).all())
            np.testing.assert_allclose(np.log(weights), expected[finite], rtol=0, atol=1e-8)

    def test_standalone_jacobian_with_subnormal_density(self):
        sampler = DigitalNetB2(512, seed=7)
        kwargs = dict(drift=0.05, diffusion=0.25)
        unscaled = GeometricBrownianMotion(sampler, **kwargs)
        unscaled_log_jacobian = self._increment_log_jacobian(unscaled, unscaled(4))
        # Scaling every price by S0 scales the Jacobian by S0**d. Put the
        # largest Jacobian strictly inside the range with a subnormal density.
        initial_value = np.exp((709.25 - unscaled_log_jacobian.max()) / sampler.d)
        gbm = GeometricBrownianMotion(sampler, initial_value=initial_value, **kwargs)
        with np.errstate(all="raise"):
            prices, weights = gbm(4, return_weights=True)
            expected = self._increment_log_jacobian(gbm, prices)
        self.assertEqual(weights.shape, (4,))
        self.assertGreater(expected.max(), -np.log(np.finfo(np.float64).tiny))
        self.assertLess(expected.max(), np.log(np.finfo(np.float64).max))
        self.assertTrue(np.isfinite(weights).all())
        np.testing.assert_allclose(weights, np.exp(expected), rtol=1e-8, atol=0)

    def test_standalone_jacobian_rejects_out_of_range_results(self):
        sampler = DigitalNetB2(4, seed=7)
        for initial_value in (1e-100, 1e100):
            with self.subTest(initial_value=initial_value), np.errstate(all="raise"):
                gbm = GeometricBrownianMotion(sampler, initial_value=initial_value)
                prices = gbm(4)
                self.assertTrue((np.isfinite(prices) & (prices > 0)).all())
                with self.assertRaisesRegex(ParameterError, "outside the positive float64 range"):
                    gbm(4, return_weights=True)

    def test_extreme_initial_price_scaling_and_importance_ratio(self):
        sampler = DigitalNetB2(1, seed=7)
        # The laws coincide because log(S0) + (drift - diffusion/2) is the
        # same, even though forming S/S0 or exp(drift - diffusion/2) can fail.
        z = scipy.stats.norm.ppf(sampler(4)[..., 0])
        for initial, log_location in ((1e-308, np.log(10.0)), (1e300, -56.0)):
            with self.subTest(initial=initial), np.errstate(all="raise"):
                target = GeometricBrownianMotion(
                    sampler, initial_value=initial, drift=log_location-np.log(initial)+0.125,
                    diffusion=0.25,
                )
                proposal = GeometricBrownianMotion(
                    sampler, initial_value=np.exp(log_location), drift=0.125, diffusion=0.25
                )
                expected = np.exp(log_location + 0.5*z)
                expected_jacobian = expected / scipy.stats.norm.pdf(0.5*z, scale=0.5)
                paths, jacobians = target.gen_samples(4, return_weights=True)
                np.testing.assert_array_equal(paths, target(4))
                np.testing.assert_allclose(paths[..., 0], expected, rtol=5e-13, atol=0)
                np.testing.assert_allclose(jacobians, expected_jacobian, rtol=5e-13, atol=0)
                _, weights = ImportanceSampling(target, proposal)(4, return_weights=True)
                np.testing.assert_allclose(weights, 1.0, rtol=5e-13, atol=0)

    def test_standalone_jacobian_with_small_diffusion(self):
        gbm = GeometricBrownianMotion(DigitalNetB2(1, seed=7), diffusion=1e-300, drift=0)
        with np.errstate(all="raise"):
            prices, jacobians = gbm(4, return_weights=True)
            np.testing.assert_array_equal(prices, np.ones((4, 1)))
            expected = np.sqrt(2*np.pi) * 1e-150
            np.testing.assert_allclose(jacobians, expected, rtol=1e-13, atol=0)

    def test_standalone_jacobian_accepts_positive_subnormal_prices(self):
        gbm = GeometricBrownianMotion(DigitalNetB2(1, seed=7), initial_value=1e-308)
        with np.errstate(over="raise", under="ignore", divide="raise", invalid="raise"):
            unweighted_prices = gbm(4)
        with np.errstate(all="raise"):
            prices, weights = gbm(4, return_weights=True)
            expected_log_jacobian = self._increment_log_jacobian(gbm, prices)
            self.assertTrue((weights > 0).all())
            np.testing.assert_allclose(np.log(weights), expected_log_jacobian, rtol=0, atol=2e-12)
        np.testing.assert_array_equal(prices, unweighted_prices)
        self.assertTrue((prices > 0).all())
        self.assertTrue((prices < np.finfo(np.float64).tiny).any())

    def test_standalone_jacobian_rejects_bad_inputs_to_density(self):
        sampler = DigitalNetB2(4, seed=7)
        gbm = GeometricBrownianMotion(sampler, drift=-1000)
        with np.errstate(over="raise", under="ignore", divide="raise", invalid="raise"):
            self.assertTrue((gbm(4)[..., -1] == 0).all())
            with self.assertRaisesRegex(ParameterError, "finite, positive prices"):
                gbm(4, return_weights=True)
        for lazy_load in (True, False):
            with self.subTest(lazy_load=lazy_load), np.errstate(all="raise"):
                gbm = GeometricBrownianMotion(
                    sampler, decomp_type="BrownianBridge", lazy_load=lazy_load,
                    monitoring_times=[0.2, 0.2 + 1e-12, 0.7, 1.0],
                )
                prices = gbm(4)
                self.assertTrue((np.isfinite(prices) & (prices > 0)).all())
                with self.assertRaisesRegex(ParameterError, "covariance is numerically singular"):
                    gbm(4, return_weights=True)

    def test_standalone_jacobian_batches_and_spawn(self):
        sampler = DigitalNetB2(4, seed=7, replications=3)
        for decomp_type, grid in (
            ("PCA", None), ("Cholesky", None), ("BrownianBridge", [0.8, 0.2, 1.0, 0.4]),
        ):
            with self.subTest(decomp_type=decomp_type), np.errstate(all="raise"):
                gbm = GeometricBrownianMotion(
                    sampler, decomp_type=decomp_type, monitoring_times=grid
                )
                child = gbm.spawn()[0]
                points = sampler(4)
                for batch in (points[0, 0], points[0], points, np.stack([points, points])):
                    prices, weights = gbm._jacobian_transform_r(batch, True)
                    self.assertEqual(prices.shape, batch.shape)
                    self.assertEqual(weights.shape, batch.shape[:-1])
                    np.testing.assert_array_equal(prices, gbm._transform(batch))
                    expected = self._increment_log_jacobian(gbm, prices)
                    np.testing.assert_allclose(weights, np.exp(expected), rtol=2e-13)
                prices, weights = child(4, return_weights=True)
                self.assertEqual(prices.shape, (3, 4, 4))
                self.assertEqual(weights.shape, (3, 4))
                np.testing.assert_array_equal(prices, child(4))
                expected = self._increment_log_jacobian(child, prices)
                np.testing.assert_allclose(weights, np.exp(expected), rtol=2e-13)

    def test_jacobian_preserves_composition_subclass_and_singular_grid(self):
        sampler = DigitalNetB2(4, seed=7)
        inner = Uniform(sampler, lower_bound=0.2, upper_bound=0.8)
        composed = GeometricBrownianMotion(inner)
        with np.errstate(all="raise"):
            prices, weights = composed(4, return_weights=True)
            np.testing.assert_array_equal(prices, composed(4))
            expected = 0.6**sampler.d * np.exp(self._increment_log_jacobian(composed, prices))
            np.testing.assert_allclose(weights, expected, rtol=2e-13)
            incompatible = GeometricBrownianMotion(Gaussian(sampler))
            with self.assertRaisesRegex(ParameterError, "effective range must be contained"):
                incompatible(4, return_weights=True)

            class CustomGBM(GeometricBrownianMotion):
                def _weight(self, x):
                    return np.full(x.shape[:-1], 2.0)

            custom = CustomGBM(sampler)
            prices, weights = custom(4, return_weights=True)
            np.testing.assert_array_equal(prices, custom(4))
            np.testing.assert_array_equal(weights, np.full(4, 0.5))

        singular = GeometricBrownianMotion(sampler, initial_value=2, t_final=0)
        np.testing.assert_array_equal(singular(4), np.full((4, 4), 2.0))
        with np.errstate(divide="raise"), self.assertRaisesRegex(FloatingPointError, "divide by zero"):
            singular(4, return_weights=True)

    def test_standalone_effective_range(self):
        for decomposition in ("PCA", "Cholesky", "BrownianBridge"):
            with self.subTest(decomposition=decomposition):
                gbm = GeometricBrownianMotion(
                    DigitalNetB2(4, seed=7), decomp_type=decomposition
                )
                bounds = gbm.effective_range
                np.testing.assert_array_equal(bounds, np.tile([0, np.inf], (4, 1)))
                self.assertFalse(bounds.flags.writeable)
        singular = GeometricBrownianMotion(DigitalNetB2(2, seed=7), t_final=0)
        self.assertIsNone(singular.effective_range)
        composed = GeometricBrownianMotion(Uniform(DigitalNetB2(2, seed=7)))
        self.assertIsNone(composed.effective_range)
        self.assertIsNone(BrownianMotion(DigitalNetB2(2, seed=7)).effective_range)

    def test_weight_preserves_batch_shape_and_positive_reference(self):
        gbm = GeometricBrownianMotion(
            DigitalNetB2(3, seed=7), initial_value=30, drift=0.05, diffusion=0.25
        )
        single_path = np.full(gbm.d, 30.0)
        self.assertEqual(gbm._weight(single_path).shape, ())
        for batch_shape in ((), (5,), (2, 5), (2, 3, 5)):
            with self.subTest(batch_shape=batch_shape):
                prices = (
                    single_path if batch_shape == ()
                    else np.linspace(20, 40, np.prod(batch_shape) * gbm.d).reshape(
                        batch_shape + (gbm.d,)
                    )
                )
                reference = scipy.stats.multivariate_normal.pdf(
                    np.log(prices / gbm.initial_value),
                    mean=(gbm.drift - gbm.diffusion / 2) * gbm.time_vec,
                    cov=gbm.diffusion * np.minimum.outer(gbm.time_vec, gbm.time_vec),
                ) / prices.prod(axis=-1)
                weights = gbm._weight(prices)
                self.assertEqual(weights.shape, batch_shape)
                np.testing.assert_allclose(weights, reference, rtol=2e-15)
                log_weights = gbm._log_weight(prices)
                self.assertEqual(log_weights.shape, batch_shape)
                np.testing.assert_allclose(np.exp(log_weights), reference, rtol=2e-15)
                np.testing.assert_allclose(np.exp(log_weights), weights, rtol=2e-15)
        univariate = GeometricBrownianMotion(DigitalNetB2(1, seed=7))
        single_coordinate_paths = np.ones((2, 3, 1))
        self.assertEqual(univariate._weight(single_coordinate_paths).shape, (2, 3))
        log_weights = univariate._log_weight(single_coordinate_paths)
        self.assertEqual(log_weights.shape, (2, 3))
        expected = scipy.stats.lognorm.logpdf(1.0, s=1, scale=np.exp(-0.5))
        np.testing.assert_allclose(log_weights, expected, rtol=2e-15)

    def test_weight_zero_outside_positive_support(self):
        gbm = GeometricBrownianMotion(DigitalNetB2(3, seed=7))
        prices = np.ones((2, 4, 3))
        prices[0, 0] = 0
        prices[0, 1] = -1
        prices[1, 0, 1] = 0
        prices[1, 1, 2] = -1
        with np.errstate(divide="raise", invalid="raise"):
            weights = gbm._weight(prices)
            invalid_weights = gbm._weight(np.zeros((2, 3)))
            log_weights = gbm._log_weight(prices)
        self.assertEqual(log_weights.shape, (2, 4))
        np.testing.assert_array_equal(log_weights[:, :2], -np.inf)
        np.testing.assert_allclose(np.exp(log_weights[:, 2:]), weights[:, 2:])
        self.assertEqual(weights.shape, (2, 4))
        np.testing.assert_array_equal(weights[:, :2], 0)
        self.assertTrue((weights[:, 2:] > 0).all())
        np.testing.assert_array_equal(invalid_weights, 0)
        np.testing.assert_allclose(
            weights[:, 2:], gbm._weight(prices[:, 2:]), rtol=0, atol=0
        )

    def test_spawn_preserves_price_law_and_custom_grid(self):
        gbm = GeometricBrownianMotion(
            DigitalNetB2(4, seed=7), t_final=2, initial_value=30,
            drift=0.3, diffusion=0.25, decomp_type="BrownianBridge",
            monitoring_times=[0.3, 0.8, 1.4, 2],
        )
        child = gbm.spawn()[0]
        self.assertIsNot(child.discrete_distrib, gbm.discrete_distrib)
        for field in ("initial_value", "drift", "diffusion", "t", "decomp_type"):
            self.assertEqual(getattr(child, field), getattr(gbm, field))
        np.testing.assert_array_equal(child.time_vec, gbm.time_vec)
        np.testing.assert_array_equal(child.monitoring_times, gbm.monitoring_times)
        np.testing.assert_array_equal(child.effective_range, gbm.effective_range)

    def setUp(self):
        """Set up test fixtures with fixed seeds for reproducibility."""
        self.seed = 7

    def test_shape_and_terminal_value_across_samplers(self):
        """Path shape and terminal (last time-step) values are well-defined,
        finite, and positive across LD and IID samplers."""
        n_steps, n_paths = 4, 8
        for sampler_cls in (DigitalNetB2, Lattice, Halton, IIDStdUniform):
            with self.subTest(sampler=sampler_cls.__name__):
                gbm = GeometricBrownianMotion(
                    sampler_cls(n_steps, seed=self.seed),
                    t_final=1, initial_value=100, drift=0.05, diffusion=0.04,
                )
                samples = gbm.gen_samples(n_paths)
                self.assertEqual(samples.shape, (n_paths, n_steps))
                self.assertTrue(np.isfinite(samples).all())
                terminal = samples[..., -1]
                self.assertEqual(terminal.shape, (n_paths,))
                self.assertTrue(np.isfinite(terminal).all() and (terminal > 0).all())

    def test_gbm_basic_output_reproducibility(self):
        """Test that basic GBM sample generation produces expected values with fixed seed."""
        gbm = GeometricBrownianMotion(
            DigitalNetB2(4, seed=self.seed), t_final=2, drift=0.1, diffusion=0.2
        )

        samples = gbm.gen_samples(2)

        # Expected output
        expected_samples = np.array(
            [
                [0.92343761, 1.42069027, 1.30851806, 0.99133819],
                [0.7185916, 0.42028013, 0.42080335, 0.4696196],
            ]
        )

        np.testing.assert_array_almost_equal(
            samples,
            expected_samples,
            decimal=6,
            err_msg="GBM sample generation output changed unexpectedly",
        )

    def test_gbm_mean_computation(self):
        """Test that GBM mean computation produces expected values."""
        gbm = GeometricBrownianMotion(
            DigitalNetB2(4, seed=self.seed),
            t_final=2,
            initial_value=1,
            drift=0.1,
            diffusion=0.2,
        )

        expected_mean = np.array([1.051271096, 1.105170918, 1.161834243, 1.221402758])

        np.testing.assert_array_almost_equal(
            gbm.mean_gbm,
            expected_mean,
            decimal=6,
            err_msg="GBM mean computation changed unexpectedly",
        )

    def test_gbm_covariance_computation(self):
        """Test that GBM covariance computation produces expected values."""
        gbm = GeometricBrownianMotion(
            DigitalNetB2(4, seed=self.seed),
            t_final=2,
            initial_value=1,
            drift=0.1,
            diffusion=0.2,
        )

        # Expected covariance matrix - actual computed values
        expected_cov = np.array(
            [
                [0.116232, 0.122191, 0.128456, 0.135042],
                [0.122191, 0.270422, 0.284287, 0.298862],
                [0.128456, 0.284287, 0.47226, 0.496473],
                [0.135042, 0.298862, 0.496473, 0.733716],
            ]
        )

        np.testing.assert_array_almost_equal(
            gbm.covariance_gbm,
            expected_cov,
            decimal=6,
            err_msg="GBM covariance computation changed unexpectedly",
        )

    def test_gbm_covariance_computation_above_former_loop_threshold(self):
        """test_gbm_covariance_computation only exercises d=4, the branch that was already
        vectorized on develop. _compute_gbm_covariance used to switch to a nested Python loop
        for n>200; this pins the (now sole, for every n) broadcasted implementation at n=252, a
        trading year and the default throughout demos/GBM/gbm_demo.ipynb, via symmetry plus a
        closed-form spot check at a few (i, j) pairs."""
        n = 252
        gbm = GeometricBrownianMotion(
            DigitalNetB2(n, seed=self.seed),
            t_final=1,
            initial_value=100,
            drift=0.05,
            diffusion=0.04,
        )
        cov = gbm.covariance_gbm
        self.assertEqual(cov.shape, (n, n))
        np.testing.assert_array_almost_equal(
            cov, cov.T, err_msg="GBM covariance must be symmetric"
        )

        t = gbm.time_vec
        S0_sq = gbm.initial_value**2
        for i, j in [(0, 0), (0, n - 1), (n // 2, n - 1), (n - 1, n - 1)]:
            t_min = min(t[i], t[j])
            expected = S0_sq * np.exp(gbm.drift * (t[i] + t[j])) * (
                np.exp(gbm.diffusion * t_min) - 1
            )
            self.assertAlmostEqual(
                cov[i, j],
                expected,
                places=6,
                msg=f"GBM covariance[{i},{j}] does not match the closed form",
            )

    def test_gbm_weight_specific_values(self):
        """Test that PDF weight computation produces expected values for specific inputs."""
        gbm = GeometricBrownianMotion(
            DigitalNetB2(4, seed=self.seed),
            t_final=1,
            initial_value=1,
            drift=0.05,
            diffusion=0.1,
        )

        # Test with specific known samples
        test_samples = np.array([[1.0, 1.05, 1.1, 1.15], [0.9, 0.95, 1.0, 1.05]])

        weights = gbm._weight(test_samples)

        # Expected weights - actual computed values
        expected_weights = np.array([26.782039, 30.850616])

        np.testing.assert_array_almost_equal(
            weights,
            expected_weights,
            decimal=6,
            err_msg="GBM weight computation changed unexpectedly",
        )

    def test_transform_specific_inputs(self):
        """Test _transform method with specific uniform inputs."""
        gbm = GeometricBrownianMotion(
            DigitalNetB2(4, seed=self.seed),
            t_final=1,
            drift=0.1,
            diffusion=0.2,
            initial_value=2.0,
        )

        # Specific uniform inputs
        uniform_inputs = np.array([[0.1, 0.3, 0.7, 0.9], [0.5, 0.5, 0.5, 0.5]])

        transformed = gbm._transform(uniform_inputs)

        # Expected transformed values - actual computed values
        expected_transformed = np.array(
            [[1.73828, 1.166842, 1.297715, 1.24253], [2.0, 2.0, 2.0, 2.0]]
        )

        np.testing.assert_array_almost_equal(
            transformed,
            expected_transformed,
            decimal=6,
            err_msg="Transform method output changed unexpectedly",
        )

    def test_setup_lognormal_distribution_properties(self):
        """Test that _setup_lognormal_distribution creates correct log-space distribution."""
        gbm = GeometricBrownianMotion(
            DigitalNetB2(4, seed=self.seed),
            t_final=2,
            initial_value=1,
            drift=0.1,
            diffusion=0.2,
        )

        # Access log_mvn_scipy to trigger setup
        log_mvn = gbm.log_mvn_scipy

        # Test log-space mean: (drift - 0.5*diffusion) * time_vec
        expected_log_mean = (0.1 - 0.5 * 0.2) * gbm.time_vec
        np.testing.assert_array_almost_equal(
            log_mvn.mean,
            expected_log_mean,
            decimal=10,
            err_msg="Log-space mean computation in lognormal setup changed unexpectedly",
        )

        # Test log-space covariance structure: diffusion * min(t_i, t_j)
        expected_log_cov = 0.2 * np.minimum.outer(gbm.time_vec, gbm.time_vec)
        np.testing.assert_array_almost_equal(
            log_mvn.cov,
            expected_log_cov,
            decimal=10,
            err_msg="Log-space covariance computation in lognormal setup changed unexpectedly",
        )

    def test_lognormal_distribution_pdf_consistency(self):
        """Test that the lognormal distribution PDF is mathematically consistent."""
        gbm = GeometricBrownianMotion(
            DigitalNetB2(4, seed=self.seed),
            t_final=1,
            initial_value=2,
            drift=0.05,
            diffusion=0.1,
        )

        # Test with a known sample
        test_sample = np.array([[2.1, 2.15, 2.2, 2.25]])
        gbm_weight = gbm._weight(test_sample)[0]

        # Manually compute using log transformation
        log_sample = np.log(test_sample / gbm.initial_value).flatten()
        normal_pdf = gbm.log_mvn_scipy.pdf(log_sample)
        jacobian = 1.0 / test_sample.prod()
        manual_weight = normal_pdf * jacobian

        np.testing.assert_almost_equal(
            gbm_weight,
            manual_weight,
            decimal=10,
            err_msg="Lognormal PDF computation inconsistency detected",
        )

    def test_lognormal_setup_lazy_loading(self):
        """Test that lognormal distribution setup works with lazy loading."""
        # Test with lazy_load=True (default)
        gbm_lazy = GeometricBrownianMotion(
            DigitalNetB2(3, seed=self.seed),
            t_final=1,
            drift=0.1,
            diffusion=0.2,
            lazy_load=True,
        )
        self.assertIsNone(gbm_lazy._log_mvn_scipy_cache)
        log_mvn = gbm_lazy.log_mvn_scipy
        self.assertIsNotNone(gbm_lazy._log_mvn_scipy_cache)

        # Test with lazy_load=False
        gbm_eager = GeometricBrownianMotion(
            DigitalNetB2(3, seed=self.seed),
            t_final=1,
            drift=0.1,
            diffusion=0.2,
            lazy_load=False,
        )
        self.assertIsNotNone(gbm_eager._log_mvn_scipy_cache)

    def test_legacy_positional_arguments(self):
        """A pre-existing positional call (..., decomp_type, lazy_load,
        lazy_decomp) must land on the same parameters as its keyword
        equivalent: monitoring_times was added keyword-only specifically
        so inserting it does not shift any positional argument.
        """
        positional = GeometricBrownianMotion(
            DigitalNetB2(4, seed=self.seed), 1, 100, 0.05, 0.04, "PCA", False, False,
        )
        keyword = GeometricBrownianMotion(
            DigitalNetB2(4, seed=self.seed),
            t_final=1, initial_value=100, drift=0.05, diffusion=0.04,
            decomp_type="PCA", lazy_load=False, lazy_decomp=False,
        )
        self.assertFalse(positional.lazy_load)
        self.assertFalse(positional.lazy_decomp)
        self.assertEqual(positional.lazy_load, keyword.lazy_load)
        self.assertEqual(positional.lazy_decomp, keyword.lazy_decomp)
        np.testing.assert_array_equal(positional.time_vec, keyword.time_vec)


class TestAcceptanceRejection(unittest.TestCase):
    """Unit tests for AcceptanceRejection and AcceptanceRejectionReal."""

    def setUp(self):
        from qmcpy import AcceptanceRejection, AcceptanceRejectionReal
        from scipy.stats import norm
        self.AcceptanceRejection = AcceptanceRejection
        self.AcceptanceRejectionReal = AcceptanceRejectionReal
        self.norm = norm
        self.seed = 7

        def psi(x): return 2 * x[:, 0]
        self.psi = psi

        def psi_real(z): return norm.pdf(z[:, 0], loc=0, scale=1)
        def H(z): return norm.pdf(z[:, 0], loc=0, scale=2)
        self.psi_real = psi_real
        self.H = H
        self.inv_cdfs = [lambda u: norm.ppf(u, loc=0, scale=2)]

    def _make_ar(self, seed=None):
        seed = seed if seed is not None else self.seed
        return self.AcceptanceRejection(
            DigitalNetB2(dimension=2, seed=seed),
            self.psi, upper_bound=2., density_integral=1.
        )

    def _make_ar_real(self, seed=None):
        seed = seed if seed is not None else self.seed
        return self.AcceptanceRejectionReal(
            DigitalNetB2(dimension=2, seed=seed),
            self.psi_real,
            inv_cdfs=self.inv_cdfs,
            H_func=self.H,
            upper_bound=2., density_integral=1.
        )

    # --- AcceptanceRejection tests ---

    def test_basic_shape(self):
        """gen_samples(n=64) returns shape (64, 1)."""
        samples = self._make_ar().gen_samples(n=64, warn=False)
        self.assertEqual(samples.shape, (64, 1))

    def test_samples_in_unit_interval(self):
        """All accepted samples lie in [0, 1]."""
        samples = self._make_ar().gen_samples(n=256, warn=False)
        self.assertTrue((samples >= 0).all() and (samples <= 1).all())

    def test_mean_convergence(self):
        """Sample mean should be close to the true mean of 2/3."""
        samples = self._make_ar().gen_samples(n=1024, warn=False)
        self.assertAlmostEqual(samples.mean(), 2/3, delta=0.05)

    def test_return_weights(self):
        """return_weights=True gives samples and positive weights of correct shape."""
        s, w = self._make_ar().gen_samples(n=64, return_weights=True, warn=False)
        self.assertEqual(s.shape, (64, 1))
        self.assertEqual(w.shape, (64,))
        self.assertTrue(np.all(w > 0))

    def test_continued_sampling_matches_single_call(self):
        """Two batches via n_min/n_max equal one single call."""
        m1 = self._make_ar()
        b1 = m1.gen_samples(n_min=0, n_max=8)
        b2 = m1.gen_samples(n_min=8, n_max=16)

        m2 = self._make_ar()
        all_at_once = m2.gen_samples(n_min=0, n_max=16)

        np.testing.assert_array_almost_equal(
            np.concatenate([b1, b2]), all_at_once
        )

    def test_n_resets_driver(self):
        """Calling gen_samples(n=8) twice gives same result (driver resets)."""
        m = self._make_ar()
        s1 = m.gen_samples(n=8)
        s2 = m.gen_samples(n=8)
        np.testing.assert_array_equal(s1, s2)

    def test_n_max_without_n_min(self):
        """Calling with only n_max (no n_min) works and returns correct shape."""
        s = self._make_ar().gen_samples(n_max=64, warn=False)
        self.assertEqual(s.shape, (64, 1))

    def test_error_n_min_without_prior_call(self):
        """n_min > 0 without a prior call raises ParameterError."""
        m = self._make_ar()
        with self.assertRaises(ParameterError):
            m.gen_samples(n_min=4, n_max=8)

    def test_error_invalid_upper_bound(self):
        """upper_bound <= 0 raises ParameterError."""
        with self.assertRaises(ParameterError):
            self.AcceptanceRejection(
                DigitalNetB2(dimension=2, seed=self.seed),
                self.psi, upper_bound=0., density_integral=1.
            )

    def test_error_invalid_density_integral(self):
        """density_integral <= 0 raises ParameterError."""
        with self.assertRaises(ParameterError):
            self.AcceptanceRejection(
                DigitalNetB2(dimension=2, seed=self.seed),
                self.psi, upper_bound=2., density_integral=0.
            )

    def test_error_sampler_dimension_too_small(self):
        """Sampler dimension < 2 raises ParameterError."""
        with self.assertRaises(ParameterError):
            self.AcceptanceRejection(
                DigitalNetB2(dimension=1, seed=self.seed),
                self.psi, upper_bound=2., density_integral=1.
            )

    # --- AcceptanceRejectionReal tests ---

    def test_real_basic_shape(self):
        """AcceptanceRejectionReal gen_samples(n=64) returns shape (64, 1)."""
        samples = self._make_ar_real().gen_samples(n=64, warn=False)
        self.assertEqual(samples.shape, (64, 1))

    def test_real_mean_and_std(self):
        """Sample mean and std should be close to N(0,1) values."""
        samples = self._make_ar_real().gen_samples(n=512, warn=False)
        self.assertAlmostEqual(samples.mean(), 0.0, delta=0.1)
        self.assertAlmostEqual(samples.std(), 1.0, delta=0.1)

    def test_real_continued_sampling_shapes(self):
        """AcceptanceRejectionReal continued sampling returns correct shapes."""
        m = self._make_ar_real()
        b1 = m.gen_samples(n_min=0, n_max=8)
        b2 = m.gen_samples(n_min=8, n_max=16)
        self.assertEqual(b1.shape, (8, 1))
        self.assertEqual(b2.shape, (8, 1))

    def test_real_error_n_min_without_prior_call(self):
        """AcceptanceRejectionReal n_min > 0 without prior call raises ParameterError."""
        m = self._make_ar_real()
        with self.assertRaises(ParameterError):
            m.gen_samples(n_min=8, n_max=16)

    def test_real_error_inv_cdfs_length_mismatch(self):
        """inv_cdfs length != target_dim raises ParameterError."""
        with self.assertRaises(ParameterError):
            self.AcceptanceRejectionReal(
                DigitalNetB2(dimension=2, seed=self.seed),
                self.psi_real,
                inv_cdfs=[],  # wrong length
                H_func=self.H,
                upper_bound=2., density_integral=1.
            )

class TestPyMC(unittest.TestCase):
    """Unit tests for PyMCWrapper"""

    def setUp(self):
        import pymc
        self.models = []
        # define models for tests
        with pymc.Model() as normal_model:
            x = pymc.Normal("x", mu=0.0, sigma=1.0)
        self.models.append({"model": normal_model, "dims":1, "name": "normal", "mean": 0.0})

        nu = 5.0
        with pymc.Model() as t_model:
            s = pymc.ChiSquared("s", nu=nu)
            x = pymc.Normal("x", mu=0.0, sigma=pymc.math.sqrt(nu/s))
        self.models.append({"model": t_model, "dims": 2, "name": "t_dist", "mean": [5.0, 0.0]})

        with pymc.Model() as observed_t_model:
            s = pymc.ChiSquared("s", nu=nu)
            x = pymc.Normal("x", mu=0.0, sigma=pymc.math.sqrt(nu/s), observed=np.ones(3))
        self.models.append({"model": observed_t_model, "dims": 4, "name": "observed_t_dist",
                            "mean": [5.0, 0.0, 0.0, 0.0]})
        self.seed = 7

    def _make_sampler(self, dims, seed=None):
        seed = seed if seed is not None else self.seed
        return DigitalNetB2(dimension=dims, seed=seed)

    def _make_pymcwrapper(self, model_dict):
        from qmcpy import PyMCWrapper
        return PyMCWrapper(self._make_sampler(model_dict["dims"]), model_dict["model"])

    # --- PyMCWrapper tests ---

    def test_basic_shape(self):
        """gen_samples(n=64) returns correct shape (64, dims)."""
        for model_dict in self.models:
            with self.subTest(name=model_dict["name"]):
                samples = self._make_pymcwrapper(model_dict).gen_samples(n=64, warn=False)
                self.assertEqual(samples.shape, (64, model_dict["dims"]))

    def test_mean_convergence(self):
        """Sample mean should be close to the true mean of 0.0."""
        for model_dict in self.models:
            with self.subTest(name=model_dict["name"]):
                if model_dict["mean"] is not None:
                    samples = self._make_pymcwrapper(model_dict).gen_samples(2**10, warn=False)
                    np.testing.assert_allclose(samples.mean(0), model_dict["mean"], atol=0.05)
                    # self.assertAlmostEqual(samples.mean(0), model_dict["mean"], delta=0.05)

    def test_return_weights(self):
        """return_weights=True gives samples and positive weights of correct shape."""
        for model_dict in self.models:
            with self.subTest(name=model_dict["name"]):
                m = self._make_pymcwrapper(model_dict)
                s, w = m.gen_samples(n=64, return_weights=True, warn=False)
                self.assertEqual(s.shape, (64, model_dict["dims"]))
                self.assertEqual(w.shape, (64,))
                self.assertTrue(np.all(w > 0))

    def test_continued_sampling_matches_single_call(self):
        """Two batches via n_min/n_max equal one single call."""
        for model_dict in self.models:
            with self.subTest(name=model_dict["name"]):
                m1 = self._make_pymcwrapper(model_dict)
                b1 = m1.gen_samples(n_min=0, n_max=8)
                b2 = m1.gen_samples(n_min=8, n_max=16)

                m2 = self._make_pymcwrapper(model_dict)
                all_at_once = m2.gen_samples(n_min=0, n_max=16)

                np.testing.assert_array_almost_equal(
                    np.concatenate([b1, b2]), all_at_once
                )

    def test_n_resets_driver(self):
        """Calling gen_samples(n=8) twice gives same result (driver resets)."""
        for model_dict in self.models:
            with self.subTest(name=model_dict["name"]):
                m = self._make_pymcwrapper(model_dict)
                s1 = m.gen_samples(n=8)
                s2 = m.gen_samples(n=8)
                np.testing.assert_array_equal(s1, s2)

    def test_error_invalid_dimension(self):
        """wrong sampler dimension raises DimensionError."""
        from qmcpy import PyMCWrapper
        for model_dict in self.models:
            with self.subTest(name=model_dict["name"]):
                with self.assertRaises(DimensionError):
                    PyMCWrapper(
                        DigitalNetB2(dimension=10, seed=self.seed),
                        model_dict["model"] 
                    )

    def test_replications(self):
        """replications work as expected"""
        from qmcpy import PyMCWrapper
        for model_dict in self.models:
            with self.subTest(name=model_dict["name"]):
                m = PyMCWrapper(DigitalNetB2(dimension=model_dict["dims"], replications=2, seed=self.seed), model_dict["model"])
                s = m.gen_samples(n=8)
                self.assertEqual(s.shape, (2, 8, model_dict["dims"]))

if __name__ == "__main__":
    unittest.main()
