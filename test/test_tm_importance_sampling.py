from decimal import Decimal, localcontext
from math import inf, log, nextafter
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import ndtr, ndtri

from qmcpy import (
    BrownianMotion,
    CustomFun,
    DigitalNetB2,
    Gaussian,
    GeometricBrownianMotion,
    ImportanceSampling,
    Kumaraswamy,
    Lebesgue,
    Uniform,
)
from qmcpy.util import DimensionError, ParameterError


class TestImportanceSampling(unittest.TestCase):

    def test_gbm_price_samples_weights_and_replications(self):
        for replications in (None, 3):
            with self.subTest(replications=replications):
                sampler = DigitalNetB2(4, seed=7, replications=replications)
                target = GeometricBrownianMotion(
                    sampler, initial_value=30, drift=0.05, diffusion=0.25
                )
                proposal = GeometricBrownianMotion(
                    sampler, initial_value=30, drift=0.30, diffusion=0.25
                )
                importance = ImportanceSampling(target, proposal)
                samples, weights = importance(16, return_weights=True)
                self.assertEqual(weights.shape, samples.shape[:-1])
                self.assertTrue(np.isfinite(weights).all())
                np.testing.assert_allclose(
                    weights, target._weight(samples) / proposal._weight(samples), rtol=2e-15
                )
                child = importance.spawn()[0]
                self.assertIsInstance(child.target, GeometricBrownianMotion)
                self.assertEqual(child.proposal.drift, 0.30)
                self.assertTrue(np.isfinite(child(8, return_weights=True)[1]).all())
                with self.assertRaisesRegex(ParameterError, "cannot be used as a sampler"):
                    GeometricBrownianMotion(importance)
                with self.assertRaisesRegex(ParameterError, "cannot be the target"):
                    ImportanceSampling(importance, proposal)
                with self.assertRaisesRegex(ParameterError, "cannot be the proposal"):
                    ImportanceSampling(target, importance)


    def test_gbm_tail_weights_and_mixed_batches(self):
        # Repeating a quantile across a Cholesky grid gives a terminal
        # Brownian value of sqrt(d) * ndtri(u), even for moderate input tails.
        d = 25
        theta = 38.0
        sampler = DigitalNetB2(d, seed=7, replications=2)
        common = dict(initial_value=100, diffusion=0.005**2, decomp_type="Cholesky")
        target = GeometricBrownianMotion(sampler, drift=0.05, **common)
        proposal = GeometricBrownianMotion(sampler, drift=0.24, **common)
        importance = ImportanceSampling(target, proposal)
        log_ratios = np.array([-700.0, -722.0, 708.0])
        uniforms = ndtr(-(log_ratios + theta**2 / 2) / (theta * np.sqrt(d)))
        points = np.broadcast_to(uniforms[:, None], (2, 3, d))
        expected = np.array([float(Decimal.from_float(x).exp()) for x in log_ratios])
        self.assertLess(expected[1], np.finfo(float).tiny)
        self.assertGreater(expected[0], np.finfo(float).tiny)
        self.assertGreater(expected[2], 1e307)

        for mode in ("default", "strict"):
            settings = {"all": "raise"} if mode == "strict" else {"all": "warn", "under": "ignore"}
            with self.subTest(mode=mode), np.errstate(**settings):
                previous = np.geterr()
                prices, weights = importance._importance_sampling_transform_r(points)
                self.assertEqual(prices.shape, (2, 3, d))
                self.assertEqual(weights.shape, (2, 3))
                self.assertTrue((np.isfinite(weights) & (weights > 0)).all())
                self.assertEqual(np.geterr(), previous)
                for u in (1e-14, 0.9):
                    with self.subTest(uniform=u):
                        mixed = np.stack([points[0, :2], [points[1, 1], np.full(d, u)]])
                        prices = proposal._transform(mixed)
                        self.assertTrue((np.isfinite(prices) & (prices > 0)).all())
                        log_target = target._log_weight(prices)
                        log_proposal = proposal._log_weight(prices)
                        self.assertTrue(np.isfinite(log_target).all())
                        self.assertTrue(np.isfinite(log_proposal).all())
                        expected_log_ratio = -theta * np.sqrt(d) * ndtri(u) - theta**2 / 2
                        self.assertAlmostEqual(log_target[1, 1] - log_proposal[1, 1], expected_log_ratio, places=8)
                        if u == 1e-14:
                            self.assertGreater(expected_log_ratio, log(np.finfo(float).max))
                        else:
                            self.assertLess(expected_log_ratio, -1075 * log(2))
                        with self.assertRaisesRegex(ParameterError, "GBM importance weight.*better overlap"):
                            importance._importance_sampling_transform_r(mixed)
                        self.assertEqual(np.geterr(), previous)
            np.testing.assert_allclose(weights[:, ::2], np.tile(expected[::2], (2, 1)), rtol=3e-12, atol=0)
            np.testing.assert_allclose(weights[:, 1], expected[1], rtol=3e-10, atol=0)

    def test_gbm_weight_float64_boundaries(self):
        sampler = DigitalNetB2(1, seed=7)
        target = GeometricBrownianMotion(sampler)
        proposal = GeometricBrownianMotion(sampler)
        importance = ImportanceSampling(target, proposal)
        with localcontext() as context:
            context.prec = 80
            log_half_smallest = float((-1075 * Decimal(2).ln()))
        log_largest = log(np.finfo(float).max)
        for exponent in (
            nextafter(log_half_smallest, -inf), nextafter(log_half_smallest, inf),
            nextafter(log_largest, -inf), nextafter(log_largest, inf),
        ):
            reference = float(Decimal.from_float(exponent).exp())
            with (
                self.subTest(exponent=exponent),
                patch.object(target, "_log_weight", return_value=np.array([0.0, exponent])),
                patch.object(proposal, "_log_weight", return_value=np.zeros(2)),
                np.errstate(all="raise"),
            ):
                previous = np.geterr()
                points = np.full((2, 1), 0.5)
                if reference == 0 or not np.isfinite(reference):
                    with self.assertRaisesRegex(ParameterError, "GBM importance weight"):
                        importance._importance_sampling_transform_r(points)
                else:
                    _, weights = importance._importance_sampling_transform_r(points)
                    self.assertEqual(weights[0], 1.0)
                    if exponent < 0:
                        self.assertEqual(weights[1], float.fromhex("0x0.0000000000001p-1022"))
                    else:
                        self.assertAlmostEqual(weights[1] / reference, 1.0, places=14)
                self.assertEqual(np.geterr(), previous)

    def test_gbm_weights_reject_log_ratio_subtraction_overflow(self):
        sampler = DigitalNetB2(1, seed=7)
        target = GeometricBrownianMotion(sampler)
        proposal = GeometricBrownianMotion(sampler)
        importance = ImportanceSampling(target, proposal)
        for value in (np.finfo(float).max, -np.finfo(float).max):
            for settings in ({"all": "warn", "under": "ignore"}, {"all": "raise"}):
                with (
                    self.subTest(value=value, settings=settings),
                    patch.object(target, "_log_weight", return_value=np.array([0.0, value])),
                    patch.object(proposal, "_log_weight", return_value=np.array([0.0, -value])),
                    np.errstate(**settings),
                ):
                    previous = np.geterr()
                    with self.assertRaisesRegex(ParameterError, "GBM importance weight"):
                        importance._importance_sampling_transform_r(np.full((2, 1), 0.5))
                    self.assertEqual(np.geterr(), previous)

    def test_gbm_weighted_empty_samples(self):
        for replications, shape in ((None, (0,)), (2, (2, 0))):
            with self.subTest(replications=replications), np.errstate(all="raise"):
                sampler = DigitalNetB2(1, seed=7, replications=replications)
                measure = GeometricBrownianMotion(sampler)
                paths, weights = ImportanceSampling(measure, measure)(0, return_weights=True)
                self.assertEqual(paths.shape, shape + (1,))
                self.assertEqual(weights.shape, shape)

    def test_gbm_weights_reject_unrepresentable_prices(self):
        sampler = DigitalNetB2(4, seed=7)
        target = GeometricBrownianMotion(sampler)
        proposal = GeometricBrownianMotion(sampler, drift=-1000)
        importance = ImportanceSampling(target, proposal)
        prices = proposal(8)
        self.assertTrue((prices[..., -1] == 0).all())
        np.testing.assert_array_equal(importance(8), prices)
        with self.assertRaisesRegex(ParameterError, "finite, positive proposal prices"):
            importance(8, return_weights=True)

    def test_gbm_weights_reject_numerically_singular_covariance(self):
        sampler = DigitalNetB2(4, seed=7)
        grid = dict(
            decomp_type="BrownianBridge",
            monitoring_times=[0.2, 0.2 + 1e-12, 0.7, 1.0],
        )
        target = GeometricBrownianMotion(sampler, **grid)
        for lazy_load in (True, False):
            with self.subTest(lazy_load=lazy_load):
                proposal = GeometricBrownianMotion(
                    sampler, drift=0.3, lazy_load=lazy_load, **grid
                )
                prices = proposal(8)
                self.assertTrue((np.isfinite(prices) & (prices > 0)).all())
                importance = ImportanceSampling(target, proposal)
                np.testing.assert_array_equal(importance(8), prices)
                with self.assertRaisesRegex(ParameterError, "covariance is numerically singular"):
                    proposal._log_weight(prices)
                with self.assertRaisesRegex(ParameterError, "covariance is numerically singular"):
                    importance(8, return_weights=True)

    def test_sampling_delegates_to_proposal(self):
        proposal = Uniform(
            DigitalNetB2(2, seed=7),
            lower_bound=[-1, 2],
            upper_bound=[2, 6],
        )
        target = Uniform(
            proposal.discrete_distrib,
            lower_bound=[-0.5, 2.5],
            upper_bound=[1, 5],
        )
        importance_sampling = ImportanceSampling(
            target=target,
            proposal=proposal,
        )
        x = np.array([[0.1, 0.25], [0.5, 0.75], [0.9, 0.4]])

        samples = importance_sampling._jacobian_transform_r(
            x,
            return_weights=False,
        )
        samples_with_weights, jacobians = (
            importance_sampling._jacobian_transform_r(
                x,
                return_weights=True,
            )
        )
        expected_samples, expected_jacobians = proposal._jacobian_transform_r(
            x,
            return_weights=True,
        )

        np.testing.assert_allclose(samples, expected_samples)
        np.testing.assert_allclose(samples_with_weights, expected_samples)
        np.testing.assert_allclose(jacobians, expected_jacobians)

    def test_importance_weights_match_old_integrand_formula(self):
        proposal = Uniform(
            DigitalNetB2(2, seed=7),
            lower_bound=[-1, 2],
            upper_bound=[2, 6],
        )
        target = Uniform(
            proposal.discrete_distrib,
            lower_bound=[-0.5, 2.5],
            upper_bound=[1, 5],
        )
        importance_sampling = ImportanceSampling(
            target=target,
            proposal=proposal,
        )
        x = np.array([[0.1, 0.25], [0.5, 0.75], [0.9, 0.4]])

        # A similarly named method on another measure does not opt it in.
        with (
            patch.object(target, "_log_weight", create=True) as target_log_weight,
            patch.object(proposal, "_log_weight", create=True) as proposal_log_weight,
        ):
            samples, importance_weights = (
                importance_sampling._importance_sampling_transform_r(x)
            )
        target_log_weight.assert_not_called()
        proposal_log_weight.assert_not_called()
        expected_samples, proposal_jacobians = (
            proposal._jacobian_transform_r(x, return_weights=True)
        )
        expected_weights = (
            target._weight(expected_samples)
            * proposal_jacobians
            / proposal.discrete_distrib.pdf(x)
        )

        np.testing.assert_allclose(samples, expected_samples)
        np.testing.assert_allclose(importance_weights, expected_weights)
        self.assertTrue((expected_weights == 0).any())
        np.testing.assert_array_equal(importance_weights == 0, expected_weights == 0)

    def test_generic_weighted_integrand_retains_numpy_multiplication(self):
        sampler = DigitalNetB2(1, seed=7)
        target = Uniform(sampler, lower_bound=0, upper_bound=1)
        proposal = Uniform(sampler, lower_bound=0, upper_bound=2)
        integrand = CustomFun(
            ImportanceSampling(target, proposal),
            lambda paths: np.where(paths[..., 0] < 0.5, np.finfo(float).max, 1.0),
        )
        points = np.array([[0.1], [0.35], [0.75]])
        with np.errstate(over="warn"), self.assertWarnsRegex(RuntimeWarning, "overflow"):
            np.testing.assert_array_equal(integrand.f(points), [np.inf, 2.0, 0.0])
        with np.errstate(over="raise"), self.assertRaisesRegex(FloatingPointError, "overflow"):
            integrand.f(points)

    def test_public_sample_weight_semantics_and_replications(self):
        for replications in (None, 2):
            with self.subTest(replications=replications):
                proposal = Uniform(
                    DigitalNetB2(1, seed=7, replications=replications)
                )
                target = Uniform(
                    proposal.discrete_distrib,
                    lower_bound=0.25,
                    upper_bound=0.75,
                )
                importance_sampling = ImportanceSampling(
                    target=target,
                    proposal=proposal,
                )
                x = proposal.discrete_distrib.gen_samples(4)
                expected_samples, expected_weights = (
                    importance_sampling._importance_sampling_transform_r(x)
                )

                samples = importance_sampling.gen_samples(4)
                weighted_samples, weights = importance_sampling.gen_samples(
                    4,
                    return_weights=True,
                )

                np.testing.assert_allclose(samples, expected_samples)
                np.testing.assert_allclose(weighted_samples, expected_samples)
                np.testing.assert_allclose(weights, expected_weights)
                expected_sample_shape = (
                    (4, 1) if replications is None else (replications, 4, 1)
                )
                expected_weight_shape = (
                    (4,) if replications is None else (replications, 4)
                )
                self.assertEqual(samples.shape, expected_sample_shape)
                self.assertEqual(weights.shape, expected_weight_shape)
                self.assertTrue(np.isfinite(samples).all())
                self.assertTrue(np.isfinite(weights).all())

        with self.assertRaises(AssertionError):
            importance_sampling.gen_samples(4, return_weights=1)

    def test_spawn_preserves_standalone_target_and_proposal(self):
        proposal = Gaussian(
            DigitalNetB2(1, seed=7),
            mean=1,
            covariance=2,
        )
        target = Gaussian(
            proposal.discrete_distrib,
            mean=0,
            covariance=1 / 2,
        )
        importance_sampling = ImportanceSampling(
            target=target,
            proposal=proposal,
        )

        spawned = importance_sampling.spawn(s=2, dimensions=[1, 2])

        self.assertEqual([measure.d for measure in spawned], [1, 2])
        for measure in spawned:
            self.assertIsInstance(measure.target, Gaussian)
            self.assertIsInstance(measure.proposal, Gaussian)
            np.testing.assert_array_equal(measure.target.mu, np.zeros(measure.d))
            np.testing.assert_array_equal(
                measure.target.covariance,
                np.eye(measure.d) / 2,
            )
            np.testing.assert_array_equal(measure.proposal.mu, np.ones(measure.d))
            np.testing.assert_array_equal(
                measure.proposal.covariance,
                np.eye(measure.d) * 2,
            )
            expected_range = np.array([[-np.inf, np.inf]])
            np.testing.assert_array_equal(
                measure.target.range,
                expected_range,
            )
            np.testing.assert_array_equal(
                measure.proposal.range,
                expected_range,
            )
            np.testing.assert_array_equal(measure.domain, measure.proposal.domain)
            np.testing.assert_array_equal(measure.range, measure.proposal.range)
            x = np.tile(np.array([[0.25], [0.5], [0.75]]), (1, measure.d))
            samples, weights = measure._importance_sampling_transform_r(x)
            self.assertEqual(samples.shape, (3, measure.d))
            self.assertEqual(weights.shape, (3,))
            self.assertTrue(np.isfinite(samples).all())
            self.assertTrue(np.isfinite(weights).all())

    def test_spawn_preserves_wrapped_target(self):
        proposal = Uniform(
            DigitalNetB2(1, seed=7),
            lower_bound=-2,
            upper_bound=2,
        )
        target = Lebesgue(proposal)
        importance_sampling = ImportanceSampling(
            target=target,
            proposal=proposal,
        )

        spawned = importance_sampling.spawn(s=1, dimensions=2)[0]

        self.assertEqual(spawned.d, 2)
        self.assertIsInstance(spawned.target, Lebesgue)
        self.assertIsInstance(spawned.proposal, Uniform)
        self.assertIsInstance(spawned.target.transform, Uniform)
        expected_range = np.array([[-2, 2], [-2, 2]])
        np.testing.assert_array_equal(spawned.target.range, expected_range)
        np.testing.assert_array_equal(
            spawned.target.transform.range,
            expected_range,
        )
        np.testing.assert_array_equal(spawned.proposal.a, [-2, -2])
        np.testing.assert_array_equal(spawned.proposal.b, [2, 2])
        np.testing.assert_array_equal(spawned.proposal.range, expected_range)
        x = np.tile(np.array([[0.25], [0.5], [0.75]]), (1, spawned.d))
        samples, weights = spawned._importance_sampling_transform_r(x)
        self.assertEqual(samples.shape, (3, 2))
        self.assertEqual(weights.shape, (3,))
        self.assertTrue(np.isfinite(samples).all())
        self.assertTrue(np.isfinite(weights).all())

    def test_target_support_must_be_contained_in_proposal_support(self):
        proposal = Uniform(
            DigitalNetB2(1, seed=7),
            lower_bound=0.25,
            upper_bound=0.75,
        )
        wider_target = Uniform(
            proposal.discrete_distrib,
            lower_bound=0,
            upper_bound=1,
        )

        with self.assertRaisesRegex(
            ParameterError,
            "target support must be contained within proposal effective range",
        ):
            ImportanceSampling(
                target=wider_target,
                proposal=proposal,
            )

        contained_target = Uniform(
            proposal.discrete_distrib,
            lower_bound=0.3,
            upper_bound=0.7,
        )
        importance_sampling = ImportanceSampling(
            target=contained_target,
            proposal=proposal,
        )
        self.assertIs(importance_sampling.target, contained_target)
        self.assertIs(importance_sampling.proposal, proposal)

    def test_certified_composed_proposal_support_validation(self):
        inner = Uniform(
            DigitalNetB2(1, seed=7),
            lower_bound=0.25,
            upper_bound=0.75,
        )
        proposal = Uniform(
            inner,
            lower_bound=0.25,
            upper_bound=0.75,
        )
        contained_target = Uniform(
            proposal.discrete_distrib,
            lower_bound=0.4,
            upper_bound=0.6,
        )

        importance_sampling = ImportanceSampling(
            target=contained_target,
            proposal=proposal,
        )

        np.testing.assert_array_equal(proposal.range, [[0.25, 0.75]])
        np.testing.assert_allclose(proposal.effective_range, [[0.375, 0.625]])
        samples, weights = importance_sampling.gen_samples(
            8, return_weights=True
        )
        self.assertTrue(np.isfinite(samples).all())
        self.assertTrue(np.isfinite(weights).all())

        target_outside_effective_range = Uniform(
            proposal.discrete_distrib,
            lower_bound=0.3,
            upper_bound=0.7,
        )
        with self.assertRaisesRegex(
            ParameterError,
            "target support must be contained within proposal effective range",
        ):
            ImportanceSampling(
                target=target_outside_effective_range,
                proposal=proposal,
            )

    def test_unknown_composed_proposal_is_rejected(self):
        proposal = Gaussian(
            Uniform(
                DigitalNetB2(2, seed=7),
                lower_bound=0.25,
                upper_bound=0.75,
            ),
            covariance=[[1.0, 0.5], [0.5, 1.0]],
        )
        target = Gaussian(proposal.discrete_distrib)

        self.assertIsNone(proposal.effective_range)
        with self.assertRaisesRegex(
            ParameterError,
            "proposal effective range must be exactly certified",
        ):
            ImportanceSampling(target=target, proposal=proposal)

    def test_composed_brownian_proposal_with_unknown_effective_range_is_rejected(
        self,
    ):
        proposal = BrownianMotion(
            Kumaraswamy(DigitalNetB2(2, seed=7))
        )
        target = Gaussian(
            proposal.discrete_distrib,
            mean=0,
            covariance=1 / 2,
        )

        self.assertIsNone(proposal.effective_range)
        with self.assertRaisesRegex(
            ParameterError,
            "proposal effective range must be exactly certified",
        ):
            ImportanceSampling(target=target, proposal=proposal)

    def test_ordinary_composed_target_is_rejected(self):
        proposal = Uniform(DigitalNetB2(1, seed=7))
        target = Kumaraswamy(Uniform(proposal.discrete_distrib))

        with self.assertRaisesRegex(
            ParameterError,
            "ordinary composed targets are not supported",
        ):
            ImportanceSampling(target=target, proposal=proposal)

    def test_lebesgue_target_accepts_certified_composed_proposal(self):
        proposal = Uniform(
            Uniform(
                DigitalNetB2(1, seed=7),
                lower_bound=0.25,
                upper_bound=0.75,
            ),
            lower_bound=0.25,
            upper_bound=0.75,
        )
        target = Lebesgue(proposal)

        importance_sampling = ImportanceSampling(
            target=target,
            proposal=proposal,
        )
        samples, weights = importance_sampling.gen_samples(
            8, return_weights=True
        )

        np.testing.assert_allclose(target.effective_range, [[0.375, 0.625]])
        self.assertTrue(np.isfinite(samples).all())
        self.assertTrue(np.isfinite(weights).all())

    def test_constructor_and_input_dimension_validation(self):
        one_dimensional = Uniform(DigitalNetB2(1, seed=7))
        two_dimensional = Uniform(DigitalNetB2(2, seed=7))

        with self.assertRaises(ParameterError):
            ImportanceSampling(target=object(), proposal=one_dimensional)
        with self.assertRaises(ParameterError):
            ImportanceSampling(target=one_dimensional, proposal=object())
        with self.assertRaises(DimensionError):
            ImportanceSampling(
                target=one_dimensional,
                proposal=two_dimensional,
            )

        importance_sampling = ImportanceSampling(
            target=one_dimensional,
            proposal=one_dimensional,
        )
        with self.assertRaises(DimensionError):
            importance_sampling._importance_sampling_transform_r(
                np.ones((4, 2))
            )

    def test_importance_sampling_is_terminal(self):
        proposal = Uniform(DigitalNetB2(1, seed=7))
        target = Uniform(
            proposal.discrete_distrib,
            lower_bound=0.25,
            upper_bound=0.75,
        )
        importance_sampling = ImportanceSampling(
            target=target,
            proposal=proposal,
        )

        for outer_measure in (Uniform, Gaussian):
            with self.subTest(outer_measure=outer_measure.__name__):
                with self.assertRaisesRegex(
                    ParameterError,
                    "ImportanceSampling cannot be used as a sampler for another TrueMeasure",
                ):
                    outer_measure(importance_sampling)

        with self.assertRaisesRegex(
            ParameterError,
            "ImportanceSampling cannot be the target of another ImportanceSampling",
        ):
            ImportanceSampling(
                target=importance_sampling,
                proposal=proposal,
            )

        with self.assertRaisesRegex(
            ParameterError,
            "ImportanceSampling cannot be the proposal of another ImportanceSampling",
        ):
            ImportanceSampling(
                target=target,
                proposal=importance_sampling,
            )


if __name__ == "__main__":
    unittest.main()
