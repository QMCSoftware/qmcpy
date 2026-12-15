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
                driver = BrownianMotion(sampler)(16)[..., -1]
                np.testing.assert_allclose(weights, np.exp(-0.5 * driver - 0.125), rtol=2e-15)
                # Separate density evaluations at rounded prices also incur
                # error from two logpdf computations and exponentiations.
                np.testing.assert_allclose(
                    weights, target._weight(samples) / proposal._weight(samples), rtol=1e-14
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
                patch.object(importance, "_gbm_log_ratio", return_value=np.array([0.0, exponent])),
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
        # Opposite finite drifts overflow on subtraction, even though the
        # very short horizon keeps both log locations and prices finite.
        for value in (np.finfo(float).max, -np.finfo(float).max):
            target = GeometricBrownianMotion(sampler, drift=value, t_final=1e-306)
            proposal = GeometricBrownianMotion(sampler, drift=-value, t_final=1e-306)
            importance = ImportanceSampling(target, proposal)
            for settings in ({"all": "warn", "under": "ignore"}, {"all": "raise"}):
                with self.subTest(value=value, settings=settings), np.errstate(**settings):
                    previous = np.geterr()
                    with self.assertRaisesRegex(ParameterError, "GBM importance weight"):
                        importance(2, return_weights=True)
                    self.assertEqual(np.geterr(), previous)

    def test_gbm_subnormal_proposal_prices(self):
        for replications, shape in ((None, (8,)), (2, (2, 8))):
            sampler = DigitalNetB2(1, seed=7, replications=replications)
            params = dict(initial_value=1e-310, diffusion=0.25)
            proposal = GeometricBrownianMotion(sampler, drift=0.05, **params)
            with np.errstate(under="ignore"):
                reference = proposal(8)
            self.assertTrue(((reference > 0) & (reference < np.finfo(float).tiny)).all())
            for target in (
                proposal,
                GeometricBrownianMotion(sampler, drift=0.05, **params),
                GeometricBrownianMotion(sampler, drift=-0.45, **params),
            ):
                measure = ImportanceSampling(target, proposal)
                for mode in ("ignore", "raise"):
                    with self.subTest(replications=replications, drift=target.drift, mode=mode):
                        with np.errstate(under=mode):
                            previous = np.geterr()
                            prices, weights = measure(8, return_weights=True)
                            self.assertEqual(np.geterr(), previous)
                        self.assertEqual(weights.shape, shape)
                        np.testing.assert_array_equal(prices, reference)
                        if target.drift == proposal.drift:
                            np.testing.assert_array_equal(weights, np.ones(shape))
                        else:
                            expected = np.exp(-ndtri(sampler(8)[..., 0]) - 0.5)
                            np.testing.assert_allclose(weights, expected, rtol=2e-15, atol=0)

    def test_gbm_invalid_identity_paths(self):
        sampler = DigitalNetB2(1, seed=7)
        for drift in (-1000, 1000):
            law = GeometricBrownianMotion(sampler, drift=drift)
            with self.subTest(drift=drift), np.errstate(all="raise"):
                previous = np.geterr()
                with self.assertRaisesRegex(ParameterError, "finite, positive proposal prices"):
                    ImportanceSampling(law, law)(8, return_weights=True)
                self.assertEqual(np.geterr(), previous)

    def test_gbm_one_dimensional_latent_ratio(self):
        from scipy.stats import norm

        sampler = DigitalNetB2(1, seed=7)
        z = ndtri(sampler(8)[:, 0])
        # Mixed scalar types can compare equal after downcasting. With very
        # different horizons, the scaled drifts differ by just 0.5.
        for p_args, t_args in (
            (dict(initial_value=np.float32(1.1)), dict(initial_value=1.1)),
            (dict(diffusion=np.float32(0.04)), dict(diffusion=0.04)),
            (dict(drift=0.5, diffusion=0.25), dict(drift=1e20, diffusion=2.5e19, t_final=1e-20)),
        ):
            with self.subTest(proposal=p_args, target=t_args):
                p = GeometricBrownianMotion(sampler, **p_args)
                t = GeometricBrownianMotion(sampler, **t_args)
                vp, vt = float(p.diffusion) * p.t, float(t.diffusion) * t.t
                mp = np.log(float(p.initial_value)) + p.drift * p.t - vp / 2
                mt = np.log(float(t.initial_value)) + t.drift * t.t - vt / 2
                y = mp + np.sqrt(vp) * z
                expected = norm.logpdf(y, mt, np.sqrt(vt)) - norm.logpdf(y, mp, np.sqrt(vp))
                _, weights = ImportanceSampling(t, p)(8, return_weights=True)
                np.testing.assert_allclose(np.log(weights), expected, rtol=0, atol=3e-15)

    def test_gbm_nearby_monitoring_times(self):
        sampler = DigitalNetB2(1, seed=7)
        points = np.array([[0.5]])  # The centered proposal fluctuation is zero.
        up = nextafter(1.0, inf)
        for tp, tt, mu_t, diffusion in (
            (1.0, up, 0.75, 1e-32),
            (up, 1.0, 0.75, 1e-32),
            (1.0, nextafter(1.0, 0.0), 0.75, 1e-32),
            (1.0, up, nextafter(0.75, 0.0), 1e-32),
            (1.0, up, 0.75, 1.5),  # Equal log means isolate the variance term.
        ):
            with self.subTest(tp=tp, tt=tt, drift=mu_t, diffusion=diffusion):
                p = GeometricBrownianMotion(sampler, drift=0.75, diffusion=diffusion, t_final=tp)
                t = GeometricBrownianMotion(sampler, drift=mu_t, diffusion=diffusion, t_final=tt)
                measure = ImportanceSampling(t, p)
                with localcontext() as ctx:
                    ctx.prec = 100
                    v = Decimal.from_float(diffusion)
                    dp, dt = Decimal.from_float(tp), Decimal.from_float(tt)
                    mp = (Decimal.from_float(p.drift) - v / 2) * dp
                    mt = (Decimal.from_float(t.drift) - v / 2) * dt
                    log_ref = (dp / dt).ln() / 2 - (mp - mt)**2 / (2 * v * dt)
                    expected = float(log_ref.exp())

                with np.errstate(all="raise"):
                    prices, weights = measure._importance_sampling_transform_r(points)
                    np.testing.assert_array_equal(prices, p._transform(points))
                    np.testing.assert_allclose(weights, expected, rtol=2e-15, atol=0)
                    # Exponentiation can hide a one-ULP error near unit weight.
                    log_ratio = measure._gbm_log_ratio(np.zeros_like(points))
                    np.testing.assert_allclose(log_ratio, float(log_ref), rtol=2e-15, atol=0)

    def test_gbm_cancelling_increment_parameters(self):
        sampler = DigitalNetB2(1, seed=7)
        points = np.array([[0.5], [0.75]])
        # Rounded products coincide even though the difference between the
        # exact products is comparable to a standard deviation.
        for p_args, t_args in (
            ((10, 0.1, 1e-32, 1), (1, 1, 1e-33, 1)),
            ((1, 1, 1e-33, 1), (10, 0.1, 1e-32, 1)),
            ((-10, 0.1, 1e-32, 1), (-1, 1, 1e-33, 1)),
            ((5, 0.1, 10, 1), (0.5, 1, 1, 1)),
            ((1, 1, 1e-32, 1), (0, 1, 1e-32, np.e)),
        ):
            def law(mu, horizon, variance, start):
                return GeometricBrownianMotion(
                    sampler, initial_value=start, drift=mu, diffusion=variance, t_final=horizon
                )

            def normal_params(model):
                time = Decimal(float(model.time_vec[-1]))
                variance = Decimal(float(model.diffusion)) * time
                mean = Decimal(float(model.initial_value)).ln() + Decimal(float(model.drift)) * time
                return mean - variance / 2, variance

            def log_density(y, mean, variance):
                return -(variance.ln() + (y - mean)**2 / variance) / 2

            with self.subTest(proposal=p_args, target=t_args), localcontext() as ctx:
                ctx.prec = 100
                p, t = law(*p_args), law(*t_args)
                mp, vp = normal_params(p)
                mt, vt = normal_params(t)
                expected = []
                for z in ndtri(points[:, 0]):
                    y = mp + vp.sqrt() * Decimal(float(z))
                    expected.append(log_density(y, mt, vt) - log_density(y, mp, vp))
                measure = ImportanceSampling(t, p)
                prices, weights = measure._importance_sampling_transform_r(points)
                np.testing.assert_array_equal(prices, p._transform(points))
                # Check the normalization even when the weight rounds to one.
                log_ratio = measure._gbm_log_ratio(np.zeros((1, 1)))
                np.testing.assert_allclose(log_ratio, float(expected[0]), rtol=4e-15, atol=0)
                np.testing.assert_allclose(
                    weights, [float(x.exp()) for x in expected], rtol=8e-15, atol=0
                )

    def test_gbm_tiny_target_variance(self):
        # The target standard deviation is smaller than one rounding step
        # in the proposal drift. At z=1 even the sampled increment cancels.
        sampler = DigitalNetB2(1, seed=7)
        target = GeometricBrownianMotion(sampler, drift=1e-17, diffusion=1e-34)
        for mu, variance, z in ((1, 2, 0), (-0.5, 1, 1)):
            with self.subTest(drift=mu):
                proposal = GeometricBrownianMotion(sampler, drift=mu, diffusion=variance)
                measure = ImportanceSampling(target, proposal)
                # Both latent log prices are zero. The standardized target
                # residual is -1 to float64 precision.
                expected = np.sqrt(variance) / 1e-17 * np.exp((z**2 - 1) / 2)
                log_ratio = measure._gbm_log_ratio(np.array([[float(z)]]))
                np.testing.assert_allclose(log_ratio, log(expected), rtol=2e-15, atol=0)
                if z == 0:
                    _, weights = measure._importance_sampling_transform_r(np.array([[0.5]]))
                    np.testing.assert_allclose(weights, expected, rtol=1e-14, atol=0)

    def test_gbm_general_latent_ratio(self):
        # Independent Gaussian log-price reference with distinct starts,
        # diffusions, horizons, grids and decompositions.
        from scipy.stats import multivariate_normal

        sampler = DigitalNetB2(4, seed=7, replications=2)
        p = GeometricBrownianMotion(
            sampler, initial_value=32, drift=0.3, diffusion=0.36, t_final=1.5,
            decomp_type="Cholesky",
        )
        t = GeometricBrownianMotion(
            sampler, initial_value=30, drift=-0.05, diffusion=0.25, t_final=2,
            decomp_type="BrownianBridge", monitoring_times=[2, 0.2, 0.7, 1.4],
        )
        dt = np.diff(p.time_vec, prepend=0.0)
        draws = ndtri(sampler(16)) * np.sqrt(p.diffusion * dt)
        latent = np.log(32) + (0.3 - 0.36 / 2) * p.time_vec + draws.cumsum(axis=-1)

        def log_density(law):
            mean = np.log(law.initial_value) + (law.drift - law.diffusion / 2) * law.time_vec
            cov = law.diffusion * np.minimum.outer(law.time_vec, law.time_vec)
            return multivariate_normal.logpdf(latent, mean=mean, cov=cov)

        measure = ImportanceSampling(t, p)
        prices, weights = measure(16, return_weights=True)
        np.testing.assert_array_equal(prices, p(16))
        np.testing.assert_allclose(np.log(weights), log_density(t) - log_density(p), atol=1e-13, rtol=1e-13)
        self.assertEqual(measure(0, return_weights=True)[1].shape, (2, 0))

    def test_gbm_latent_drift_shifts(self):
        # With a large common drift, even adding the log-price mean can
        # erase the fluctuations. The independent Brownian driver has Var(W_T) = T.
        sampler = DigitalNetB2(8, seed=7, replications=2)
        sigma = 2.0**-52
        horizon = 1.7
        for method in ("PCA", "Cholesky", "BrownianBridge"):
            driver = BrownianMotion(sampler, t_final=horizon, decomp_type=method)(8)[..., -1]
            for start, sign in ((1e-290, 1), (1e290, -1)):
                with self.subTest(method=method, start=start), np.errstate(all="raise"):
                    args = dict(initial_value=start, diffusion=sigma**2, t_final=horizon)
                    target = GeometricBrownianMotion(sampler, drift=3.0, **args)
                    proposal = GeometricBrownianMotion(
                        sampler, drift=3.0 + sign * 2 * sigma, decomp_type=method, **args
                    )
                    prices, weights = ImportanceSampling(target, proposal)(8, return_weights=True)
                    np.testing.assert_array_equal(prices, proposal(8))
                    expected = np.exp(-sign * 2 * driver - 2 * horizon)
                    np.testing.assert_allclose(weights, expected, rtol=3e-14, atol=0)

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
