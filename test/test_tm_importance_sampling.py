from decimal import Decimal, localcontext
from math import inf, log, nextafter
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import ndtr, ndtri

from qmcpy import (
    BrownianMotion,
    CustomFun,
    Density,
    DigitalNetB2,
    Gaussian,
    GeometricBrownianMotion,
    IIDStdUniform,
    ImportanceSampling,
    Kumaraswamy,
    Lebesgue,
    Uniform,
)
from qmcpy.util import DimensionError, ParameterError


class TestImportanceSampling(unittest.TestCase):

    def test_gbm_default_bridge_grid_small_volatility(self):
        sampler = DigitalNetB2(8, seed=7)
        params = dict(t_final=0.501, drift=0.05, diffusion=1e-17**2)
        with np.errstate(all="raise"):
            target = GeometricBrownianMotion(sampler, **params)
            proposal = GeometricBrownianMotion(sampler, decomp_type="BrownianBridge", **params)
            _, weights = ImportanceSampling(target, proposal)(16, return_weights=True)
        grid = np.linspace(0.501 / 8, 0.501, 8)
        np.testing.assert_array_equal(target.time_vec, grid)
        np.testing.assert_array_equal(proposal.time_vec, target.time_vec)
        np.testing.assert_array_equal(proposal.bridge_output_times, grid)
        np.testing.assert_array_equal(weights, np.ones(16))

    def test_gbm_default_grid_across_decompositions(self):
        cases = (
            (1, 0.1, float), (2, 0.3, np.float32), (4, 0.7, np.float64),
            (8, 0.501, np.float32), (16, 1., float), (32, 2., np.float64),
            (256, 0.501, float), (512, 0.1, np.float64),
        )
        for d, horizon, dtype in cases:
            sampler = DigitalNetB2(d, seed=7)
            end = dtype(horizon)
            grid = np.linspace(float(end) / d, float(end), d)
            with self.subTest(d=d, horizon=horizon), np.errstate(all="raise"):
                laws = [
                    GeometricBrownianMotion(
                        sampler, t_final=end, drift=dtype(0.05),
                        diffusion=dtype(0.2**2), decomp_type=method,
                    )
                    for method in ("PCA", "Cholesky", "BrownianBridge")
                ]
                for law in laws:
                    np.testing.assert_array_equal(law.time_vec, grid)
                for target in laws:
                    for proposal in laws:
                        _, weights = ImportanceSampling(target, proposal)(4, return_weights=True)
                        np.testing.assert_array_equal(weights, np.ones(4))

    def test_gbm_equivalent_law_scalars(self):
        sampler = DigitalNetB2(4, seed=7, replications=2)
        params = dict(initial_value=30.1, drift=0.02, diffusion=0.04, t_final=0.7)
        cases = [{key: np.float32(value)} for key, value in params.items()]
        for dtype in (np.float16, np.float32, np.float64, np.longdouble):
            cases.append({key: dtype(value) for key, value in params.items()})
        cases.append({key: np.array(value, dtype=np.float32) for key, value in params.items()})
        for dtype in (int, np.int64):
            cases.append(
                dict(initial_value=dtype(30), drift=dtype(0), diffusion=dtype(1), t_final=dtype(1))
            )

        for i, overrides in enumerate(cases):
            values = dict(params, **overrides)
            floats = {key: float(value) for key, value in values.items()}
            for method in ("PCA", "Cholesky", "BrownianBridge"):
                for lazy in (True, False):
                    with self.subTest(case=i, method=method, lazy=lazy), np.errstate(all="raise"):
                        config = dict(decomp_type=method, lazy_load=lazy, lazy_decomp=lazy)
                        p = GeometricBrownianMotion(sampler, **values, **config)
                        t = GeometricBrownianMotion(sampler, **floats, **config)
                        for attr in ("time_vec", "diffused_sigma_bm", "mean_gbm", "covariance_gbm"):
                            np.testing.assert_array_equal(getattr(p, attr), getattr(t, attr))
                        points = sampler(8)
                        prices, noise = p._transform_with_fluctuations(points)
                        expected, driver = t._transform_with_fluctuations(points)
                        np.testing.assert_array_equal(noise, driver)
                        np.testing.assert_array_equal(prices, expected)
                        np.testing.assert_array_equal(p._log_weight(prices), t._log_weight(prices))
                        np.testing.assert_array_equal(
                            p(8, return_weights=True)[1], t(8, return_weights=True)[1]
                        )
                        measure = ImportanceSampling(t, p)
                        for law in (measure, measure.spawn()[0]):
                            paths, weights = law(8, return_weights=True)
                            # Spawned laws can have independent sampler seeds.
                            inputs = law.discrete_distrib(8)
                            np.testing.assert_array_equal(paths, law.target._transform(inputs))
                            np.testing.assert_array_equal(weights, np.ones((2, 8)))

    def test_gbm_scalar_conversion_boundaries(self):
        sampler = DigitalNetB2(1, seed=7)
        for name in ("initial_value", "drift", "diffusion", "t_final"):
            for value in (10**400, 2**53 + 1, np.uint64(2**64 - 1), np.nan, inf, -inf):
                with self.subTest(name=name, value=repr(value)), self.assertRaisesRegex(ParameterError, name):
                    GeometricBrownianMotion(sampler, **{name: value})
            law = GeometricBrownianMotion(sampler, **{name: np.uint64(2**53 + 2)})
            self.assertEqual(getattr(law, "t" if name == "t_final" else name), 2**53 + 2)

    def test_gbm_cancellation_between_sampled_endpoints(self):
        sampler = DigitalNetB2(2, seed=7)
        p = GeometricBrownianMotion(sampler, drift=0.5, t_final=2, decomp_type="Cholesky")
        for u in (0.55, 0.75):
            points = np.array([[u, 0.9]])
            # With unit proposal increment variances these are log prices.
            times = np.cumsum(ndtri(points[0]))
            t = GeometricBrownianMotion(
                sampler, diffusion=1e-32, drift=1, t_final=times[-1],
                decomp_type="BrownianBridge", monitoring_times=times,
            )
            # Each target increment equals its duration. The residual about
            # its log mean is exactly half the target increment variance.
            with localcontext() as ctx:
                ctx.prec = 100
                a, b = map(Decimal.from_float, times.tolist())
                v = Decimal.from_float(t.diffusion)
                expected = sum((x*x - (v*x).ln() - v*x/4)/2 for x in (a, b-a))
            model = ImportanceSampling(t, p)
            _, w = model._importance_sampling_transform_r(points)
            np.testing.assert_allclose(w, np.exp(float(expected)), rtol=4e-14, atol=0)

    def test_gbm_nonpositive_diffusion_before_factorization(self):
        sampler = DigitalNetB2(2, seed=7)
        for method in ("PCA", "Cholesky", "BrownianBridge"):
            for lazy in (True, False):
                for value in (-1.0, 0.0, -0.0):
                    with self.subTest(method=method, lazy=lazy, value=value), np.errstate(all="raise"):
                        with self.assertRaisesRegex(ValueError, "Diffusion coefficient must be positive"):
                            GeometricBrownianMotion(
                                sampler, diffusion=value, decomp_type=method, lazy_decomp=lazy,
                            )

    def test_gbm_minimum_time_and_variance(self):
        # A variance may round to zero even though its standard deviation
        # and the corresponding price change are both representable.
        sampler = DigitalNetB2(2, seed=7)
        horizon = 1e-323
        with np.errstate(all="raise"):
            p = GeometricBrownianMotion(
                sampler, drift=5e307, diffusion=1e308, t_final=horizon,
                decomp_type="BrownianBridge",
            )
            _, noise = p._transform_with_fluctuations(np.array([[0.5, 0.9]]))
            expected = ndtri(0.9) * np.sqrt(1e308 * horizon) / 2
            np.testing.assert_allclose(noise, [[expected, 0.]], rtol=2e-15, atol=0)
            t = GeometricBrownianMotion(sampler, diffusion=5e-324, t_final=0.5, initial_value=1e150)
            scale = (np.sqrt(5e-324) * 1e150) ** 2
            expected = np.array([[0.25, 0.25], [0.25, 0.5]]) * scale
            np.testing.assert_allclose(t.covariance_gbm, expected, rtol=2e-15, atol=0)

    def test_gbm_subnormal_variance_ratio(self):
        sampler = DigitalNetB2(1, seed=7)
        # Both rounded variances equal the same smallest positive float,
        # but the standard deviations differ by sqrt(3/4).
        for lazy in (True, False):
            with np.errstate(all="raise"):
                p = GeometricBrownianMotion(sampler, diffusion=5e-324, lazy_load=lazy)
                t = GeometricBrownianMotion(sampler, diffusion=5e-324, t_final=0.75, lazy_load=lazy)
                _, w = ImportanceSampling(t, p)._importance_sampling_transform_r(np.array([[0.5]]))
                np.testing.assert_allclose(w, 1 / np.sqrt(0.75), rtol=2e-15, atol=0)

    def test_gbm_scaled_moment_and_log_mean(self):
        sampler = DigitalNetB2(1, seed=7)
        p = GeometricBrownianMotion(sampler, initial_value=1e-300, diffusion=1000.)
        with localcontext() as ctx:
            ctx.prec = 80
            expected = float(Decimal.from_float(1e-300)**2 * (Decimal(1000).exp() - 1))
        with np.errstate(all="raise"):
            np.testing.assert_allclose(p.covariance_gbm, [[expected]], rtol=2e-13, atol=0)
            p = GeometricBrownianMotion(sampler, diffusion=1e308, drift=-1.5e308, t_final=1e-308)
            np.testing.assert_allclose(p._transform(np.array([[0.5]])), [[np.exp(-2)]], rtol=1e-15, atol=0)

    def test_gbm_scaled_drift_difference(self):
        sampler = DigitalNetB2(1, seed=7)
        # Opposite drifts overflow on subtraction but their integrated
        # difference is two, with unit integrated variance.
        for sign in (-1, 1):
            p = GeometricBrownianMotion(sampler, drift=sign*1e308, diffusion=1e308, t_final=1e-308)
            t = GeometricBrownianMotion(sampler, drift=-sign*1e308, diffusion=1e308, t_final=1e-308)
            with np.errstate(all="raise"):
                _, w = ImportanceSampling(t, p)._importance_sampling_transform_r(np.array([[0.5]]))
                np.testing.assert_allclose(w, np.exp(-2), rtol=2e-15, atol=0)

    def test_gbm_extreme_covariance_scales(self):
        sampler = DigitalNetB2(1, seed=7)
        for v in (5e-324, 1e-310, np.finfo(float).max):
            for lazy in (False, True):
                with self.subTest(v=float(v), lazy=lazy), np.errstate(all="raise"):
                    p = GeometricBrownianMotion(
                        sampler, diffusion=v, drift=float(v)/2, lazy_decomp=lazy,
                    )
                    self.assertEqual(p.sigma.item(), v)
                    x, w = ImportanceSampling(p, p)._importance_sampling_transform_r(np.array([[0.5]]))
                    np.testing.assert_array_equal(x, [[1.]])
                    np.testing.assert_array_equal(w, [1.])
                    expected = -0.5 * (log(2 * np.pi) + log(v))
                    self.assertAlmostEqual(p._log_weight(x).item(), expected, places=12)

    def test_gbm_representable_covariance(self):
        sampler = DigitalNetB2(1, seed=7)
        for start, expected in ((1., 1e-32), (1e155, 1e278)):
            p = GeometricBrownianMotion(sampler, initial_value=start, diffusion=1e-32, lazy_load=False)
            np.testing.assert_allclose(p.covariance_gbm, [[expected]], rtol=2e-13, atol=0)

    def test_gbm_covariance_across_scales(self):
        # Include a zero and a nonzero subnormal intermediate, decreasing
        # means, a subnormal mean, expm1 overflow, and variance rounding to
        # zero. The matrix includes both subnormal and unrepresentable entries.
        cases = (
            (16, 1e-300, 1036., 1e-120, 1.),
            (16, 1e-300, 1036., 1e-100, 1.),
            (16, 1e150, -1036., 1e-120, 1.),
            (4, 1e155, -1095., 600., 1.),
            (4, 1e-300, 0., 1000., 1.),
            (16, 1e-200, 1800., 5e-324, 0.5),
            (4, 1e300, 0., 5e-324, 1e-300),
            (4, 2e-162, 0., 1., 1.),
            (4, 30., 0.05, 0.25, 1.5),
            (4, 30., 0.05, 0.25, 0.),
        )
        for d, start, drift, diffusion, end in cases:
            with localcontext() as ctx:
                # Resolve exp(v) - 1 even when v is smaller than 5e-324.
                ctx.prec = 720
                s, mu, var = map(Decimal.from_float, (start, drift, diffusion))
                grid = np.linspace(end / d, end, d)
                times = list(map(Decimal.from_float, grid.tolist()))
                variance = [(var * t).exp() - 1 for t in times]
                ctx.prec = 200
                expected = np.array([
                    [float(s**2 * (mu * (ti + tj)).exp() * variance[min(i, j)])
                     for j, tj in enumerate(times)]
                    for i, ti in enumerate(times)
                ])
            for method in ("PCA", "Cholesky"):
                for lazy in (True, False):
                    with self.subTest(start=start, diffusion=diffusion, end=end, method=method, lazy=lazy):
                        with np.errstate(all="raise"):
                            law = GeometricBrownianMotion(
                                IIDStdUniform(d, seed=7), initial_value=start, drift=drift,
                                diffusion=diffusion, t_final=end, decomp_type=method,
                                # A zero horizon has no Cholesky factorization.
                                lazy_load=lazy, lazy_decomp=lazy or end == 0,
                            )
                            actual = law.covariance_gbm
                        np.testing.assert_array_equal(actual, actual.T)
                        np.testing.assert_array_equal(actual == 0, expected == 0)
                        np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=0)

    def test_gbm_bridge_time_scales(self):
        sampler = DigitalNetB2(4, seed=7)
        points = np.array([[0.5, 0.9, 0.75, 0.2]])
        # Use the actual stored coordinates. On a subnormal horizon the
        # rounded quarter point need not be exactly half the midpoint.
        _, x, y, z = map(Decimal.from_float, ndtri(points[0]).tolist())
        for horizon in (1e-200, 1e200, 1e-308):
            with np.errstate(all="raise"):
                p = GeometricBrownianMotion(
                    sampler, t_final=horizon, diffusion=1/horizon, decomp_type="BrownianBridge",
                )
                with localcontext() as ctx:
                    ctx.prec = 60
                    a, b, c, end = map(Decimal.from_float, p.time_vec.tolist())
                    v = Decimal.from_float(p.diffusion)
                    mid = x * (v * b * (end - b) / end).sqrt()
                    left = a / b * mid + z * (v * a * (b - a) / b).sqrt()
                    right = (end - c) / (end - b) * mid + y * (v * (c - b) * (end - c) / (end - b)).sqrt()
                expected = [[float(left), float(mid), float(right), 0.]]
                np.testing.assert_allclose(
                    p._transform_with_fluctuations(points)[1], expected, rtol=3e-15, atol=0,
                )

    def test_gbm_spawn_preserves_original_grid(self):
        times = [0.4, 1.]
        p = GeometricBrownianMotion(
            DigitalNetB2(2, seed=7), monitoring_times=times, decomp_type="BrownianBridge",
        )
        times[0] = 0.7
        np.testing.assert_array_equal(p.spawn()[0].time_vec, [0.4, 1.])

    def test_gbm_price_scaling_is_elementwise(self):
        sampler = DigitalNetB2(1, seed=7)
        p = GeometricBrownianMotion(sampler, initial_value=1e300, drift=-700, diffusion=25)
        points = np.array([[0.99], [0.5]])
        model = ImportanceSampling(p, p)
        with np.errstate(all="raise"):
            together, _ = model._importance_sampling_transform_r(points)
            alone, _ = model._importance_sampling_transform_r(points[:1])
        np.testing.assert_array_equal(together[:1], alone)
        np.testing.assert_allclose(together, np.exp(log(1e300) - 712.5 + 5*ndtri(points)), rtol=1e-13, atol=0)

    def test_gbm_scalar_inputs(self):
        sampler = DigitalNetB2(1, seed=7)
        for value in ("0.02", 0.02j, np.array([0.02])):
            with self.subTest(value=repr(value)), self.assertRaises(TypeError):
                GeometricBrownianMotion(sampler, drift=value)
        # A wider value must not silently become another law's parameter.
        with self.assertRaisesRegex(ParameterError, "initial_value"):
            GeometricBrownianMotion(sampler, initial_value=np.int64(2**53 + 1))
        if np.finfo(np.longdouble).nmant > np.finfo(float).nmant:
            wider = np.nextafter(np.longdouble(1), np.longdouble(2))
            with self.assertRaisesRegex(ParameterError, "diffusion"):
                GeometricBrownianMotion(sampler, diffusion=wider)

    def test_gbm_distinct_float32_values(self):
        sampler = DigitalNetB2(1, seed=7)
        drift = np.float32(0.02)
        p = GeometricBrownianMotion(sampler, drift=drift, diffusion=1e-18)
        t = GeometricBrownianMotion(sampler, drift=0.02, diffusion=1e-18)
        theta = (float(drift) - 0.02) / 1e-9
        self.assertNotEqual(theta, 0)
        _, weights = ImportanceSampling(t, p)(8, return_weights=True)
        expected = np.exp(-theta * ndtri(sampler(8)[:, 0]) - 0.5 * theta**2)
        np.testing.assert_allclose(weights, expected, rtol=3e-15, atol=0)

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
                with self.subTest(value=float(value), settings=settings), np.errstate(**settings):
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
            with self.subTest(proposal=repr(p_args), target=t_args):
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

    def test_importance_weights_formula_with_density_target(self):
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
        target = Density(target.d, pdf=target._weight)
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

    def test_warning_target_support_not_contained_in_proposal_support(self):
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

        with self.assertWarnsRegex(
            UserWarning,
            "may give biased results or have high variance",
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
        with self.assertWarnsRegex(
            UserWarning,
            "may give biased results or have high variance",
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
