"""Explicit price-space importance sampling for FinancialOption (issue #623)."""

from decimal import Decimal
from math import nextafter
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import norm

from qmcpy import (
    BrownianMotion,
    CubMCCLTVec,
    CubQMCNetG,
    CubQMCSobolG,
    DigitalNetB2,
    FinancialOption,
    Gaussian,
    GeometricBrownianMotion,
    IIDStdUniform,
    ImportanceSampling,
    Uniform,
)
from qmcpy.util import DimensionError, ParameterError, ParameterWarning


class TestFinancialOptionImportanceSampling(unittest.TestCase):
    model = dict(
        volatility=0.5, start_price=30, strike_price=35,
        interest_rate=0.05, t_final=1,
    )

    def make_proposal(self, sampler, **overrides):
        params = dict(
            initial_value=self.model["start_price"],
            drift=0.30,
            diffusion=self.model["volatility"]**2,
            t_final=self.model["t_final"],
        )
        params.update(overrides)
        return GeometricBrownianMotion(sampler, **params)

    def reference_ratio(self, prices, target, proposal):
        """Calculate the drift-change ratio using the terminal Brownian value."""
        sigma = np.sqrt(target.diffusion)
        theta = (proposal.drift - target.drift) / sigma
        terminal_driver = (
            np.log(prices[..., -1] / target.initial_value)
            - (target.drift - target.diffusion / 2) * target.t
        ) / sigma
        return np.exp(-theta * terminal_driver + theta**2 * target.t / 2)

    def test_equivalent_float32_drift_digital_payoff(self):
        sampler = DigitalNetB2(1, randomize=False)
        drift = np.float32(0.02)
        proposal = GeometricBrownianMotion(
            sampler, initial_value=30, drift=drift, diffusion=0.2**2
        )
        params = dict(
            option="DIGITAL", start_price=30, strike_price=29.999999995,
            interest_rate=float(drift), volatility=0.2, digital_payout=1,
        )
        ordinary = FinancialOption(sampler, **params)
        explicit = FinancialOption(sampler, proposal=proposal, **params)
        points = sampler(2, warn=False)
        target_paths = ordinary.true_measure._transform(points)
        paths, weights = explicit.true_measure._importance_sampling_transform_r(points)
        np.testing.assert_array_equal(paths, target_paths)
        np.testing.assert_array_equal(weights, np.ones(2))
        np.testing.assert_array_equal(ordinary.f(points), np.zeros(2))
        np.testing.assert_array_equal(explicit.f(points), ordinary.f(points))

    def test_subnormal_integrated_variance_digital(self):
        sampler = DigitalNetB2(1, seed=644)
        variance = 5e-324
        volatility = np.sqrt(variance)
        horizon = 0.75
        points = sampler(1024)
        z = ndtri(points[:, 0])
        # Half a unit of Brownian drift per unit time. The analytical
        # weights do not depend on the level of volatility.
        expected = np.exp(-0.5 * np.sqrt(horizon) * z - horizon / 8)
        for method in ("PCA", "Cholesky", "BrownianBridge"):
            with self.subTest(method=method), np.errstate(all="raise"):
                p = GeometricBrownianMotion(
                    sampler, initial_value=1, drift=volatility / 2, diffusion=variance,
                    t_final=horizon, decomp_type=method,
                )
                f = FinancialOption(
                    sampler, option="DIGITAL", start_price=1, strike_price=0.5,
                    digital_payout=1, volatility=volatility, interest_rate=0,
                    proposal=p, t_final=horizon,
                )
                np.testing.assert_allclose(f.f(points), expected, rtol=3e-15, atol=0)
                estimate, data = CubQMCNetG(f, abs_tol=0.002, n_limit=2**16).integrate()
                self.assertTrue(data.comb_flags)
                self.assertLessEqual(data.comb_bound_low, 1.)
                self.assertAlmostEqual(float(estimate), 1., delta=0.002)

    def test_financial_scalar_conversion(self):
        sampler = DigitalNetB2(1, seed=7)
        for field in (
            "start_price", "strike_price", "volatility", "interest_rate", "barrier_price", "digital_payout",
        ):
            for value in (np.complex64(1 + 2j), np.array([1.])):
                with self.subTest(field=field, value=repr(value)), self.assertRaisesRegex(TypeError, field):
                    FinancialOption(sampler, **{field: value})
            with self.subTest(field=field), self.assertRaisesRegex(ParameterError, field):
                FinancialOption(sampler, **{field: 10**400})
            option = FinancialOption(sampler, **{field: np.array(1.5, dtype=np.float32)})
            self.assertEqual(getattr(option, field), 1.5)

    def test_invalid_financial_scalars(self):
        sampler = DigitalNetB2(1, seed=7)
        for field, value in (
            ("volatility", -0.2), ("volatility", 1e155), ("volatility", 1e-162),
            ("volatility", np.nan), ("interest_rate", np.inf), ("strike_price", np.nan),
            ("digital_payout", np.nan), ("digital_payout", -np.inf), ("digital_payout", np.inf), ("barrier_price", np.nan), ("start_price", np.inf),
        ):
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ParameterError, field):
                FinancialOption(sampler, option="DIGITAL", **{field: value})

    def test_equivalent_scalar_option_levels(self):
        sampler = DigitalNetB2(4, seed=7, replications=2)
        for dtype in (np.float16, np.float32, np.float64):
            for method in ("PCA", "Cholesky", "BrownianBridge"):
                with self.subTest(dtype=dtype.__name__, method=method), np.errstate(all="raise"):
                    args = dict(
                        start_price=dtype(30.1), interest_rate=dtype(0.075),
                        volatility=dtype(0.5), t_final=dtype(0.7),
                    )
                    reference = FinancialOption(
                        sampler, decomp_type=method,
                        **{key: float(value) for key, value in args.items()},
                    )
                    proposal = GeometricBrownianMotion(
                        sampler, initial_value=args["start_price"], drift=args["interest_rate"],
                        diffusion=dtype(0.25), t_final=args["t_final"], decomp_type=method,
                    )
                    option = FinancialOption(sampler, proposal=proposal, decomp_type=method, **args)
                    self.assertEqual(float(option.discount_factor), reference.discount_factor)
                    points = sampler(8)
                    np.testing.assert_array_equal(option.f(points), reference.f(points))
                    for child, ref in zip(option.spawn([0, 1]), reference.spawn([0, 1])):
                        points = child.sampler(8)
                        np.testing.assert_array_equal(child.f(points), ref.f(points))

    def test_tiny_volatility_digital_call(self):
        sampler = DigitalNetB2(1, seed=7)
        v = 1e-17
        proposal = GeometricBrownianMotion(sampler, initial_value=1, drift=v, diffusion=v**2)
        option = FinancialOption(
            sampler, option="DIGITAL", start_price=1, strike_price=0.5,
            volatility=v, interest_rate=0, digital_payout=1, proposal=proposal,
        )
        z = ndtri(sampler(1024)[:, 0])
        prices, weights = option.true_measure(1024, return_weights=True)
        np.testing.assert_array_equal(prices, np.ones((1024, 1)))
        # Allow a few rounding steps for scaling and unscaling the driver.
        np.testing.assert_allclose(weights, np.exp(-z - 0.5), rtol=2e-15, atol=0)
        exact = ndtr(np.log(2) / v - v / 2)
        estimate, data = CubQMCNetG(option, abs_tol=0.01).integrate()
        self.assertEqual(exact, 1.0)
        self.assertTrue(data.comb_flags)
        self.assertLessEqual(data.comb_bound_low, exact)
        self.assertGreaterEqual(data.comb_bound_high, exact)
        self.assertLessEqual(abs(estimate - exact), 0.01)

    def test_literal_diffusion_changes_the_likelihood(self):
        # At zero normal draws the variance normalization accumulates over
        # the grid. The two square roots round alike, but the laws differ.
        sampler = DigitalNetB2(16, seed=7)
        proposal = self.make_proposal(sampler, drift=0.05, diffusion=0.04)
        model = dict(self.model, volatility=0.2)
        option = FinancialOption(sampler, proposal=proposal, **model)
        points = np.full((1, 16), 0.5)
        _, weights = option.true_measure._importance_sampling_transform_r(points)
        ratio = Decimal.from_float(0.04) / Decimal.from_float(0.2**2)
        # The squared location correction is below 1e-33 in this example.
        expected = float(ratio**8)
        self.assertLess(expected, 1)
        self.assertAlmostEqual(weights.item(), expected, delta=np.finfo(float).eps)

    def test_ordinary_sampling_is_unchanged(self):
        sampler = DigitalNetB2(4, seed=7)
        points = sampler(32)
        for option in ("EUROPEAN", "ASIAN"):
            for call_put in ("CALL", "PUT"):
                for mean in ("ARITHMETIC", "GEOMETRIC"):
                    for rule in ("RIGHT", "TRAPEZOIDAL"):
                        with self.subTest(option=option, side=call_put, mean=mean, rule=rule):
                            args = dict(
                                self.model, option=option, call_put=call_put,
                                asian_mean=mean, asian_mean_quadrature_rule=rule,
                            )
                            ordinary = FinancialOption(sampler, **args)
                            explicit_none = FinancialOption(sampler, proposal=None, **args)
                            np.testing.assert_array_equal(
                                ordinary.f(points), explicit_none.f(points)
                            )
                            brownian = BrownianMotion(sampler)._transform(points)
                            prices = self.model["start_price"] * np.exp(
                                (self.model["interest_rate"] - self.model["volatility"]**2 / 2)
                                * ordinary.true_measure.time_vec
                                + self.model["volatility"] * brownian
                            )
                            expected = ordinary.g(prices)
                            np.testing.assert_allclose(
                                ordinary.f(points), expected, rtol=2e-13, atol=2e-13
                            )
                            self.assertIs(ordinary.sampler, sampler)
                            self.assertIs(ordinary.discrete_distrib, sampler)

    def test_identity_proposal(self):
        for replications in (None, 3):
            with self.subTest(replications=replications):
                sampler = DigitalNetB2(4, seed=7, replications=replications)
                proposal = self.make_proposal(sampler, drift=self.model["interest_rate"])
                ordinary = FinancialOption(sampler, **self.model)
                importance = FinancialOption(sampler, proposal=proposal, **self.model)
                points = sampler(32)
                samples, weights = importance.true_measure._importance_sampling_transform_r(points)
                np.testing.assert_array_equal(samples, ordinary.true_measure._transform(points))
                np.testing.assert_allclose(weights, 1, rtol=2e-15)
                np.testing.assert_allclose(importance.f(points), ordinary.f(points), rtol=2e-15)
                self.assertIs(importance.true_measure.target.discrete_distrib, sampler)
                self.assertIs(importance.discrete_distrib, sampler)

    def test_proposal_grid_must_match_exactly(self):
        sampler = DigitalNetB2(8, seed=7)
        times = np.linspace(0.501 / 8, 0.501, 8)
        times[5] = nextafter(times[5], np.inf)
        proposal = self.make_proposal(
            sampler, t_final=0.501, decomp_type="BrownianBridge", monitoring_times=times,
        )
        np.testing.assert_array_equal(proposal.bridge_output_times, times)
        with self.assertRaisesRegex(ParameterError, "ordered monitoring times"):
            FinancialOption(sampler, proposal=proposal, **dict(self.model, t_final=0.501))

        sampler = DigitalNetB2(3, seed=7)
        with self.assertWarns(ParameterWarning):
            proposal = self.make_proposal(sampler, decomp_type="BrownianBridge")
        np.testing.assert_array_equal(proposal.time_vec, [0.5, 0.75, 1.])
        with self.assertRaisesRegex(ParameterError, "ordered monitoring times"):
            FinancialOption(sampler, proposal=proposal, **self.model)

    def test_default_dyadic_grid_matches_across_decompositions_when_spawning(self):
        sampler = DigitalNetB2(4, seed=7)
        model = dict(self.model, t_final=0.1)
        proposal = self.make_proposal(
            sampler, t_final=model["t_final"], drift=model["interest_rate"],
            decomp_type="BrownianBridge",
        )
        option = FinancialOption(sampler, proposal=proposal, **model)
        child = option.spawn([2])[0]
        measure = child.true_measure
        self.assertEqual(measure.d, 8)
        self.assertEqual(measure.proposal.decomp_type, "BROWNIANBRIDGE")
        self.assertIs(measure.target.discrete_distrib, measure.proposal.discrete_distrib)
        paths, weights = measure(4, return_weights=True)
        self.assertTrue(np.isfinite(paths).all())
        np.testing.assert_array_equal(measure.target.time_vec, measure.proposal.time_vec)
        np.testing.assert_array_equal(weights, np.ones(4))
        points = child.sampler(4)
        np.testing.assert_array_equal(child.f(points), child.g(measure.proposal._transform(points)))

    def test_high_dimensional_identity_proposal(self):
        # Use the reviewer's configuration with a fixed seed for regression.
        model = dict(
            start_price=30, interest_rate=0.05, volatility=0.5, strike_price=35
        )
        for dimension in (256, 512):
            with self.subTest(dimension=dimension):
                sampler = DigitalNetB2(dimension, seed=7)
                proposal = GeometricBrownianMotion(
                    sampler, initial_value=30, drift=0.05, diffusion=0.25
                )
                option = FinancialOption(sampler, proposal=proposal, **model)

                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    prices, weights = option.true_measure(8, return_weights=True)
                    points = sampler(8)
                    values = option.f(points)
                    ordinary_values = FinancialOption(sampler, **model).f(points)

                self.assertTrue(np.isfinite(values).all())
                np.testing.assert_allclose(values, ordinary_values, rtol=1e-13, atol=1e-14)
                self.assertEqual(prices.shape, (8, dimension))
                self.assertEqual(weights.shape, (8,))
                self.assertTrue(np.isfinite(prices).all())
                self.assertTrue(np.isfinite(weights).all())
                np.testing.assert_allclose(weights, np.ones(8), rtol=1e-13, atol=1e-14)

    def test_high_dimensional_drifted_proposal(self):
        model = dict(self.model, t_final=1.7)
        for dimension in (256, 512):
            sampler = DigitalNetB2(dimension, seed=7)
            for drift in (-0.20, 0.30):
                with self.subTest(dimension=dimension, drift=drift):
                    proposal = self.make_proposal(sampler, drift=drift, t_final=model["t_final"])
                    measure = FinancialOption(sampler, proposal=proposal, **model).true_measure
                    with np.errstate(over="raise", divide="raise", invalid="raise"):
                        prices, weights = measure(8, return_weights=True)
                    self.assertEqual(prices.shape, (8, dimension))
                    self.assertEqual(weights.shape, (8,))
                    self.assertTrue(np.isfinite(prices).all())
                    self.assertTrue(np.isfinite(weights).all())
                    expected = self.reference_ratio(prices, measure.target, proposal)
                    np.testing.assert_allclose(weights, expected, rtol=2e-12, atol=1e-14)

    def test_high_dimensional_ratio_after_density_underflow(self):
        sampler = DigitalNetB2(256, seed=7)
        proposal = self.make_proposal(sampler)
        ordinary_scale = FinancialOption(sampler, proposal=proposal, **self.model).true_measure
        prices, _ = ordinary_scale(8, return_weights=True)
        expected = self.reference_ratio(prices, ordinary_scale.target, proposal)

        # Rescaling both laws leaves the ratio unchanged but pushes both
        # densities below the floating-point range.
        scaled_proposal = self.make_proposal(sampler, initial_value=10_000)
        scaled = FinancialOption(
            sampler, proposal=scaled_proposal, **dict(self.model, start_price=10_000)
        ).true_measure
        with np.errstate(over="raise", under="ignore", divide="raise", invalid="raise"):
            scaled_prices, scaled_weights = scaled(8, return_weights=True)
            for measure in (scaled.target, scaled.proposal):
                self.assertTrue(np.isfinite(measure._log_weight(scaled_prices)).all())
                np.testing.assert_array_equal(measure._weight(scaled_prices), 0)
        np.testing.assert_allclose(scaled_weights, expected, rtol=2e-12, atol=1e-14)

    def test_different_proposal_law_and_manual_weights(self):
        for replications in (None, 3):
            for call_put in ("CALL", "PUT"):
                with self.subTest(replications=replications, side=call_put):
                    sampler = DigitalNetB2(4, seed=7, replications=replications)
                    proposal = self.make_proposal(sampler, decomp_type="Cholesky")
                    option = FinancialOption(
                        sampler, proposal=proposal, call_put=call_put, **self.model
                    )
                    points = sampler(64)
                    samples, weights = option.true_measure._importance_sampling_transform_r(points)
                    ratio = self.reference_ratio(samples, option.true_measure.target, proposal)
                    self.assertEqual(weights.shape, points.shape[:-1])
                    self.assertTrue(np.isfinite(option.f(points)).all())
                    np.testing.assert_allclose(weights, ratio, rtol=3e-13)
                    np.testing.assert_allclose(
                        option.f(points), option.g(samples) * ratio,
                        rtol=3e-13, atol=1e-13,
                    )
                    target = option.true_measure.target
                    self.assertEqual(target.initial_value, self.model["start_price"])
                    self.assertEqual(target.diffusion, self.model["volatility"]**2)
                    self.assertEqual(target.drift, self.model["interest_rate"])
                    self.assertNotEqual(proposal.drift, target.drift)
                    self.assertNotEqual(proposal.decomp_type, target.decomp_type)

    def test_historical_brownian_shift_equivalence(self):
        for decomposition in ("PCA", "Cholesky", "BrownianBridge"):
            for theta in (-0.5, 0.5):
                sampler = DigitalNetB2(4, seed=7)
                proposal = self.make_proposal(
                    sampler,
                    drift=self.model["interest_rate"] + self.model["volatility"] * theta,
                    decomp_type=decomposition,
                )
                points = sampler(64)
                drivers = BrownianMotion(
                    sampler, drift=theta, decomp_type=decomposition
                )._transform(points)
                historical_prices = self.model["start_price"] * np.exp(
                    (self.model["interest_rate"] - self.model["volatility"]**2 / 2)
                    * proposal.time_vec + self.model["volatility"] * drivers
                )
                historical_ratio = np.exp(-theta * drivers[..., -1] + theta**2 / 2)
                for call_put in ("CALL", "PUT"):
                    for mean in ("ARITHMETIC", "GEOMETRIC"):
                        with self.subTest(decomposition=decomposition, theta=theta,
                                          side=call_put, mean=mean):
                            option = FinancialOption(
                                sampler, proposal=proposal, decomp_type=decomposition,
                                call_put=call_put, asian_mean=mean, **self.model
                            )
                            prices, weights = option.true_measure._importance_sampling_transform_r(points)
                            np.testing.assert_allclose(prices, historical_prices, rtol=3e-14)
                            np.testing.assert_allclose(weights, historical_ratio, rtol=3e-13)
                            np.testing.assert_allclose(
                                option.f(points), option.g(historical_prices) * historical_ratio,
                                rtol=3e-12, atol=3e-13,
                            )

    def test_reviewer_underflow_fails_sampling_and_integration(self):
        sampler = DigitalNetB2(1, seed=7)
        proposal = GeometricBrownianMotion(
            sampler, initial_value=100, drift=0.30, diffusion=0.005**2
        )
        option = FinancialOption(
            sampler, option="EUROPEAN", call_put="CALL", start_price=100,
            strike_price=100, interest_rate=0.05, volatility=0.005, proposal=proposal,
        )
        # Under the proposal the terminal Brownian draw is standard normal.
        # This drift shift makes all 1,024 ratios round to zero in float64.
        log_ratio = -50 * norm.ppf(sampler(1024)[..., 0]) - 50**2 / 2
        self.assertLess(log_ratio.max(), -1075 * np.log(2))
        self.assertAlmostEqual(option.get_exact_value(), 4.877057549928594)
        for settings in ({"all": "warn", "under": "ignore"}, {"all": "raise"}):
            with self.subTest(settings=settings), np.errstate(**settings):
                with self.assertRaisesRegex(ParameterError, "GBM importance weight.*better overlap"):
                    option.true_measure(1024, return_weights=True)
                with self.assertRaisesRegex(ParameterError, "GBM importance weight.*better overlap"):
                    CubQMCNetG(option, abs_tol=0.01).integrate()

    def test_unrepresentable_weighted_european_payoffs(self):
        cases = (
            (100.0, 2.60960125803658e-14, 3.023383144278805e307, 99.2318985767081),
            (1e-4, 0.46226192689999274, 1.8058627513502137e-306, 2.5783125214395256e-20),
        )
        sampler = DigitalNetB2(25, seed=7)
        for start, point, expected_weight, expected_payoff in cases:
            proposal = GeometricBrownianMotion(
                sampler, initial_value=start, drift=0.24, diffusion=0.005**2,
                decomp_type="Cholesky",
            )
            points = np.array([np.full(25, point), np.full(25, 0.5)])
            terminal_price = float(proposal._transform(points[:1])[0, -1])
            strike = 1.0 if start == 100.0 else nextafter(terminal_price, 0.0)
            option = FinancialOption(
                sampler, option="EUROPEAN", call_put="CALL", start_price=start,
                strike_price=strike, interest_rate=0.05, volatility=0.005,
                proposal=proposal,
            )
            for mode in ("warn", "raise"):
                settings = {"all": mode} if mode == "raise" else {"all": mode, "under": "ignore"}
                with self.subTest(start=start, mode=mode), np.errstate(**settings):
                    previous = np.geterr()
                    prices, weights = option.true_measure._importance_sampling_transform_r(points)
                    payoffs = option.g(prices)
                    self.assertTrue((np.isfinite(weights) & (weights > 0)).all())
                    self.assertAlmostEqual(float(weights[0]) / expected_weight, 1.0, places=10)
                    self.assertAlmostEqual(float(payoffs[0]) / expected_payoff, 1.0, places=10)
                    reference = [
                        float(Decimal.from_float(float(w)) * Decimal.from_float(float(g)))
                        for w, g in zip(weights, payoffs)
                    ]
                    self.assertEqual(reference[0], np.inf if start == 100.0 else 0.0)
                    self.assertTrue(np.isfinite(reference[1]) and reference[1] > 0)
                    self.assertEqual(option.f(points[1:]).item(), reference[1])
                    for batch in (points[:1], points):
                        with self.assertRaisesRegex(ParameterError, "importance-weighted payoff"):
                            option.f(batch)
                        self.assertEqual(np.geterr(), previous)

    def test_unrepresentable_weighted_payoffs_stop_integration(self):
        cases = (
            (CubMCCLTVec, IIDStdUniform, 256, 101.4325, 1e308, 0.2, -0.55, 1e305),
            (CubQMCNetG, DigitalNetB2, 1024, 105.6653, 1e308, 0.2, -0.55, 1e305),
            (CubQMCNetG, DigitalNetB2, 1024, 100.0, 1e-140, 0.005, 0.22, 1e-145),
        )
        for criterion, sampler_type, n, strike, payout, vol, drift, tol in cases:
            for mode in ("warn", "raise"):
                settings = {"all": mode} if mode == "raise" else {"all": mode, "under": "ignore"}
                sampler = sampler_type(1, seed=7)
                proposal = GeometricBrownianMotion(
                    sampler, initial_value=100, drift=drift, diffusion=vol**2,
                )
                option = FinancialOption(
                    sampler, option="DIGITAL", call_put="CALL", start_price=100,
                    strike_price=strike, interest_rate=0.05, volatility=vol,
                    digital_payout=payout, proposal=proposal,
                )
                with self.subTest(criterion=criterion.__name__, strike=strike, mode=mode):
                    with np.errstate(**settings):
                        previous = np.geterr()
                        with self.assertRaisesRegex(ParameterError, "importance-weighted payoff"):
                            criterion(option, abs_tol=tol, n_init=n, n_limit=n).integrate()
                        self.assertEqual(np.geterr(), previous)

    def test_weighted_payoff_preserves_representable_products(self):
        sampler = DigitalNetB2(1, seed=7, replications=2)
        option = FinancialOption(sampler, proposal=self.make_proposal(sampler), **self.model)
        tiny = np.finfo(float).tiny
        largest = np.finfo(float).max
        smallest = float.fromhex("0x0.0000000000001p-1022")
        points = np.full((2, 7, 1), 0.5)
        weights = np.broadcast_to([2.0, 2.0, 0.5, 2.0**-52, 2.0, 1.0, 1.0], (2, 7))
        values = np.array([0.0, 3.0, tiny, tiny, largest / 2, np.inf, np.nan])
        expected = np.array([0.0, 6.0, tiny / 2, smallest, largest, np.inf, np.nan])
        # The last two payoff inputs are independently nonfinite.
        for mode in ("warn", "raise"):
            settings = {"all": mode} if mode == "raise" else {"all": mode, "under": "ignore"}
            with (
                self.subTest(mode=mode),
                patch.object(
                    option.true_measure, "_importance_sampling_transform_r",
                    return_value=(points, weights),
                ),
                patch.object(option, "_g", return_value=np.stack([values, -values])),
                np.errstate(**settings),
            ):
                previous = np.geterr()
                actual = option.f(points)
                self.assertEqual(np.geterr(), previous)
                self.assertEqual(actual.shape, (2, 7))
                self.assertEqual(actual.dtype, expected.dtype)
                np.testing.assert_array_equal(actual, np.stack([expected, -expected]))

    def test_weighted_payoff_empty_batches(self):
        for replications in (None, 2):
            sampler = DigitalNetB2(1, seed=7, replications=replications)
            option = FinancialOption(sampler, proposal=self.make_proposal(sampler), **self.model)
            with self.subTest(replications=replications), np.errstate(all="raise"):
                actual = option.f(sampler(0))
                self.assertEqual(actual.shape, (0,) if replications is None else (2, 0))
                self.assertEqual(actual.dtype, np.dtype(float))

    def test_diffusion_allows_exactly_one_float64_step(self):
        sampler = DigitalNetB2(4, seed=7)
        target_diffusion = self.model["volatility"]**2
        for direction in (-np.inf, np.inf):
            adjacent = np.nextafter(target_diffusion, direction)
            farther = np.nextafter(adjacent, direction)
            for diffusion in (target_diffusion, adjacent):
                with self.subTest(diffusion=float(diffusion)):
                    proposal = self.make_proposal(sampler, diffusion=diffusion)
                    option = FinancialOption(sampler, proposal=proposal, **self.model)
                    self.assertEqual(option.proposal.diffusion, diffusion)
            with self.subTest(diffusion=float(farther)):
                proposal = self.make_proposal(sampler, diffusion=farther)
                with self.assertRaisesRegex(ParameterError, "one floating-point step"):
                    FinancialOption(sampler, proposal=proposal, **self.model)

    def test_proposal_matching_preserves_numpy_scalar_precision(self):
        sampler = DigitalNetB2(1, seed=7)
        model = dict(self.model, start_price=30.1, volatility=0.2)
        params = dict(initial_value=model["start_price"], diffusion=0.04)
        for name in params:
            with self.subTest(parameter=name):
                rounded = dict(params, **{name: np.float32(params[name])})
                self.assertNotEqual(float(rounded[name]), params[name])
                proposal = self.make_proposal(sampler, **rounded)
                with self.assertRaisesRegex(ParameterError, f"proposal {name} must match"):
                    FinancialOption(sampler, proposal=proposal, **model)

    def test_literal_diffusion_matches_volatility_point_two(self):
        sampler = DigitalNetB2(1, seed=7)
        model = dict(self.model, volatility=0.2)
        proposal = self.make_proposal(sampler, diffusion=0.04)
        option = FinancialOption(sampler, option="EUROPEAN", proposal=proposal, **model)
        self.assertEqual(option.proposal.diffusion, 0.04)
        self.assertEqual(option.true_measure.target.diffusion, 0.2**2)
        points = sampler(8)
        draw = norm.ppf(points[..., 0])
        log_returns = proposal.drift - proposal.diffusion / 2 + np.sqrt(proposal.diffusion) * draw
        target_log = norm.logpdf(log_returns, model["interest_rate"] - 0.2**2 / 2, 0.2)
        proposal_log = norm.logpdf(log_returns, proposal.drift - proposal.diffusion / 2, np.sqrt(0.04))
        prices = model["start_price"] * np.exp(log_returns)
        expected = np.maximum(prices - model["strike_price"], 0) * np.exp(-model["interest_rate"])
        np.testing.assert_allclose(option.f(points), expected * np.exp(target_log - proposal_log), rtol=2e-13, atol=1e-14)

    def test_literal_diffusion_preserves_proposal_on_multilevel_spawn(self):
        sampler = DigitalNetB2(4, seed=7, replications=2)
        model = dict(self.model, volatility=0.2)
        proposal = self.make_proposal(sampler, diffusion=0.04, decomp_type="BrownianBridge")
        option = FinancialOption(sampler, proposal=proposal, **model)
        for level, child in enumerate(option.spawn([0, 1])):
            with self.subTest(level=level):
                self.assertEqual(child.proposal.diffusion, 0.04)
                self.assertEqual(child.true_measure.target.diffusion, 0.2**2)
                self.assertEqual(child.proposal.drift, proposal.drift)
                self.assertEqual(child.proposal.decomp_type, proposal.decomp_type)
                self.assertIs(child.proposal.discrete_distrib, child.sampler)
                points = child.sampler(8)
                paths, weights = child.true_measure._importance_sampling_transform_r(points)
                result = child.f(points)
                self.assertEqual(result.shape, (2, 2, 8))
                self.assertTrue(np.isfinite(result).all())
                np.testing.assert_allclose(result, child.g(paths) * weights)

    def test_invalid_proposals(self):
        class CertifiedGBMSubclass(GeometricBrownianMotion):
            @property
            def effective_range(self):
                return np.tile([0.0, np.inf], (self.d, 1))

        sampler = DigitalNetB2(4, seed=7)
        invalid = [
            ("initial value", self.make_proposal(sampler, initial_value=32),
             ParameterError, "proposal initial_value must match start_price"),
            ("diffusion", self.make_proposal(sampler, diffusion=0.36),
             ParameterError, r"proposal diffusion must match volatility \*\* 2"),
            ("manual-weight mismatch", self.make_proposal(
                sampler, initial_value=32, diffusion=0.36, decomp_type="Cholesky"
            ), ParameterError, "proposal initial_value must match start_price"),
            ("spawn mismatch", self.make_proposal(
                sampler, initial_value=32, diffusion=0.36, decomp_type="BrownianBridge",
                monitoring_times=[1, 0.5, 0.25, 0.75],
            ), ParameterError, "proposal initial_value must match start_price"),
            ("initial value one ULP away", self.make_proposal(
                sampler, initial_value=np.nextafter(30.0, np.inf)
            ), ParameterError, "proposal initial_value must match start_price"),
            ("diffusion two ULPs away", self.make_proposal(
                sampler, diffusion=np.nextafter(np.nextafter(0.25, np.inf), np.inf)
            ), ParameterError, r"proposal diffusion must match volatility \*\* 2"),
            ("subclass", CertifiedGBMSubclass(sampler), ParameterError, "built-in"),
            ("brownian", BrownianMotion(sampler), ParameterError, "standalone"),
            ("gaussian", Gaussian(sampler), ParameterError, "standalone"),
            ("composed", GeometricBrownianMotion(Uniform(sampler)), ParameterError, "standalone"),
            ("dimension", self.make_proposal(DigitalNetB2(2, seed=7)), DimensionError, "dimensions"),
            ("horizon", self.make_proposal(sampler, t_final=2), ParameterError, "horizon"),
            ("grid", self.make_proposal(
                sampler, decomp_type="BrownianBridge", monitoring_times=[0.2, 0.5, 0.8, 1]
            ), ParameterError, "monitoring"),
            ("sampler", self.make_proposal(DigitalNetB2(4, seed=7)), ParameterError, "discrete distribution"),
            ("importance", ImportanceSampling(Uniform(sampler), Uniform(sampler)), ParameterError, "standalone"),
        ]
        for name, proposal, error, message in invalid:
            with self.subTest(case=name):
                with self.assertRaisesRegex(error, message):
                    FinancialOption(sampler, proposal=proposal, **self.model)
        with self.assertRaisesRegex(ParameterError, "discrete distribution"):
            FinancialOption(
                Uniform(sampler), proposal=self.make_proposal(sampler), **self.model
            )

    def test_integration_data_displays_proposal_only_under_importance_sampling(self):
        sampler = DigitalNetB2(4, seed=7)
        proposal = self.make_proposal(sampler)
        option = FinancialOption(sampler, proposal=proposal, **self.model)
        ordinary = FinancialOption(sampler, proposal=None, **self.model)
        self.assertIs(option.proposal, proposal)
        self.assertNotIn("proposal", option.parameters)
        self.assertEqual(repr(option), repr(ordinary))
        self.assertIn("proposal", option.true_measure.parameters)
        measure_repr = repr(option.true_measure)
        self.assertRegex(measure_repr, r"(?m)^    proposal +GeometricBrownianMotion ")

        _, data = CubQMCSobolG(option, abs_tol=0.01).integrate()
        data_repr = repr(data)
        self.assertIn(f"\n{option!r}\n{measure_repr}\n", data_repr)
        self.assertEqual(data_repr.count(f"\n{measure_repr}\n"), 1)

    def test_no_implicit_importance_sampling(self):
        sampler = DigitalNetB2(4, seed=7)
        chained = FinancialOption(BrownianMotion(sampler))
        with self.assertRaises(ParameterError):
            chained(4)
        terminal = ImportanceSampling(Uniform(sampler), Uniform(sampler))
        with self.assertRaisesRegex(ParameterError, "cannot be used as a sampler"):
            FinancialOption(terminal)

    def test_spawn_preserves_laws_and_child_sampler(self):
        sampler = DigitalNetB2(4, seed=7, replications=3)
        proposal = self.make_proposal(
            sampler, decomp_type="BrownianBridge",
            monitoring_times=[1, 0.5, 0.25, 0.75],
        )
        option = FinancialOption(sampler, proposal=proposal, **self.model)
        children = option.spawn([0, 1])
        for level, child in enumerate(children):
            with self.subTest(level=level):
                self.assertEqual(child.level, level)
                self.assertEqual(child.d, 2 * 2**level)
                self.assertIsNot(child.sampler, sampler)
                self.assertIsNot(child.true_measure, option.true_measure)
                self.assertIsNot(child.proposal, proposal)
                self.assertIs(child.proposal.discrete_distrib, child.sampler)
                self.assertIs(child.true_measure.target.discrete_distrib, child.sampler)
                self.assertIs(child.true_measure.proposal, child.proposal)
                for field in ("initial_value", "drift", "diffusion", "decomp_type", "t"):
                    self.assertEqual(getattr(child.proposal, field), getattr(proposal, field))
                self.assertEqual(child.true_measure.target.drift, self.model["interest_rate"])
                self.assertEqual(child.true_measure.target.initial_value, self.model["start_price"])
                self.assertEqual(child.true_measure.target.diffusion, self.model["volatility"]**2)
                self.assertNotEqual(child.proposal.drift, child.true_measure.target.drift)
                self.assertNotEqual(child.proposal.decomp_type, child.true_measure.target.decomp_type)
                np.testing.assert_array_equal(
                    child.proposal.time_vec, child.true_measure.target.time_vec
                )
                self.assertEqual(child(8).shape, (2, 3, 8))
                self.assertTrue(np.isfinite(child(8)).all())

    def test_multilevel_weighted_coarse_and_fine(self):
        for level in (0, 1):
            with self.subTest(level=level):
                sampler = DigitalNetB2(2 * 2**level, seed=7, replications=3)
                proposal = self.make_proposal(sampler)
                option = FinancialOption(
                    sampler, proposal=proposal, level=level, **self.model
                )
                points = sampler(16)
                prices = proposal._transform(points)
                weights = self.reference_ratio(prices, option.true_measure.target, proposal)
                fine = option.payoff(prices) * option.discount_factor
                coarse = (
                    np.zeros_like(fine) if level == 0
                    else option.payoff(prices[..., 1::2]) * option.discount_factor
                )
                expected = np.stack([coarse, fine]) * weights
                with np.errstate(all="raise"):
                    actual = option.f(points)
                self.assertEqual(option.d_indv, (2,))
                self.assertEqual(option.d_comb, (2,))
                self.assertEqual(actual.shape, (2, 3, 16))
                if level == 0:
                    np.testing.assert_array_equal(actual[0], 0.0)
                np.testing.assert_allclose(actual, expected, rtol=3e-13)

    def test_proposals_across_payoffs_and_levels(self):
        sampler = DigitalNetB2(4, seed=7)
        points = sampler(64)
        driver = ndtri(points).cumsum(axis=-1) / 2
        times = np.arange(1, 5) / 4
        model = dict(self.model, decomp_type="Cholesky")
        variants = [dict(option=name) for name in ("EUROPEAN", "DIGITAL", "LOOKBACK")]
        variants.extend(
            dict(option="ASIAN", asian_mean=mean, asian_mean_quadrature_rule=rule)
            for mean in ("ARITHMETIC", "GEOMETRIC") for rule in ("RIGHT", "TRAPEZOIDAL")
        )
        variants.extend(
            dict(option="BARRIER", barrier_price=price, barrier_in_out=direction)
            for price in (25, 40) for direction in ("IN", "OUT")
        )
        identity = self.make_proposal(sampler, drift=0.05, decomp_type="Cholesky")
        shifted = self.make_proposal(sampler, drift=0.30, decomp_type="Cholesky")
        prices = 30 * np.exp((0.30 - 0.125) * times + 0.5 * driver)
        weights = np.exp(-0.5 * driver[:, -1] - 0.125)
        for variant in variants:
            for side in ("CALL", "PUT"):
                for level in (None, 1):
                    with self.subTest(**variant, side=side, level=level):
                        args = dict(model, **variant, call_put=side, level=level)
                        ordinary = FinancialOption(sampler, **args)
                        same = FinancialOption(sampler, proposal=identity, **args)
                        tilted = FinancialOption(sampler, proposal=shifted, **args)
                        np.testing.assert_array_equal(same.f(points), ordinary.f(points))
                        # Test the weighting contract independently of how each
                        # payoff is defined. Both levels use the full path ratio.
                        fine = ordinary.payoff(prices)
                        if level is not None:
                            fine = np.stack([ordinary.payoff(prices[:, 1::2]), fine])
                        expected = np.exp(-0.05) * fine * weights
                        np.testing.assert_allclose(
                            tilted.f(points), expected, rtol=2e-13, atol=2e-13
                        )

    def test_european_drifted_proposal_against_exact_value(self):
        sampler = DigitalNetB2(4, seed=7)
        proposal = self.make_proposal(sampler, drift=0.30)
        for call_put in ("CALL", "PUT"):
            with self.subTest(side=call_put):
                option = FinancialOption(
                    sampler, option="EUROPEAN", call_put=call_put,
                    proposal=proposal, **self.model,
                )
                values = option(2**14)
                self.assertTrue(np.isfinite(values).all())
                self.assertLess(abs(values.mean() - option.get_exact_value()), 0.005)
                samples, weights = option.true_measure.gen_samples(
                    64, return_weights=True
                )
                np.testing.assert_allclose(
                    option.f(sampler(64)), option.g(samples) * weights,
                    rtol=2e-14, atol=1e-14,
                )

    def test_deterministic_numerical_sanity(self):
        for mean in ("ARITHMETIC", "GEOMETRIC"):
            for call_put, theta in (("CALL", 0.5), ("PUT", -0.5)):
                with self.subTest(mean=mean, side=call_put):
                    sampler = DigitalNetB2(4, seed=7)
                    args = dict(
                        self.model, asian_mean=mean, asian_mean_quadrature_rule="RIGHT",
                        call_put=call_put,
                    )
                    ordinary = FinancialOption(sampler, **args)
                    proposal = self.make_proposal(
                        sampler, drift=self.model["interest_rate"] + self.model["volatility"] * theta
                    )
                    importance = FinancialOption(sampler, proposal=proposal, **args)
                    reference = ordinary(2**16).mean()
                    estimate = importance(2**14).mean()
                    self.assertLess(abs(estimate - reference), 0.005)
                    if mean == "GEOMETRIC":
                        exact = ordinary.get_exact_value()
                        self.assertLess(abs(reference - exact), 0.005)
                        self.assertLess(abs(estimate - exact), 0.005)


if __name__ == "__main__":
    unittest.main()
