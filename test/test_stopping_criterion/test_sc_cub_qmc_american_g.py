import unittest
import warnings
import numpy as np
from qmcpy import (
    CubQMCAmericanG,
    CubQMCLatticeG,
    CubQMCNetG,
    CubQMCRepStudentT,
    DigitalNetB2,
    FinancialOption,
    Halton,
    IIDStdUniform,
    Kronecker,
    Lattice,
    Sobol,
    Uniform,
)
from qmcpy.util import CubatureWarning, MaxSamplesWarning, ParameterError, ParameterWarning


class TestCubQMCAmericanG(unittest.TestCase):

    def setUp(self):
        self.d = 10
        self.opt_params = {
            "volatility": 0.2,
            "start_price": 100.0,
            "strike_price": 100.0,
            "interest_rate": 0.05,
            "t_final": 1.0,
        }

    def test_non_american_rejection(self):
        euro_opt = FinancialOption(Sobol(self.d, seed=7), option="EUROPEAN", call_put="PUT", **self.opt_params)
        with self.assertRaises(ParameterError):
            CubQMCAmericanG(euro_opt)

    def test_invalid_n_train_parameter_error(self):
        opt = FinancialOption(Sobol(self.d, seed=7), option="AMERICAN", call_put="PUT", **self.opt_params)
        for n in (0, -10, 2.7, True):
            with self.subTest(n=n), self.assertRaises(ParameterError):
                CubQMCAmericanG(opt, n_train=n)

    def test_immediate_exercise_at_t0(self):
        # Deep ITM put with low volatility and positive interest rate:
        # immediate exercise payoff at t=0 is K - S0 = 100 - 50 = 50.
        # Discounted continuation value is lower than 50.
        param = dict(
            option="AMERICAN",
            call_put="PUT",
            volatility=0.01,
            start_price=50.0,
            strike_price=100.0,
            interest_rate=0.1,
        )
        ao = FinancialOption(Sobol(10, seed=7), **param)
        # The continuation estimate exhausts its budget, but exercise is certain.
        with self.assertWarns(MaxSamplesWarning):
            sol, dat = CubQMCAmericanG(ao, abs_tol=1e-12, n_train=64, n_init=32, n_limit=1024).integrate()
        now = ao.strike_price - ao.start_price
        self.assertEqual(float(sol), float(now))
        self.assertEqual(float(dat.solution), float(now))
        self.assertEqual(dat.comb_bound_low, now)
        self.assertEqual(dat.comb_bound_high, now)
        self.assertEqual(dat.comb_bound_diff, 0)
        self.assertTrue(dat.comb_flags)

    def test_conflicting_inputs_warning(self):
        ao = FinancialOption(Sobol(self.d, seed=7), option="AMERICAN", call_put="PUT", **self.opt_params)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ParameterWarning)
            warnings.simplefilter("ignore", CubatureWarning)
            CubQMCAmericanG(ao, stopping_criterion=CubQMCNetG(ao))
        sc1 = CubQMCNetG(ao, abs_tol=1.0, n_init=2**8, n_limit=2**10)
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            CubQMCAmericanG(ao, abs_tol=1e-4, stopping_criterion=sc1)
            warning_messages = [str(w.message) for w in caught_warnings if issubclass(w.category, ParameterWarning)]
            self.assertGreaterEqual(len(warning_messages), 1)
            self.assertTrue(any("Conflicting input values detected" in msg for msg in warning_messages))

    def test_iid_replications(self):
        # Test replications=1 and replications=2 for IID distribution
        iid1 = FinancialOption(IIDStdUniform(self.d, seed=7, replications=1), option="AMERICAN", call_put="PUT", **self.opt_params)
        sol1, _ = CubQMCAmericanG(iid1, abs_tol=1.0, n_train=64, n_init=64, n_limit=256).integrate()
        self.assertTrue(5.0 < sol1 < 7.0)

        iid2 = FinancialOption(IIDStdUniform(self.d, seed=7, replications=2), option="AMERICAN", call_put="PUT", **self.opt_params)
        with self.assertWarnsRegex(ParameterWarning, "replications"):
            sol2, _ = CubQMCAmericanG(iid2, abs_tol=1.0, n_train=64, n_init=64, n_limit=256).integrate()
        self.assertTrue(5.0 < sol2 < 7.0)

    def test_separate_training_sampler(self):
        ao = FinancialOption(Lattice(self.d, seed=7), option="AMERICAN", call_put="PUT", **self.opt_params)
        # Valid separate training sampler
        sc = CubQMCAmericanG(
            ao,
            abs_tol=0.2,
            n_train=2**9,
            n_init=2**8,
            n_limit=2**13,
            training_discrete_distrib=Sobol(self.d, seed=42),
        )
        sol, dat = sc.integrate()
        self.assertTrue(5.5 < sol < 6.5)

        # Incompatible dimension validation
        with self.assertRaises(ParameterError):
            CubQMCAmericanG(ao, training_discrete_distrib=Sobol(self.d + 1, seed=42))

        # Incompatible type validation
        with self.assertRaises(ParameterError):
            CubQMCAmericanG(ao, training_discrete_distrib="invalid_sampler")
        with self.assertRaises(ParameterError):
            CubQMCAmericanG(ao, training_discrete_distrib=ao.discrete_distrib)

    def test_pricing_limit(self):
        f = FinancialOption(Sobol(2, seed=7), option="AMERICAN", call_put="PUT", **self.opt_params)
        with self.assertRaisesRegex(ParameterError, "n_limit"):
            CubQMCAmericanG(f, n_train=64, n_init=64, n_limit=64).integrate()

    def test_kronecker(self):
        s = Kronecker(2, seed=7, generating_vector="RICHTMYER")
        f = FinancialOption(s, option="AMERICAN", call_put="PUT", **self.opt_params)
        inner = CubQMCAmericanG(f)._select_inner_stopping_criterion()
        np.testing.assert_array_equal(inner.discrete_distrib.gen_vec, s.gen_vec)
        fixed = Kronecker(2, seed=7, shift=[0.1, 0.2])
        with self.assertRaisesRegex(ParameterError, "random shifts"):
            CubQMCAmericanG(FinancialOption(fixed, option="AMERICAN", call_put="PUT", **self.opt_params))

    def test_saved_policy(self):
        s = Sobol(2, seed=7, replications=4)
        f = FinancialOption(s, option="AMERICAN", call_put="PUT", **self.opt_params)
        sc = CubQMCAmericanG(f, abs_tol=1, n_train=64, n_init=64)
        _, first = sc.integrate()
        sc.integrate()
        np.testing.assert_array_equal(first.integrand.betas, first.betas)
        np.testing.assert_allclose(first.integrand.f(first.xfull), first.yfull)
        self.assertEqual(first.n_train, 64)
        self.assertEqual(first.n_train_total, 4 * 64)

    def test_sobol_american_put(self):
        opt = FinancialOption(Sobol(self.d, seed=7), option="AMERICAN", call_put="PUT", **self.opt_params)
        sc = CubQMCAmericanG(opt, abs_tol=0.1, n_train=2**11)
        solution, data = sc.integrate()

        # American put price under these parameters is ~6.0 - 6.1
        self.assertTrue(5.5 < solution < 6.5)
        self.assertEqual(data.n_train, 2**11)
        self.assertIsNotNone(data.betas)
        self.assertGreater(data.time_train, 0)

    def test_lattice_american_put(self):
        opt = FinancialOption(Lattice(self.d, seed=7), option="AMERICAN", call_put="PUT", **self.opt_params)
        sc = CubQMCAmericanG(opt, abs_tol=0.1, n_train=2**11)
        solution, data = sc.integrate()
        self.assertTrue(5.5 < solution < 6.5)

    def test_halton_american_put(self):
        opt = FinancialOption(Halton(self.d, seed=7), option="AMERICAN", call_put="PUT", **self.opt_params)
        sc = CubQMCAmericanG(opt, abs_tol=0.1, n_train=2**11)
        solution, data = sc.integrate()
        self.assertTrue(5.5 < solution < 6.5)

    def test_iid_american_put(self):
        opt = FinancialOption(IIDStdUniform(self.d, seed=7), option="AMERICAN", call_put="PUT", **self.opt_params)
        sc = CubQMCAmericanG(opt, abs_tol=0.1, n_train=2**11)
        solution, data = sc.integrate()
        self.assertTrue(5.5 < solution < 6.5)

    def test_training_size_stability(self):
        # Verify pricing stays stable as training sample size increases
        prices = []
        for n_tr in [2**9, 2**11, 2**12]:
            opt = FinancialOption(Sobol(self.d, seed=7), option="AMERICAN", call_put="PUT", **self.opt_params)
            sc = CubQMCAmericanG(opt, abs_tol=0.05, n_train=n_tr)
            sol, _ = sc.integrate()
            prices.append(sol)

        # Differences across training sizes should be small
        self.assertLess(max(prices) - min(prices), 0.2)

    def test_replicated_lattice_american_put(self):
        opt = FinancialOption(Lattice(self.d, seed=7, replications=16), option="AMERICAN", call_put="PUT", **self.opt_params)
        sc = CubQMCAmericanG(opt, abs_tol=0.1, n_train=2**11)
        solution, data = sc.integrate()
        self.assertTrue(5.5 < solution < 6.5)

    def test_custom_stopping_criterion(self):
        opt = FinancialOption(Sobol(self.d, seed=7, replications=16), option="AMERICAN", call_put="PUT", **self.opt_params)
        sc = CubQMCAmericanG(opt, abs_tol=0.1, n_train=2**11, stopping_criterion=CubQMCRepStudentT)
        solution, data = sc.integrate()
        self.assertTrue(5.5 < solution < 6.5)

    def test_mismatched_integrand_rejection(self):
        opt1 = FinancialOption(Sobol(self.d, seed=7), option="AMERICAN", call_put="PUT", **self.opt_params)
        opt2 = FinancialOption(Sobol(self.d + 1, seed=7), option="AMERICAN", call_put="PUT", **self.opt_params)
        sc_other = CubQMCNetG(opt2, abs_tol=1.0, n_init=2**8, n_limit=2**10)
        with self.assertRaises(ParameterError):
            CubQMCAmericanG(opt1, stopping_criterion=sc_other)

    def test_tolerance_forwarding_to_custom_criterion(self):
        opt = FinancialOption(Sobol(self.d, seed=7), option="AMERICAN", call_put="PUT", **self.opt_params)
        sc_inner = CubQMCNetG(opt, abs_tol=1.0, rel_tol=0.0, n_init=2**8, n_limit=2**10)
        sc_wrapper = CubQMCAmericanG(opt, abs_tol=1.0, rel_tol=0.0, stopping_criterion=sc_inner)
        sc_wrapper.set_tolerance(abs_tol=0.01, rel_tol=0.05)
        self.assertEqual(sc_wrapper.abs_tol, 0.01)
        self.assertEqual(sc_wrapper.rel_tol, 0.05)
        self.assertEqual(sc_inner.abs_tol, 0.01)
        self.assertEqual(sc_inner.rel_tol, 0.05)

    def test_lattice_order_check(self):
        # Lattice with order='LINEAR' should preserve order and select CubQMCRepStudentT with 32 replications
        opt = FinancialOption(Lattice(self.d, seed=7, order="LINEAR"), option="AMERICAN", call_put="PUT", **self.opt_params)
        sc = CubQMCAmericanG(opt, abs_tol=0.2, n_train=64, n_init=64, n_limit=2**12)
        inner_sc = sc._select_inner_stopping_criterion()
        self.assertIsInstance(inner_sc, CubQMCRepStudentT)
        self.assertEqual(inner_sc.discrete_distrib.order, "LINEAR")
        self.assertEqual(inner_sc.discrete_distrib.replications, 32)

    def test_pricing_sampler_preserved_in_data(self):
        # When using Halton with replications=1, pricing integrand is replicated with replications=32
        opt = FinancialOption(Halton(self.d, seed=7, replications=1), option="AMERICAN", call_put="PUT", **self.opt_params)
        sc = CubQMCAmericanG(opt, abs_tol=1.0, n_train=64, n_init=64, n_limit=2**12)
        _, data = sc.integrate()
        self.assertEqual(data.discrete_distrib.replications, 32)

    def test_default_cub_qmc_rep_student_t_32_replications(self):
        for distrib in [Sobol(self.d, seed=7), Lattice(self.d, seed=7), Halton(self.d, seed=7)]:
            opt = FinancialOption(distrib, option="AMERICAN", call_put="PUT", **self.opt_params)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                sc = CubQMCAmericanG(opt, abs_tol=0.2, n_train=2**8, n_init=2**6, n_limit=2**12)
                inner_sc = sc._select_inner_stopping_criterion()
                sol, data = sc.integrate()
            cub_warnings = [w for w in caught if issubclass(w.category, CubatureWarning)]
            self.assertEqual(len(cub_warnings), 0)
            self.assertIsInstance(inner_sc, CubQMCRepStudentT)
            self.assertEqual(inner_sc.discrete_distrib.replications, 32)
            self.assertEqual(data.discrete_distrib.replications, 32)
            self.assertTrue(5.5 < sol < 6.5)

    def test_replicated_sampler_preserves_options(self):
        opt = FinancialOption(DigitalNetB2(self.d, seed=7, order="GRAY"), option="AMERICAN", call_put="PUT", **self.opt_params)
        sc = CubQMCAmericanG(opt, abs_tol=0.2, n_train=64, n_init=64, n_limit=2**12)
        inner_sc = sc._select_inner_stopping_criterion()
        self.assertIsInstance(inner_sc, CubQMCRepStudentT)
        self.assertEqual(inner_sc.discrete_distrib.order, "GRAY")
        self.assertEqual(inner_sc.discrete_distrib.replications, 32)

    def test_explicit_cone_criterion_class_warns_once(self):
        for make_distrib, sc_cls in [(Sobol, CubQMCNetG), (Lattice, CubQMCLatticeG)]:
            opt = FinancialOption(make_distrib(self.d, seed=7), option="AMERICAN", call_put="PUT", **self.opt_params)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                sc = CubQMCAmericanG(
                    opt,
                    abs_tol=0.2,
                    n_train=2**8,
                    n_init=2**8,
                    n_limit=2**12,
                    stopping_criterion=sc_cls,
                )
                inner_sc = sc._select_inner_stopping_criterion()
                sol, data = sc.integrate()
            cub_warnings = [w for w in caught if issubclass(w.category, CubatureWarning)]
            self.assertEqual(len(cub_warnings), 1)
            self.assertIsInstance(inner_sc, sc_cls)
            self.assertTrue(data.discrete_distrib.no_replications)
            self.assertTrue(5.5 < sol < 6.5)

    def test_explicit_cone_criterion_instance_warns_once(self):
        for make_distrib, sc_cls in [(Sobol, CubQMCNetG), (Lattice, CubQMCLatticeG)]:
            opt = FinancialOption(make_distrib(self.d, seed=7), option="AMERICAN", call_put="PUT", **self.opt_params)
            inner_instance = sc_cls(opt, abs_tol=0.2, n_init=2**8, n_limit=2**12)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                sc = CubQMCAmericanG(
                    opt,
                    abs_tol=0.2,
                    n_train=2**8,
                    n_init=2**8,
                    n_limit=2**12,
                    stopping_criterion=inner_instance,
                )
                selected = sc._select_inner_stopping_criterion()
                sol, data = sc.integrate()
            cub_warnings = [w for w in caught if issubclass(w.category, CubatureWarning)]
            self.assertEqual(len(cub_warnings), 1)
            self.assertIs(selected, inner_instance)
            self.assertTrue(data.discrete_distrib.no_replications)
            self.assertTrue(5.5 < sol < 6.5)

    def test_explicit_rep_student_t_no_cubature_warning(self):
        opt = FinancialOption(Sobol(self.d, seed=7, replications=8), option="AMERICAN", call_put="PUT", **self.opt_params)
        inner_instance = CubQMCRepStudentT(opt, abs_tol=0.2, n_init=64, n_limit=2**12)
        for sc_arg in [CubQMCRepStudentT, inner_instance]:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                sc = CubQMCAmericanG(
                    opt,
                    abs_tol=0.2,
                    n_train=2**8,
                    n_init=64,
                    n_limit=2**12,
                    stopping_criterion=sc_arg,
                )
                sol, _ = sc.integrate()
            cub_warnings = [w for w in caught if issubclass(w.category, CubatureWarning)]
            self.assertEqual(len(cub_warnings), 0)
            self.assertTrue(5.5 < sol < 6.5)

    def test_composed_input_measure_preserved(self):
        put = dict(option="AMERICAN", call_put="PUT", start_price=100.0, volatility=0.2, interest_rate=0.0)
        for r in (32, None):
            s = Uniform(Sobol(1, seed=7, replications=r), 0.7, 0.9)
            f = FinancialOption(s, strike_price=100.0, **put)
            price, data = CubQMCAmericanG(f, abs_tol=0.1, n_init=64, n_train=64).integrate()
            self.assertIsInstance(data.integrand.sampler, Uniform)
            self.assertAlmostEqual(float(price), 0.0)
            self.assertTrue(bool(data.comb_flags))

        # Multi-date composed measure (exercises training + pricing measure preservation)
        s_multi = Uniform(Sobol(4, seed=7), 0.7, 0.9)
        f_multi = FinancialOption(s_multi, strike_price=100.0, **put)
        price_multi, data_multi = CubQMCAmericanG(f_multi, abs_tol=0.1, n_init=64, n_train=64).integrate()
        self.assertIsInstance(data_multi.integrand.sampler, Uniform)
        self.assertAlmostEqual(float(price_multi), 0.0)

        # Replicated IID with composed Uniform measure
        s_iid = Uniform(IIDStdUniform(1, seed=7, replications=2), 0.7, 0.9)
        f_iid = FinancialOption(s_iid, strike_price=100.0, **put)
        with self.assertWarnsRegex(ParameterWarning, "replications"):
            price_iid, data_iid = CubQMCAmericanG(f_iid, abs_tol=0.5, n_init=64, n_limit=256, n_train=64).integrate()
        self.assertIsInstance(data_iid.integrand.sampler, Uniform)
        self.assertAlmostEqual(float(price_iid), 0.0)

    def test_sobol_shift(self):
        params = dict(self.opt_params, volatility=0.01, interest_rate=0, call_put="PUT")
        exact = FinancialOption(Sobol(1, seed=0), option="EUROPEAN", **params).get_exact_value()

        def put(method, reps):
            s = Sobol(1, seed=0, randomize=method, replications=reps)
            return FinancialOption(s, option="AMERICAN", **params)

        for reps in (None, 32):
            with self.subTest(replications=reps):
                with self.assertRaisesRegex(ParameterError, "LMS"):
                    CubQMCAmericanG(put("LMS", reps))
                _, d = CubQMCAmericanG(put("LMS DS", reps), abs_tol=0.02, n_train=64, n_init=64, n_limit=2048).integrate()
                self.assertTrue(d.comb_flags)
                self.assertTrue(d.comb_bound_low <= exact <= d.comb_bound_high)

    def test_iid_zero_pilot(self):
        for atol, rtol in ((0, 1e-3), (1e-7, 0)):
            with self.subTest(abs_tol=atol), self.assertWarnsRegex(CubatureWarning, "European put"), np.errstate(all="raise"):
                f = FinancialOption(IIDStdUniform(1, seed=0), option="AMERICAN", call_put="PUT",
                                    **dict(self.opt_params, strike_price=40, interest_rate=0))
                _, d = CubQMCAmericanG(f, abs_tol=atol, rel_tol=rtol, n_train=64, n_init=64, n_limit=4096).integrate()
                self.assertEqual(d.n_total, 128)
                self.assertEqual(d.bound_high, 0)
                self.assertFalse(d.comb_flags)
                self.assertTrue(d.compute_flags)

    def test_iid_zero_pilot_with_positive_pricing_payoff(self):
        params = dict(self.opt_params, strike_price=60, interest_rate=0, call_put="PUT")
        exact = FinancialOption(
            IIDStdUniform(1, seed=4), option="EUROPEAN", **params
        ).get_exact_value()
        for atol, rtol, converged in ((0, 1e-3, False), (0.15, 0, False), (0.5, 0, True)):
            with self.subTest(abs_tol=atol, rel_tol=rtol):
                f = FinancialOption(IIDStdUniform(1, seed=4), option="AMERICAN", **params)
                solution, data = CubQMCAmericanG(
                    f, abs_tol=atol, rel_tol=rtol, n_train=64, n_init=64, n_limit=4096
                ).integrate()
                self.assertEqual(data.n_total, 128)
                self.assertEqual(data.sighat0, 0)
                self.assertGreater(data.sighat, 0)
                self.assertTrue(data.bound_low <= exact <= data.bound_high)
                # Clipping the lower bound at zero leaves the estimate off center.
                self.assertLess(data.bound_half_width, 0.15)
                self.assertGreater(data.bound_high - solution, 0.15)
                self.assertLess(data.bound_diff, 0.5)
                self.assertEqual(bool(data.comb_flags), converged)
                self.assertEqual(bool(data.compute_flags), not converged)

    def test_iid_all_zero_pricing_samples_with_fitted_exercise(self):
        params = dict(self.opt_params, strike_price=60, interest_rate=0, call_put="PUT")
        f = FinancialOption(IIDStdUniform(2, seed=35), option="AMERICAN", **params)
        with self.assertWarnsRegex(CubatureWarning, "IID pricing interval is zero"):
            _, data = CubQMCAmericanG(
                f, abs_tol=0, rel_tol=1e-3, n_train=64, n_init=64, n_limit=4096
            ).integrate()
        self.assertIsNotNone(data.betas[0])
        self.assertEqual(data.n_total, 128)
        self.assertEqual(data.sighat0, 0)
        self.assertEqual(data.bound_low, 0)
        self.assertEqual(data.bound_high, 0)
        self.assertFalse(data.comb_flags)
        self.assertTrue(data.compute_flags)

    def test_maturity_only(self):
        f = FinancialOption(Sobol(2, seed=0), option="AMERICAN", call_put="PUT",
                            **dict(self.opt_params, strike_price=40, interest_rate=0))
        with self.assertWarns(CubatureWarning):
            _, data = CubQMCAmericanG(f, abs_tol=1e-7, n_train=64, n_init=32, n_limit=1024).integrate()
        self.assertEqual(data.betas, [None])
        self.assertEqual(data.comb_bound_high, 0)
        self.assertGreater(data.european_put_bound, 1e-7)
        self.assertFalse(data.comb_flags)
        self.assertFalse(data.flags_indv)
        self.assertTrue(data.compute_flags)

    def test_restricted_support(self):
        for lo in (1e-8, 2e-8):
            f = FinancialOption(Uniform(Sobol(1, seed=0), lo, 1), option="AMERICAN", call_put="PUT",
                                **dict(self.opt_params, strike_price=30, interest_rate=0))
            price, data = CubQMCAmericanG(f, abs_tol=1e-10, n_train=64, n_init=32).integrate()
            self.assertEqual(price, 0)
            self.assertTrue(data.comb_flags)

    def test_deep_otm_one_date_no_false_convergence_at_zero(self):
        f = FinancialOption(
            Sobol(1, seed=0),
            option="AMERICAN",
            call_put="PUT",
            start_price=100.0,
            strike_price=40.0,
            volatility=0.2,
            interest_rate=0.0,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _, d = CubQMCAmericanG(f, abs_tol=1e-7).integrate()
        cub_warnings = [w for w in caught if issubclass(w.category, CubatureWarning)]
        self.assertEqual(len(cub_warnings), 1)
        exact = 5.848767468763836e-6
        covered = float(d.comb_bound_low) <= exact <= float(d.comb_bound_high)
        self.assertTrue(covered or not bool(d.comb_flags))

    def test_deep_otm_one_date_identity_wrapper_no_false_convergence(self):
        f = FinancialOption(
            Uniform(Sobol(1, seed=0), 0, 1),
            option="AMERICAN",
            call_put="PUT",
            start_price=100.0,
            strike_price=40.0,
            volatility=0.2,
            interest_rate=0.0,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _, d = CubQMCAmericanG(f, abs_tol=1e-7, n_train=64, n_limit=2**16).integrate()
        cub_warnings = [w for w in caught if issubclass(w.category, CubatureWarning)]
        self.assertEqual(len(cub_warnings), 1)
        exact = 5.848767468763836e-6
        covered = float(d.comb_bound_low) <= exact <= float(d.comb_bound_high)
        self.assertTrue(covered or not bool(d.comb_flags))

    def test_multidate_fixed_policy_convergence_and_policy_diagnostic(self):
        f = FinancialOption(
            Sobol(2, seed=0),
            option="AMERICAN",
            call_put="PUT",
            start_price=100.0,
            strike_price=100.0,
            volatility=0.2,
            interest_rate=0.0,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _, d = CubQMCAmericanG(f, n_train=1, n_init=1024, abs_tol=0.03).integrate()
        cub_warnings = [w for w in caught if issubclass(w.category, CubatureWarning)]
        param_warnings = [w for w in caught if issubclass(w.category, ParameterWarning)]
        self.assertEqual(len(cub_warnings), 0)
        self.assertEqual(len(param_warnings), 1)
        self.assertTrue(bool(d.comb_flags))
        self.assertTrue(d.policy_below_european_bound)
        self.assertGreater(d.european_put_bound, float(d.comb_bound_high))


if __name__ == "__main__":
    unittest.main()
