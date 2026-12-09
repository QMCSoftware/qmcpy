import unittest
import warnings
from qmcpy import (
    CubQMCAmericanG,
    CubQMCLatticeG,
    CubQMCNetG,
    CubQMCRepStudentT,
    DigitalNetB2,
    FinancialOption,
    Halton,
    IIDStdUniform,
    Lattice,
    Sobol,
)
from qmcpy.util import CubatureWarning, ParameterError, ParameterWarning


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
        with self.assertRaises(ParameterError):
            CubQMCAmericanG(opt, n_train=0)
        with self.assertRaises(ParameterError):
            CubQMCAmericanG(opt, n_train=-10)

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
        sol, dat = CubQMCAmericanG(ao, n_train=2**9, n_init=2**8, n_limit=2**14).integrate()
        now = ao.strike_price - ao.start_price
        self.assertEqual(float(sol), float(now))
        self.assertEqual(float(dat.solution), float(now))
        if hasattr(dat, "comb_bound_low"):
            self.assertGreaterEqual(float(dat.comb_bound_low), float(now))

    def test_conflicting_inputs_warning(self):
        ao = FinancialOption(Sobol(self.d, seed=7), option="AMERICAN", call_put="PUT", **self.opt_params)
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
            n_limit=2**10,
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


if __name__ == "__main__":
    unittest.main()
