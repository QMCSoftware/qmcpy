"""Regression tests for the multilevel bias (remaining weak error) estimates.

With level corrections Y_l = E[P_l - P_{l-1}] = c 2^{-alpha l}, the bias after the
finest level L is sum_{l>L} Y_l = Y_L / (2^alpha - 1). The estimators previously
extrapolated to level L+1 before summing the tail, so they returned
Y_L 2^{-alpha} / (2^alpha - 1), which is too small by a factor of 2^alpha. That
under-estimate made CubMLQMCCont and CubMLMCCont stop at too coarse a level and
miss the requested tolerance.

The remaining-error formula is the one in Giles (2015), Multilevel Monte Carlo
methods, Acta Numerica 24, Sec. 3.1, and Giles (2008), Operations Research 56(3),
Sec. 4.2 (the bias estimate preceding eq. (10)).
"""

import unittest
from types import SimpleNamespace

import numpy as np

from qmcpy import (
    CubMLMC,
    CubMLMCCont,
    CubMLQMC,
    CubMLQMCCont,
    DigitalNetB2,
    FinancialOption,
    IIDStdUniform,
)

SEED = 1
ASIAN_GEOMETRIC = dict(option="ASIAN", asian_mean="GEOMETRIC")
# Halving the number of time steps quadruples the leading trapezoidal bias.
# Quarter the spot and strike to retain that bias with lower payoff variance.
MLMC_GEOMETRIC = dict(
    ASIAN_GEOMETRIC, d_coarsest=1, start_price=30 / 4, strike_price=35 / 4
)


class MultilevelBiasEstimateTest(unittest.TestCase):

    def _level_means(self, levels, alpha, c=0.3):
        return c * 2.0 ** (-alpha * np.arange(levels))

    def test_mlqmc_bias_estimate(self):
        sc = CubMLQMC(FinancialOption(DigitalNetB2(seed=7, replications=4)), abs_tol=1e-2)
        for alpha in [1.0, 1.5, 2.0]:
            for levels in [3, 5]:
                with self.subTest(alpha=alpha, levels=levels):
                    means = self._level_means(levels, alpha)
                    data = SimpleNamespace(levels=levels, mean_level_reps=np.tile(means[:, None], (1, 4)))
                    sc._update_bias_estimate(data)
                    expected = means[-1] / (2**alpha - 1)
                    self.assertAlmostEqual(data.bias_estimate, expected, places=12)

    def test_mlmc_cont_bias_estimate(self):
        sc = CubMLMCCont(FinancialOption(IIDStdUniform(seed=7)), abs_tol=1e-2)
        for alpha in [1.0, 2.0]:
            levels = 5
            with self.subTest(alpha=alpha):
                means = self._level_means(levels, alpha)
                n_level = np.full(levels, 100)
                data = SimpleNamespace(sum_level=np.vstack([means * n_level, means**2 * n_level]), n_level=n_level)
                expected = means[-1] / (2**alpha - 1)
                self.assertAlmostEqual(float(sc._bias(data, levels - 1)), expected, places=12)

    def test_mlmc_bias_estimate(self):
        # CubMLMC uses the max over the three finest corrections extrapolated to
        # level L (Giles 2015, Sec. 3.1); data.levels is the finest level index.
        sc = CubMLMC(FinancialOption(IIDStdUniform(seed=7)), abs_tol=1e-2)
        for alpha in [1.0, 1.5, 2.0]:
            for finest in [3, 5]:
                with self.subTest(alpha=alpha, finest=finest, case="geometric"):
                    means = self._level_means(finest + 1, alpha)
                    data = SimpleNamespace(levels=finest, mean_level=means, alpha=alpha)
                    expected = means[-1] / (2**alpha - 1)
                    self.assertAlmostEqual(float(sc._bias(data)), expected, places=12)
                with self.subTest(alpha=alpha, finest=finest, case="small_finest"):
                    # If Y_L is unusually small, Y_{L-1} extrapolated to L dominates.
                    means = self._level_means(finest + 1, alpha)
                    means[-1] *= 1e-3
                    data = SimpleNamespace(levels=finest, mean_level=means, alpha=alpha)
                    expected = means[-2] / 2**alpha / (2**alpha - 1)
                    self.assertAlmostEqual(float(sc._bias(data)), expected, places=12)

    def test_mlqmc_cont_theta_uses_finest_level_bias(self):
        # theta = clamp((bias / step_tol)^2, 0.01, 0.125). step_tol is chosen so
        # that (bias / step_tol)^2 = 0.09 lies inside the clamp; the old
        # extrapolation to level L+1 would give 0.09 / 4^alpha instead.
        sc = CubMLQMCCont(FinancialOption(DigitalNetB2(seed=7, replications=4)), abs_tol=1e-2)
        for alpha in [1.0, 1.5]:
            for levels in [3, 5]:
                with self.subTest(alpha=alpha, levels=levels):
                    means = self._level_means(levels, alpha)
                    data = SimpleNamespace(n_level=np.full(levels, 1024), mean_level_reps=np.tile(means[:, None], (1, 4)))
                    bias = means[-1] / (2**alpha - 1)
                    sc._update_theta(data, step_tol=bias / 0.3)
                    self.assertAlmostEqual(sc.theta, 0.09, places=12)


class MultilevelExactSolutionTest(unittest.TestCase):
    """Fixed-seed check of each multilevel criterion against the exact price.

    The geometric Asian call has a closed-form price in the infinite-dimensional
    (continuous monitoring) limit, ``FinancialOption.get_exact_value_inf_dim``,
    which is the quantity the multilevel estimators converge to. With SEED = 1,
    CubMLMCCont (err/tol 1.49) and CubMLQMCCont (err/tol 2.53) miss the tolerance
    before the bias fix. All four criteria meet it after the fix.
    """

    def _check(self, sc, abs_tol):
        exact = float(sc.integrand.get_exact_value_inf_dim())
        solution, _ = sc.integrate()
        self.assertLess(abs(float(solution) - exact), abs_tol)

    def test_cub_mlmc(self):
        fo = FinancialOption(IIDStdUniform(seed=SEED), **MLMC_GEOMETRIC)
        self._check(CubMLMC(fo, abs_tol=5e-3), 5e-3)

    def test_cub_mlmc_cont(self):
        fo = FinancialOption(IIDStdUniform(seed=SEED), **MLMC_GEOMETRIC)
        self._check(CubMLMCCont(fo, abs_tol=5e-3), 5e-3)

    def test_cub_mlqmc(self):
        fo = FinancialOption(DigitalNetB2(seed=SEED, replications=32), **ASIAN_GEOMETRIC)
        self._check(CubMLQMC(fo, abs_tol=3e-3), 3e-3)

    def test_cub_mlqmc_cont(self):
        fo = FinancialOption(DigitalNetB2(seed=SEED, replications=32), **ASIAN_GEOMETRIC)
        self._check(CubMLQMCCont(fo, abs_tol=3e-3), 3e-3)


if __name__ == "__main__":
    unittest.main()
