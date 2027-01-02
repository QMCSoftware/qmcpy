
import numpy as np
import pytest
import unittest

torch = pytest.importorskip("pymc")

from qmcpy import DigitalNetB2
from qmcpy.util import (
    DimensionError,
    ParameterError,
)
import numpy as np
from scipy import stats

class TestPyMC(unittest.TestCase):
    """Unit tests for PyMCWrapper"""

    def setUp(self):
        import pymc
        self.models = []
        # define models for tests
        with pymc.Model() as normal_model:
            pymc.Normal("x", mu=0.0, sigma=1.0)
        self.models.append({"model": normal_model, "dims":1, "name": "normal",
                            "mean": 0.0, "weight": lambda x: 1/stats.norm.pdf(x[:, 0], loc=0.0, scale=1.0),
                            "transform_unconstrained_to_constrained": lambda x: x,
                            "jac_unconstrained_to_constrained": lambda x: 1.0})

        with pymc.Model() as normal_model_with_shape:
            pymc.Normal("x", mu=0.0, sigma=1.0, shape=(2,3))
        self.models.append({"model": normal_model_with_shape, "dims":6, "name": "normal_with_shape",
                            "mean": np.zeros(6), "weight": lambda x: 1/np.prod(stats.norm.pdf(x.reshape(-1, 2,3), loc=np.zeros((2,3)), scale=np.ones((2,3))), (-2,-1)),
                            "transform_unconstrained_to_constrained": lambda x: x,
                            "jac_unconstrained_to_constrained": lambda x: 1.0})

        nu = 5.0
        with pymc.Model() as t_model:
            s = pymc.ChiSquared("s", nu=nu)
            pymc.Normal("x", mu=0.0, sigma=pymc.math.sqrt(nu/s))
        self.models.append({"model": t_model, "dims": 2, "name": "t_dist",
                            "mean": [nu, 0.0], "weight": lambda x: 1/(stats.norm.pdf(x[:,1], loc=0.0, scale=np.sqrt(nu/x[:,0]))*stats.chi2.pdf(x[:,0], df=nu)),
                            "transform_unconstrained_to_constrained": lambda x: np.stack([np.exp(x[:,0]), x[:,1]], axis=1),
                            "jac_unconstrained_to_constrained": lambda x: np.exp(x[:,0])})

        # test the observed variable is removed (only prior is sampled)
        with pymc.Model() as observed_t_model:
            s = pymc.ChiSquared("s", nu=nu)
            pymc.Normal("x", mu=0.0, sigma=pymc.math.sqrt(nu/s), observed=np.ones(3))
        self.models.append({"model": observed_t_model, "dims": 1, "name": "observed_t_dist",
                            "mean": [nu], "weight": lambda x: 1/(np.prod(stats.norm.pdf(x[:,1:], loc=0.0, scale=np.sqrt(nu/x[:,[0]])), axis=1)*stats.chi2.pdf(x[:,0], df=nu)),
                            "transform_unconstrained_to_constrained": np.exp,
                            "jac_unconstrained_to_constrained": lambda x: np.squeeze(np.exp(x))})

        with pymc.Model() as observed_normal_model:
            mu = pymc.Normal("mu", shape=2)
            pymc.MvNormal("y", mu=mu, cov=np.eye(2), observed=np.zeros((3, 2)))
        self.models.append({"model": observed_normal_model, "dims": 2, "name": "observed_normal_model",
                            "mean": np.zeros(2), "weight": lambda x: 1/np.prod(stats.norm.pdf(x.reshape(-1, 2), loc=np.zeros(2), scale=np.ones(2)), axis=1),
                            "transform_unconstrained_to_constrained": lambda x: x,
                            "jac_unconstrained_to_constrained": lambda x: 1})

        # test named dims
        with pymc.Model(coords={"asset": ["A", "B"]}) as named_dim_normal:
            pymc.Normal("x", dims="asset")
        self.models.append({"model": named_dim_normal, "dims": 2, "name": "named_dim_normal",
                            "mean": np.zeros(2), "weight": lambda x: 1/np.prod(stats.norm.pdf(x.reshape(-1, 2), loc=np.zeros(2), scale=np.ones(2)), axis=1),
                            "transform_unconstrained_to_constrained": lambda x: x,
                            "jac_unconstrained_to_constrained": lambda x: 1})

        # test dims inferred from data object
        mu = np.array([-1., 2.])
        with pymc.Model() as data_len_normal:
            pymc.Normal("x", mu=pymc.Data("mu", mu))
        self.models.append({"model": data_len_normal, "dims": 2, "name": "data_len_normal",
                            "mean": mu, "weight": lambda x: 1/np.prod(stats.norm.pdf(x.reshape(-1, 2), loc=mu, scale=np.ones(2)), axis=1),
                            "transform_unconstrained_to_constrained": lambda x: x,
                            "jac_unconstrained_to_constrained": lambda x: 1})

        # designed to catch wrong reordering in internal qmc model
        with pymc.Model() as model_that_gets_reordered:
            pymc.Normal("x", mu=0.0, sigma=1.0)
            pymc.ChiSquared("s", nu=nu)
        self.models.append({"model": model_that_gets_reordered, "dims": 2, "name": "model_that_gets_reordered",
                            "mean": [0.0, nu], "weight": lambda x: 1/(stats.norm.pdf(x[:,0], loc=0.0, scale=1.0)*stats.chi2.pdf(x[:,1], df=nu)),
                            "transform_unconstrained_to_constrained": lambda x: np.stack([x[:,0], np.exp(x[:,1])], axis=1),
                            "jac_unconstrained_to_constrained": lambda x: np.exp(x[:,1])})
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
                # this is designed to catch big errors due to transformations, model reordering etc
                # it is not designed to test bit exact results. The scipy pdfs are not exactly equivalent
                # to pymc, but very close. However in edge cases they can differ
                np.testing.assert_array_almost_equal(
                    w,
                    model_dict["weight"](s), 2
                )

    def test_vectorized_logp_selects_model_terms(self):
        import pymc
        from qmcpy.true_measure.pymc_wrapper import compile_vectorized_logp

        with pymc.Model() as model:
            x = pymc.Normal("x")
            y = pymc.Normal("y", mu=x, sigma=2)
            pymc.Normal("observation", mu=y, observed=1.5)
            pymc.Potential("penalty", -(x ** 2))

        x_samples = np.array([-0.5, 0.25, 1.0])
        y_samples = np.array([0.25, -1.0, 0.75])
        expected_y = stats.norm.logpdf(y_samples, loc=x_samples, scale=2)

        selected_logp = compile_vectorized_logp(model, vars=y, point_fn=False)
        default_logp = compile_vectorized_logp(model, point_fn=False)
        np.testing.assert_allclose(selected_logp(x_samples, y_samples), expected_y)
        np.testing.assert_allclose(
            default_logp(x_samples, y_samples),
            stats.norm.logpdf(x_samples) + expected_y,
        )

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

    def test_error_true_measure_sampler(self):
        from qmcpy import PyMCWrapper, Uniform

        sampler = Uniform(self._make_sampler(1))
        with self.assertRaisesRegex(ParameterError, r"sampler.*AbstractDiscreteDistribution"):
            PyMCWrapper(sampler, self.models[0]["model"])

    def test_replications(self):
        """replications work as expected"""
        from qmcpy import PyMCWrapper
        for model_dict in self.models:
            with self.subTest(name=model_dict["name"]):
                m = PyMCWrapper(DigitalNetB2(dimension=model_dict["dims"], replications=2, seed=self.seed), model_dict["model"])
                s = m.gen_samples(n=8)
                self.assertEqual(s.shape, (2, 8, model_dict["dims"]))

    def test_empty_samples(self):
        """samples have correct shape when 0 samples are requested"""
        from qmcpy import PyMCWrapper
        for model_dict in self.models:
            for replications in [None, 2]:
                with self.subTest(name=model_dict["name"]):
                    m = PyMCWrapper(DigitalNetB2(dimension=model_dict["dims"], replications=replications, seed=self.seed), model_dict["model"])
                    s_shape = (0, model_dict["dims"]) if replications is None else (replications, 0, model_dict["dims"])
                    w_shape = (0,) if replications is None else (replications, 0)
                    s = m(0)
                    self.assertEqual(s.shape, s_shape)
                    s = m(n_min=2, n_max=2)
                    self.assertEqual(s.shape, s_shape)
                    s, w = m(0, return_weights=True)
                    self.assertEqual(s.shape, s_shape)
                    self.assertEqual(w.shape, w_shape)
                    s, w = m(n_min=2, n_max=2, return_weights=True)
                    self.assertEqual(s.shape, s_shape)
                    self.assertEqual(w.shape, w_shape)

    def test_unconstrained_space_samples(self):
        from qmcpy import PyMCWrapper
        for model_dict in self.models:
            with self.subTest(name=model_dict["name"]):
                m_constrained   = PyMCWrapper(DigitalNetB2(dimension=model_dict["dims"], seed=self.seed), model_dict["model"])
                m_unconstrained = PyMCWrapper(DigitalNetB2(dimension=model_dict["dims"], seed=self.seed), model_dict["model"], unconstrained_samples=True)
                samples               = m_constrained(8)
                unconstrained_samples = m_unconstrained(8)
                transform = model_dict["transform_unconstrained_to_constrained"]
                np.testing.assert_array_almost_equal(
                    samples, transform(unconstrained_samples)
                )

    def test_unconstrained_space_weights(self):
        from qmcpy import PyMCWrapper
        for model_dict in self.models:
            with self.subTest(name=model_dict["name"]):
                m_constrained   = PyMCWrapper(DigitalNetB2(dimension=model_dict["dims"], seed=self.seed), model_dict["model"])
                m_unconstrained = PyMCWrapper(DigitalNetB2(dimension=model_dict["dims"], seed=self.seed), model_dict["model"], unconstrained_samples=True)
                samples,               weights               = m_constrained(8, return_weights=True)
                unconstrained_samples, unconstrained_weights = m_unconstrained(8, return_weights=True)
                jac       = model_dict["jac_unconstrained_to_constrained"]
                np.testing.assert_array_almost_equal(
                    1/weights * jac(unconstrained_samples), 1/unconstrained_weights
                )

    def test_spawn(self):
        for model_dict in self.models:
            with self.subTest(name=model_dict["name"]):
                tm = self._make_pymcwrapper(model_dict)
                s = 3
                spawns = tm.spawn(s=s)
                self.assertEqual(len(spawns), s)
                self.assertTrue(all(type(spawn) == type(tm) for spawn in spawns))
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

    def test_spawn_dimension(self):
        """spawn at another dimension raises DimensionError."""
        for model_dict in self.models:
            with self.subTest(name=model_dict["name"]):
                tm = self._make_pymcwrapper(model_dict)
                with self.assertRaises(DimensionError):
                    tm.spawn(s=1, dimensions=[model_dict["dims"] + 1])
                child = tm.spawn(s=1, dimensions=[model_dict["dims"]])[0]
                self.assertEqual(child(4).shape, (4, model_dict["dims"]))

    def test_mlqmc_dimension(self):
        """MLQMC evaluates the scalar level and rejects the two-coordinate refinement."""
        import pymc
        from qmcpy import CubMLQMC, CustomFun, PyMCWrapper

        evaluated = set()

        class LevelSum(CustomFun):
            def dimension_at_level(self, level):
                return 2**level

            def _spawn(self, level, measure):
                def payoffs(x):
                    evaluated.add(level)
                    coarse = x[..., :measure.d // 2].sum(axis=-1)
                    return np.stack((coarse, x.sum(axis=-1)))

                child = CustomFun(measure, payoffs, dimension_indv=(2,))
                child.cost = measure.d
                return child

        with pymc.Model() as model:
            pymc.Normal("x")
        prior = PyMCWrapper(DigitalNetB2(1, seed=self.seed, replications=4), model)
        rule = CubMLQMC(LevelSum(prior, lambda x: x.sum(axis=-1)), n_init=4)
        with self.assertRaisesRegex(DimensionError, r"dimension 2\b.*dimension 1\b"):
            rule.integrate()
        self.assertEqual(evaluated, {0})

    def test_range_shape(self):
        for model_dict in self.models:
            with self.subTest(name=model_dict["name"]):
                tm = self._make_pymcwrapper(model_dict)
                self.assertEqual(tm.range.shape, (model_dict["dims"], 2))

    def test_reject_unsupported_transforms(self):
        import pymc
        from pymc.distributions.transforms import ordered, ZeroSumTransform, Chain
        from qmcpy import PyMCWrapper
        with pymc.Model() as ordered_transform_model:
            pymc.Normal("x", mu=np.array([0.0, 0.0]), sigma=np.array([1.0, 2.0]),
                        transform=ordered)
        with self.assertRaisesRegex(ValueError, r".*unsupported transform.*"):
            PyMCWrapper(self._make_sampler(2), ordered_transform_model)

        with pymc.Model() as zerosum_transform_model:
            pymc.Normal("x", mu=np.array([0.0, 0.0]), sigma=np.array([1.0, 2.0]),
                        transform=ZeroSumTransform([-1]))
        with self.assertRaisesRegex(ValueError, r".*unsupported transform.*"):
            PyMCWrapper(self._make_sampler(2), zerosum_transform_model)

        with pymc.Model() as chained_transform_model:
            pymc.Normal("x", mu=np.array([0.0, 0.0]), sigma=np.array([1.0, 2.0]),
                        transform=Chain([Chain([ordered])]))
        with self.assertRaisesRegex(ValueError, r"unsupported transform ordered"):
            PyMCWrapper(
                self._make_sampler(2),
                chained_transform_model,
                unconstrained_samples=True,
            )

    def test_supported_chain_unconstrained_samples_and_weights(self):
        import pymc
        from pymc.distributions.transforms import Chain, log as log_transform
        from qmcpy import PyMCWrapper

        scale = np.array([1.0, 2.0])
        with pymc.Model() as model:
            pymc.HalfNormal(
                "x", sigma=scale, default_transform=None, transform=Chain([log_transform])
            )

        sampler = self._make_sampler(2)
        wrapper = PyMCWrapper(sampler, model, unconstrained_samples=True)
        samples, weights = wrapper(8, return_weights=True)
        expected_constrained = stats.halfnorm.ppf(sampler(8), scale=scale)
        # For y = log(x), dx/dy = x in each independent coordinate.
        expected_density = np.prod(
            stats.halfnorm.pdf(expected_constrained, scale=scale) * expected_constrained,
            axis=-1,
        )
        np.testing.assert_allclose(samples, np.log(expected_constrained), rtol=1e-12)
        np.testing.assert_allclose(weights, 1 / expected_density, rtol=1e-12)

    def test_warn_dropping_potentials(self):
        import pymc
        import pytensor.tensor as pt
        from qmcpy import PyMCWrapper
        with pymc.Model() as potentials_model:
            x = pymc.Normal("x", mu=0.0, sigma=1.0)
            pymc.Potential("potential", pt.exp(x))
        with self.assertWarnsRegex(UserWarning, r'.*dropping potential.*'):
            PyMCWrapper(self._make_sampler(1), potentials_model)

if __name__ == "__main__":
    unittest.main()
