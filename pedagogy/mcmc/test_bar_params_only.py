import unittest
from unittest.mock import patch

import numpy as np

import bar_params_only as fit


class LikelihoodTests(unittest.TestCase):
    def test_gaussian_mixture_normalization_and_chunking(self):
        data = np.zeros((2, 6))
        generated = np.zeros((3, 6))
        bandwidth = np.ones(6)
        expected = -6 * np.log(2 * np.pi)
        self.assertAlmostEqual(
            fit.log_likelihood(data, generated, bandwidth, chunk_size=1), expected
        )
        self.assertLess(
            fit.log_likelihood(data, generated + 1, bandwidth), expected
        )

    def test_prior_and_forwarding_proposed_bar_parameters(self):
        data = np.zeros((1, 6))
        kinematics = np.arange(6)
        bar_params = np.array([-0.4, -37.0])
        fit.initialize_worker(data, kinematics, 1e5, 0.5, 16)
        with patch.object(fit, "_fixedparams", ("axisymmetric", "bar")):
            with patch.object(fit, "model", return_value=(None, data)) as model:
                self.assertEqual(fit.log_probability(np.array([0.1, -37.0])), -np.inf)
                model.assert_not_called()
                self.assertTrue(np.isfinite(fit.log_probability(bar_params)))
                theta = model.call_args.args[0]
                np.testing.assert_array_equal(theta[0], kinematics)
                np.testing.assert_array_equal(theta[3], bar_params)
                self.assertEqual(model.call_args.kwargs["count"], 16)


if __name__ == "__main__":
    unittest.main()
