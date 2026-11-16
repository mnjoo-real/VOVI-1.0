"""Analytic checks for weighted distributions and covariance-aware distance."""
import unittest
import numpy as np
from compare_soft_va_emoji import weighted_stats, gaussian_w2


class SoftVAComparisonTests(unittest.TestCase):
    def test_fractional_votes_equal_expanded_vote_distribution(self):
        x = np.array([[0., 1.], [1., 0.], [.4, .6]])
        result = weighted_stats(x, np.array([3, 1, 0])/5)
        expanded = np.repeat(x[:2], [3, 1], axis=0)
        np.testing.assert_allclose(result['mean'], expanded.mean(0))
        np.testing.assert_allclose(result['covariance'], np.cov(expanded, rowvar=False, ddof=0))
        self.assertEqual(result['n_recordings'], 2)
        self.assertAlmostEqual(result['support_mass'], .8)
        self.assertEqual(result['q16'], [0., 0.])
        self.assertEqual(result['q84'], [1., 1.])

    def test_zero_support_and_invalid_weights(self):
        self.assertIsNone(weighted_stats([[0, 0]], [0]))
        with self.assertRaises(ValueError):
            weighted_stats([[0, 0]], [-1])

    def test_wasserstein_diagonal_closed_form(self):
        a = dict(mean=[0., 0.], covariance=[[1., 0.], [0., 4.]])
        b = dict(mean=[3., 4.], covariance=[[4., 0.], [0., 9.]])
        self.assertAlmostEqual(gaussian_w2(a, b), np.sqrt(27))
        self.assertAlmostEqual(gaussian_w2(a, a), 0)
        self.assertAlmostEqual(gaussian_w2(a, b), gaussian_w2(b, a))

    def test_covariance_orientation_and_singular_distributions(self):
        a = dict(mean=[0., 0.], covariance=[[1., .8], [.8, 1.]])
        b = dict(mean=[0., 0.], covariance=[[1., -.8], [-.8, 1.]])
        self.assertGreater(gaussian_w2(a, b), 0)
        zero = dict(mean=[0., 0.], covariance=[[0., 0.], [0., 0.]])
        self.assertAlmostEqual(gaussian_w2(zero, a), np.sqrt(2))


if __name__ == '__main__':
    unittest.main()
