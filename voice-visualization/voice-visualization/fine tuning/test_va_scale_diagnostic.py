import unittest
import numpy as np
from diagnose_va_scale import variance_fraction, metrics


class VAScaleDiagnosticTests(unittest.TestCase):
    def test_identical_soft_membership_has_no_between_variance(self):
        x = np.array([[0., 0.], [1., 2.], [2., 1.]])
        q = np.full((3, 2), .5)
        np.testing.assert_allclose(variance_fraction(x, q)['between_fraction'], [0, 0], atol=1e-12)

    def test_perfect_membership_and_affine_invariance(self):
        x = np.array([[0., 0.], [0., 0.], [1., 2.], [1., 2.]])
        q = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
        a = variance_fraction(x, q)['between_fraction']
        np.testing.assert_allclose(a, [1, 1])
        np.testing.assert_allclose(a, variance_fraction(x*[2, .5]+[10, -3], q)['between_fraction'])

    def test_uniform_probabilities(self):
        q = np.eye(7)
        result = metrics(q, np.full((7, 7), 1/7), np.arange(7))
        self.assertAlmostEqual(result['soft_ce'], np.log(7))
        self.assertAlmostEqual(result['majority_uar'], 1/7)
        self.assertAlmostEqual(result['brier'], 6/7)


if __name__ == '__main__':
    unittest.main()
