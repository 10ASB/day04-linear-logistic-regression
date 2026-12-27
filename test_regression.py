"""Run python -m unittest test_regression from the project root."""
import unittest
import numpy as np
import linear_regression_scratch as linear
import logistic_regression_scratch as logistic


class RegressionTests(unittest.TestCase):
    def test_recovers_plane_and_intercept(self):
        X = np.array([[1,1], [1,-1], [-1,1], [-1,-1]])
        y = X @ [2.,-3.] + 4
        w,b,cost = linear.fit_linear_regression(X, y[:,None])
        np.testing.assert_allclose(w, [2,-3])
        self.assertAlmostEqual(b, 4)
        self.assertLess(cost[-1], cost[0])

    def test_extreme_logits_and_boundary(self):
        X = np.array([[-1e6], [0], [1e6]])
        with np.errstate(over='raise'):
            p = logistic.predict_proba(X, np.ones(1), 0)
        np.testing.assert_allclose(p, [0,.5,1], atol=1e-12)
        np.testing.assert_array_equal(logistic.predict(X, np.ones(1), 0), [0,1,1])

    def test_nonbinary_training_labels(self):
        with self.assertRaises(ValueError):
            logistic.fit_logistic_regression([[0],[1]], [0,2])


if __name__ == '__main__':
    unittest.main()
