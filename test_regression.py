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


    def test_confident_error_is_not_capped_by_epsilon(self):
        # The second pass sees the same logit for all three rows.
        # One incorrect prediction contributes almost the entire loss.
        _, _, losses = logistic.fit_logistic_regression([[100]]*3, [1,1,0], epochs=2)
        logit = .1 * (100**2 + 1) / 6
        self.assertAlmostEqual(losses[0], np.log(2))
        self.assertAlmostEqual(losses[1], logit/3)

    def test_invalid_design_matrices(self):
        for matrix, labels in [([[]], [1]), ([[np.nan]], [1]), ([[np.inf]], [0])]:
            with self.assertRaises(ValueError):
                logistic.fit_logistic_regression(matrix, labels)

    def test_invalid_training_data_and_controls(self):
        for fit in (linear.fit_linear_regression, logistic.fit_logistic_regression):
            for X, y in [(np.empty((0, 1)), []), ([[np.inf]], [0]),
                         ([[1]], [np.nan]), (np.ones((4, 1)), [[0, 1], [0, 1]])]:
                with self.assertRaises(ValueError):
                    fit(X, y, epochs=1)
            for kwargs in [dict(learning_rate=np.nan), dict(epochs=1.5), dict(epochs=True)]:
                with self.assertRaises(ValueError):
                    fit([[1]], [1], **kwargs)


if __name__ == '__main__':
    unittest.main()
