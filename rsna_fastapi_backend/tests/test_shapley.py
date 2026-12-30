import unittest
import numpy as np
from app.shapley import explain_two_features


class ExactShapleyTests(unittest.TestCase):
    def test_linear_head(self):
        background = np.array([[0, 0], [2, 1]], dtype=np.float32)
        result = explain_two_features(lambda x: 3*x[:, 0] - 2*x[:, 1] + 4,
                                      [[4, 1]], background)
        np.testing.assert_allclose(result["values"], [9, -1])
        self.assertAlmostEqual(result["base_value"], 6)
        self.assertAlmostEqual(result["model_logit"], 14)
        self.assertLess(result["additivity_error"], 1e-10)

    def test_interaction_and_joint_background(self):
        result = explain_two_features(lambda x: x[:, 0]*x[:, 1],
                                      [[3, 1]], [[0, 0], [2, 1]])
        self.assertAlmostEqual(result["base_value"], 1)
        np.testing.assert_allclose(result["values"], [1.25, .75])
        self.assertLess(result["additivity_error"], 1e-10)

    def test_invalid_background(self):
        with self.assertRaises(ValueError):
            explain_two_features(lambda x: x[:, 0], [[1, 0]], [])

    def test_nonfinite_prediction(self):
        with self.assertRaises(ValueError):
            explain_two_features(lambda x: np.full(len(x), np.nan), [[1, 0]], [[0, 0]])


if __name__ == "__main__":
    unittest.main()
