import unittest

import numpy as np

from pelorus import evaluate_rpe


class RelativeErrorTests(unittest.TestCase):
    def test_delta_requires_positive_integer_frame_count(self):
        positions = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
        for delta in (0, -1, 1.5, True):
            with self.subTest(delta=delta):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    evaluate_rpe(positions, positions, delta)

    def test_positive_numpy_integer_uses_that_frame_interval(self):
        truth = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
        result = evaluate_rpe(truth * 2, truth, np.int64(2))
        np.testing.assert_equal(result.error_values, [2.])
