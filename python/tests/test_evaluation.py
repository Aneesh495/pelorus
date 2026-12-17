import unittest

import numpy as np

from pelorus import evaluate_ate, evaluate_rpe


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

class AbsoluteErrorTests(unittest.TestCase):
    def test_no_corresponding_points_reports_clear_error_without_alignment(self):
        empty = np.empty((0, 3))
        with self.assertRaisesRegex(ValueError, "at least one corresponding point"):
            evaluate_ate(empty, np.ones((2, 3)), align=False)

    def test_broadcastable_positions_are_not_accepted_as_xyz(self):
        for evaluate in (evaluate_ate, evaluate_rpe):
            for bad_estimate in (np.ones((3, 1)), np.ones((3, 3, 1))):
                with self.subTest(evaluate=evaluate.__name__, shape=bad_estimate.shape):
                    with self.assertRaisesRegex(ValueError, r"shape \(N, 3\)"):
                        if evaluate is evaluate_ate:
                            evaluate(bad_estimate, np.zeros((3, 3)), align=False)
                        else:
                            evaluate(bad_estimate, np.zeros((3, 3)))

    def test_unaligned_comparison_preserves_matching_prefix(self):
        truth = np.array([[0., 0., 0.], [1., 0., 0.]])
        estimate = np.array([[0., 0., 0.], [3., 0., 0.], [100., 0., 0.]])
        np.testing.assert_equal(evaluate_ate(estimate, truth, align=False).error_values, [0., 2.])
