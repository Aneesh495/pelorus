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

    def test_batched_errors_match_scalar_reference_on_matching_prefix(self):
        rng = np.random.default_rng(580)
        estimate = rng.normal(size=(30, 6))[::2, ::2]
        truth = rng.normal(size=(19, 3))
        n = len(estimate)
        for step in (1, 5, np.uint64(n - 1)):
            with self.subTest(step=step):
                ref = np.array([
                    np.linalg.norm(
                        (estimate[i + int(step)] - estimate[i])
                        - (truth[i + int(step)] - truth[i])
                    )
                    for i in range(n - int(step))
                ])
                result = evaluate_rpe(estimate, truth, step)
                np.testing.assert_allclose(result.error_values, ref)
                self.assertAlmostEqual(result.rmse, np.sqrt(np.mean(ref ** 2)))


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

    def test_integer_positions_are_not_subtracted_in_integer_dtype(self):
        for dtype in (np.uint8, np.int8):
            with self.subTest(dtype=dtype):
                truth = np.array([[100, 0, 0], [0, 0, 0]], dtype=dtype)
                estimate = np.array([[0, 0, 0], [100, 0, 0]], dtype=dtype)
                np.testing.assert_allclose(evaluate_ate(estimate, truth, align=False).error_values, [100., 100.])
                np.testing.assert_allclose(evaluate_rpe(estimate, truth).error_values, [200.])

    def test_non_finite_paired_coordinates_are_rejected(self):
        truth = np.zeros((3, 3))
        estimate = truth.copy()
        estimate[1, 0] = float("nan")
        for f in (evaluate_ate, evaluate_rpe):
            with self.subTest(f=f.__name__):
                with self.assertRaisesRegex(ValueError, "finite"):
                    if f is evaluate_ate:
                        f(estimate, truth, align=False)
                    else:
                        f(estimate, truth)

    def test_non_finite_unpaired_suffix_does_not_change_prefix(self):
        truth = np.array([[0., 0., 0.], [1., 0., 0.]])
        estimate = np.vstack((truth, [np.inf, 0., 0.]))
        np.testing.assert_equal(evaluate_ate(estimate, truth, align=False).error_values, [0., 0.])
        np.testing.assert_equal(evaluate_rpe(estimate, truth).error_values, [0.])

    def test_alignment_rejects_non_finite_coordinates_before_svd(self):
        from pelorus import align_umeyama
        model = np.eye(3)
        data = model.copy()
        data[0, 1] = float("inf")
        with self.assertRaisesRegex(ValueError, "finite"):
            align_umeyama(model, data)
