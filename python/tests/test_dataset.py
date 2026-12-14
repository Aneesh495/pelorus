import unittest

import numpy as np

from pelorus import SyntheticDataset


class SamplingClockTests(unittest.TestCase):
    def test_streams_follow_their_nominal_clocks(self):
        data = SyntheticDataset(duration_sec=1.15, scan_rate_hz=4, imu_rate_hz=10).generate_circular_loop()
        scans = data["scan_timestamps"]
        imu = data["imu_timestamps"]
        # Retain the documented integer sample counts without stretching either
        # stream to fill the requested duration.
        np.testing.assert_allclose(scans, [0.0, 0.25, 0.5, 0.75], atol=1e-12)
        np.testing.assert_allclose(imu, np.arange(11) / 10.0, atol=1e-12)
        np.testing.assert_allclose(data["gt_positions"][:, 0], 10.0 * np.cos(0.2 * scans), rtol=1e-6)
        self.assertEqual(data["imu_accels"].shape, (11, 3))
        self.assertEqual(len(data["scans"]), len(scans))
