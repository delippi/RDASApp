#!/usr/bin/env python3
"""Regression checks for ATMS feed selection, independent of BUFR input files."""

import unittest
from unittest.mock import patch

import numpy as np

from bufr2ioda_atms import FOV_PERIOD, NCHANNEL, SCAN_PERIOD, remap, select_profiles


def select(rows):
    # Rows specify the scan start, FOV, feed index, latitude and longitude.
    start, fov, source, lat, lon = np.array(rows).T
    t = start + (source != 0) * (fov - 1) * FOV_PERIOD
    return select_profiles(t.astype(np.int64), t % 60, fov.astype(np.int32),
                           lat, lon, source.astype(int))


class TestATMS(unittest.TestCase):
    def test_priority_and_partial_scans(self):
        # A late FOV crosses midnight in the supplemental feeds. Also include
        # an EARS-only FOV repeated within EARS and a DBNet-only FOV.
        t = 86399.3
        keep, scan = select([(t, 96, 0, 70, 10),
                             (t + 0.002, 96, 1, 70.009, 10),
                             (t, 1, 1, 55, 40),
                             (t, 1, 1, 55, 40),
                             (t, 96, 2, 70, 10),
                             (t, 1, 2, 55, 40),
                             (t, 2, 2, 56, 41)])
        np.testing.assert_array_equal(keep, [True, False, True, False, False, False, True])
        np.testing.assert_array_equal(scan, [0, 0, 0])

    def test_adjacent_scans_and_gaps(self):
        # Keep different scans even at the same FOV and preserve the gap
        # and original feed order for the spatial average.
        t = 1714964400.35
        keep, scan = select([(t + SCAN_PERIOD, 82, 0, 60, 20),
                             (t, 82, 1, 60, 20),
                             (t + 4 * SCAN_PERIOD, 82, 2, 60, 20)])
        np.testing.assert_array_equal(keep, [True, True, True])
        np.testing.assert_array_equal(scan, [1, 0, 4])

    def test_supplemental_only_and_dateline(self):
        keep, scan = select([(88.4, 72, 1, 65, -179.999),
                             (88.4, 72, 2, 65, 179.999)])
        np.testing.assert_array_equal(keep, [True, False])
        np.testing.assert_array_equal(scan, [0])

    def test_conflicting_matches(self):
        for row in [(100, 9, 1, 62, 10), (100.5, 9, 1, 60, 10)]:
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                select([(100, 9, 0, 60, 10), row])

    def test_invalid_fov(self):
        for fov in [0, 97]:
            with self.assertRaisesRegex(ValueError, "Invalid"):
                select([(10, fov, 0, 40, -90)])

    @patch("bufr2ioda_atms.ct.CDLL")
    def test_remap_arguments_and_fill(self, library):
        # Stand in for the Fortran bind(C) function and inspect its buffers.
        import ctypes as ct

        def average(n, nc, times, fov, channels, bt, lines, status):
            def view(ref, dtype, size):
                address = ct.cast(ref, ct.POINTER(ct.c_void_p))[0]
                return np.ctypeslib.as_array((dtype * size).from_address(address))

            self.assertEqual((n, nc), (3, 22))
            np.testing.assert_array_equal(view(times, ct.c_int64, n), [0, 3, 8])
            np.testing.assert_array_equal(view(fov, ct.c_int, n), [2, 3, 4])
            view(lines, ct.c_int, n)[:] = [1, 2, 4]
            view(bt, ct.c_float, n * nc)[nc] = 1.0e11
            ct.cast(status, ct.POINTER(ct.c_int))[0] = 0

        library.return_value.ATMS_Spatial_Average_f.side_effect = average
        channels = np.tile(np.arange(1, NCHANNEL + 1), (3, 1))
        raw = np.full((3, NCHANNEL), 230.0, dtype=np.float32)
        bt = remap(np.array([0, 1, 3]), np.array([2, 3, 4]), channels, raw)
        self.assertEqual(bt[1, 0], np.finfo(np.float32).max)
        self.assertEqual(np.count_nonzero(bt != raw), 1)


if __name__ == "__main__":
    unittest.main()
