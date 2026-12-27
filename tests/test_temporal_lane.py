import math
from types import SimpleNamespace
import unittest

import numpy as np

from adas_video_experiment import SpatialLaneBounds, TemporalLaneBounds, observe


class TemporalLaneBoundsTest(unittest.TestCase):
    def test_filters_valid_bounds_and_only_holds_them_briefly(self):
        lane = TemporalLaneBounds(1000, 600)
        self.assertEqual(lane.at(440), (None, "missing"))
        lane.update(0.0, lambda row: (250, 750))
        self.assertEqual(lane.at(440), ((250, 750), "filtered"))

        lane.update(0.1, lambda row: (290, 790))
        bounds, source = lane.at(440)
        self.assertAlmostEqual(bounds[0], 250 + 40 * (1 - math.exp(-1)))
        self.assertAlmostEqual(bounds[1] - bounds[0], 500)
        self.assertEqual(source, "filtered")

        lane.update(0.2, lambda row: (450, 950))
        self.assertEqual(lane.at(440), (bounds, "held"))
        lane.update(0.34, lambda row: None)
        self.assertEqual(lane.at(440), (bounds, "held"))
        lane.update(0.36, lambda row: None)
        self.assertEqual(lane.at(440), (None, "missing"))

        lane.update(0.4, lambda row: (450, 950))
        self.assertEqual(lane.at(440), ((450, 950), "filtered"))

    def test_interpolates_only_between_available_rows(self):
        lane = TemporalLaneBounds(1000, 600)
        lane.update(0.0, lambda row: (250 - row / 4, 750 + row / 4) if row >= 300 else None)
        self.assertEqual(lane.at(275), (None, "missing"))
        self.assertEqual(lane.at(440), ((140, 860), "filtered"))


class SpatialLaneBoundsTest(unittest.TestCase):
    WIDTH, HEIGHT = 800, 400

    def mask(self, *, left=True, right=True, hole=False, shift=0):
        mask = np.zeros((self.HEIGHT, self.WIDTH), dtype=bool)
        for row in range(self.HEIGHT):
            if hole and 249 <= row <= 292:
                continue
            lateral = round(0.52 * self.WIDTH * (row / (self.HEIGHT - 1) - 0.20))
            for enabled, x in ((left, 392 - lateral), (right, 408 + lateral)):
                if enabled:
                    mask[row, x + shift - 1:x + shift + 2] = True
        return mask

    def test_current_markings_bridge_a_missing_image_row(self):
        lane = SpatialLaneBounds(self.WIDTH, self.HEIGHT)
        lane.update(0.0, self.mask(hole=True))
        bounds, source = lane.at(270)
        self.assertEqual(source, "spatial_pair")
        self.assertAlmostEqual(bounds[0], 195, delta=3)
        self.assertAlmostEqual(bounds[1], 605, delta=3)
        self.assertEqual(lane.at(70), (None, "missing"))

    def test_single_line_requires_recent_consistent_width(self):
        lane = SpatialLaneBounds(self.WIDTH, self.HEIGHT)
        lane.update(0.0, self.mask(right=False))
        self.assertEqual(lane.at(270), (None, "missing"))
        lane.update(0.1, self.mask())
        lane.update(0.2, self.mask(right=False, shift=8))
        bounds, source = lane.at(270)
        self.assertEqual(source, "spatial_width")
        self.assertAlmostEqual(bounds[0], 203, delta=3)
        self.assertAlmostEqual(bounds[1], 613, delta=3)
        lane.update(0.25, self.mask(right=False, shift=65))
        self.assertEqual(lane.at(270), (None, "missing"))
        lane.update(0.3, None)
        self.assertEqual(lane.at(270), (None, "missing"))
        lane.update(0.46, self.mask(right=False))
        self.assertEqual(lane.at(270), (None, "missing"))

    def test_raw_bounds_take_priority_and_clipped_box_stays_unusable(self):
        lane = SpatialLaneBounds(self.WIDTH, self.HEIGHT)
        lane.update(0.0, self.mask())
        pipeline = SimpleNamespace(ego_lane_bounds=lambda row: (305, 505))
        vehicle = SimpleNamespace(box_xyxy=(350, 210, 450, 272), track_source="bytetrack")
        measurement = observe(vehicle, pipeline, 0.0, self.WIDTH, self.HEIGHT, lane_completion=lane)
        self.assertEqual(measurement.lane_source, "raw")
        self.assertAlmostEqual(measurement.lane_position, 0.475)
        vehicle.box_xyxy = (0, 210, 450, 272)
        self.assertIsNone(observe(vehicle, pipeline, 0.0, self.WIDTH, self.HEIGHT, lane_completion=lane))


if __name__ == "__main__":
    unittest.main()
