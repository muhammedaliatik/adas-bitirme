import unittest
from unittest.mock import patch

import cv2
import numpy as np

from adas_track_recovery import VehicleTrackRecovery, follow_vehicle
from adas_video_evaluation import iou
from hybrid_adas import Detection, is_ego_hood_box


class TrackRecoveryTest(unittest.TestCase):
    def test_hood_filter_keeps_a_close_truck_and_lower_roadside_vehicles(self):
        self.assertTrue(is_ego_hood_box((9, 543, 1276, 710), 1280, 720))
        self.assertTrue(is_ego_hood_box((3, 578, 1249, 712), 1280, 720))
        self.assertFalse(is_ego_hood_box((0, 305, 1233, 720), 1280, 720))
        self.assertFalse(is_ego_hood_box((840, 537, 1277, 718), 1280, 720))
        self.assertFalse(is_ego_hood_box((343, 332, 419, 384), 1280, 720))

    def test_follows_visible_points_and_rejects_textureless_regions(self):
        rng = np.random.default_rng(2)
        start = np.zeros((180, 220), dtype=np.uint8)
        start[45:125, 45:145] = rng.integers(0, 256, (80, 100), dtype=np.uint8)
        end = cv2.warpAffine(start, np.float32([[1, 0, 13], [0, 1, 7]]), (220, 180))
        bound = follow_vehicle(start, end, (45, 45, 145, 125))
        self.assertIsNotNone(bound)
        self.assertGreater(iou(bound, (58, 52, 158, 132)), 0.95)
        empty = np.zeros_like(start)
        self.assertIsNone(follow_vehicle(empty, end, (45, 45, 145, 125)))

    def test_weak_detection_extends_an_existing_id_without_starting_a_new_one(self):
        recovery = VehicleTrackRecovery()
        frame = np.zeros((160, 200, 3), dtype=np.uint8)
        strong = Detection(7, 4, (40, 60, 100, 120), 0.7)
        weak = Detection(7, None, (48, 60, 109, 120), 0.31)
        with patch("adas_track_recovery.follow_vehicle", return_value=(46, 60, 106, 120)):
            self.assertEqual(recovery.update(frame, 0.0, [], [weak], set()), ([], {}))
            recovery.update(frame, 0.1, [strong], [], {4})
            self.assertEqual(recovery.update(frame, 0.2, [], [weak], set()), ([], {}))
            recovery.update(frame, 0.3, [strong], [], set())
            recovery.update(frame, 0.4, [strong], [], set())
            tracks, aliases = recovery.update(frame, 0.5, [], [weak], set())
            self.assertEqual(aliases, {})
            self.assertEqual([(t.track_id, t.source, t.box_xyxy) for t in tracks],
                             [(4, "weak_detection", weak.box_xyxy)])
            tracks, _ = recovery.update(frame, 0.6, [], [], set())
            self.assertEqual([(t.track_id, t.source) for t in tracks], [(4, "optical_flow")])
            self.assertEqual(recovery.update(frame, 0.9, [], [weak], set()), ([], {}))

    def test_reconnects_an_unambiguous_new_id_and_resets_on_scene_cut(self):
        recovery = VehicleTrackRecovery()
        frame = np.zeros((160, 200, 3), dtype=np.uint8)
        old = Detection(5, 4, (40, 60, 100, 120), 0.7)
        new = Detection(7, 8, (48, 60, 109, 120), 0.68)
        recovery.update(frame, 0.0, [old], [], {4})
        recovery.update(frame, 0.1, [old], [], set())
        with patch("adas_track_recovery.follow_vehicle", return_value=(46, 60, 106, 120)):
            tracks, aliases = recovery.update(frame, 0.2, [new], [], {8})
            self.assertEqual(aliases, {8: 4})
            self.assertEqual(tracks[0].track_id, 4)
            recovery.reset()
            self.assertEqual(recovery.update(frame, 0.3, [], [], set()), ([], {}))

    def test_reattaches_a_real_detection_after_a_weak_observation(self):
        recovery = VehicleTrackRecovery()
        frame = np.zeros((160, 200, 3), dtype=np.uint8)
        old = Detection(5, 4, (40, 60, 100, 120), 0.70)
        weak = Detection(7, None, (48, 60, 109, 120), 0.31)
        new = Detection(7, 8, (50, 60, 110, 120), 0.68)
        recovery.update(frame, 0.0, [old], [], {4})
        recovery.update(frame, 0.1, [old], [], set())
        with patch("adas_track_recovery.follow_vehicle", return_value=(46, 60, 106, 120)):
            recovery.update(frame, 0.5, [], [weak], set())
            tracks, aliases = recovery.update(frame, 0.6, [new], [], {8})
            self.assertEqual(aliases, {8: 4})
            self.assertEqual(tracks[0].track_id, 4)

    def test_unclassified_box_refines_only_an_existing_image_supported_track(self):
        recovery = VehicleTrackRecovery(refine_measurements=True)
        frame = np.zeros((160, 200, 3), dtype=np.uint8)
        vehicle = Detection(7, 4, (40, 60, 100, 120), 0.70)
        box = Detection(-1, None, (48, 60, 110, 120), 0.62)
        with patch("adas_track_recovery.follow_vehicle", return_value=(46, 60, 109, 120)):
            self.assertEqual(recovery.update(frame, 0.0, [], [], set(), [box]), ([], {}))
            recovery.update(frame, 0.1, [vehicle], [], {4})
            recovery.update(frame, 0.2, [vehicle], [], set())
            tracks, _ = recovery.update(frame, 0.3, [], [], set(), [box])
        self.assertEqual([(t.class_id, t.track_id, t.source) for t in tracks], [(7, 4, "verified_box")])

    def test_recent_track_can_use_a_matching_vehicle_box_when_optical_flow_fails(self):
        recovery = VehicleTrackRecovery(refine_measurements=True)
        frame = np.zeros((160, 200, 3), dtype=np.uint8)
        prior = Detection(2, 4, (40, 60, 100, 120), 0.70)
        current = Detection(7, None, (50, 60, 105, 125), 0.42)
        recovery.update(frame, 0.0, [prior], [], {4})
        recovery.update(frame, 0.1, [prior], [], set())
        with patch("adas_track_recovery.follow_vehicle", return_value=None):
            tracks, _ = recovery.update(frame, 0.2, [current], [current], set())
            self.assertEqual([(t.track_id, t.source) for t in tracks], [(4, "weak_detection")])
            tracks, _ = recovery.update(frame, 0.3, [], [], set())
            self.assertEqual(tracks, [])


if __name__ == "__main__":
    unittest.main()
