import unittest

import numpy as np

from adas_video_experiment import (
    BoundaryContact, BoundaryForecast, BoundaryHistory, LaneLine, Motion, MotionHistory, Observation, SpatialLaneBounds,
    WarningEpisodes, road_corridor_visible, warning_reason,
)


class UrgentCutInTest(unittest.TestCase):
    def test_imminent_entry_requires_recent_road_support_and_steady_inward_motion(self):
        motion = Motion(-0.09, 0.23, 0.07)
        for road_supported, positions, expected in (
                (True, (-0.42, -0.27, -0.12, -0.09), True),
                (False, (-0.42, -0.27, -0.12, -0.09), False),
                (True, (-0.42, -0.27, -0.07, -0.09), False)):
            track = MotionHistory()
            for i, (position, height) in enumerate(zip(positions, (90, 125, 175, 230))):
                observation = Observation(i / 10, 1 / height, position, "raw" if i < 3 else "spatial_width",
                                          road_supported=road_supported and i == 1)
                track.update(1, observation)
            self.assertEqual(track.confirms_imminent_entry(1, motion), expected)

    def history(self, positions, sizes, *, last_track_source="bytetrack", last_lane_source="raw"):
        history = MotionHistory()
        for index, (position, height) in enumerate(zip(positions, sizes)):
            last = index == len(positions) - 1
            history.update(4, Observation(index / 10, 1 / height, position,
                                          last_lane_source if last else "raw",
                                          last_track_source if last else "bytetrack"))
        return history

    def test_sustained_approach_and_inward_motion_confirm_the_short_ttc(self):
        for positions in ((1.85, 1.75, 1.64, 1.25), (-0.85, -0.75, -0.64, -0.25)):
            with self.subTest(positions=positions):
                history = self.history(positions, (78, 87, 97, 109))
                motion = Motion(positions[-1], 0.8, 0.35)
                self.assertEqual(warning_reason(motion, 3.0, 1.2), "predicted_cut_in")
                self.assertTrue(history.confirms_urgent_entry(4, motion))
                self.assertFalse(history.confirms_urgent_entry(4, Motion(positions[-1], 1.4, 0.35)))
                self.assertFalse(history.confirms_urgent_entry(4, Motion(positions[-1], 0.65, 0.55)))

    def test_does_not_confirm_single_jump_stationary_or_recovered_measurement(self):
        positions, sizes = (1.85, 1.75, 1.64, 1.25), (78, 87, 97, 109)
        cases = [self.history((1.85, 1.85, 1.85, 1.25), sizes),
                 self.history(positions, (81, 82, 81, 82)),
                 self.history(positions[-3:], sizes[-3:]),
                 self.history(positions, sizes, last_track_source="weak_detection"),
                 self.history(positions, sizes, last_lane_source="spatial_width")]
        for history in cases:
            self.assertFalse(history.confirms_urgent_entry(4, Motion(1.25, 0.8, 0.35)))

    def test_confirmation_advances_one_candidate_without_duplicate_alarm(self):
        episodes = WarningEpisodes()
        crossing = {4: "predicted_cut_in"}
        self.assertEqual(episodes.update(crossing, 0.0), [])
        self.assertEqual(episodes.update({}, 0.1), [])
        self.assertEqual(episodes.update(crossing, 0.2, {4}), [(4, "predicted_cut_in")])
        self.assertEqual(episodes.update(crossing, 0.3, {4}), [])
        in_lane = WarningEpisodes()
        self.assertEqual(in_lane.update({4: "in_lane_ttc"}, 0.0, {4}), [])

    def test_road_corridor_requires_road_at_both_ends_and_between_them(self):
        road = np.zeros((400, 600), dtype=bool)
        road[250:380, 200:530] = True
        box = (420.0, 240.0, 500.0, 310.0)
        self.assertTrue(road_corridor_visible(road, box, (240, 320)))
        self.assertTrue(road_corridor_visible(road[:, ::-1], (99.0, 240.0, 179.0, 310.0), (279, 359)))

        occluded_center = road.copy()
        occluded_center[:, 265:295] = False
        self.assertTrue(road_corridor_visible(occluded_center, box, (240, 320)))

        disconnected = road.copy()
        disconnected[:, 330:390] = False
        self.assertFalse(road_corridor_visible(disconnected, box, (240, 320)))
        road[:, 425:] = False
        self.assertFalse(road_corridor_visible(road, box, (240, 320)))
        self.assertFalse(road_corridor_visible(None, box, (240, 320)))

    def test_single_marking_needs_approach_and_progress_into_the_lane(self):
        lane = SpatialLaneBounds(1280, 720)
        lane.right = LaneLine(0.74, 0.13, 0.56, 0.85)
        self.assertIsNone(lane.contact((719, 160, 900, 200)))
        first = lane.contact((660, 297, 805, 378))
        second = lane.contact((660, 290, 816, 408))
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        history = self.history((1.4, 1.3, 1.2, 1.1), (65, 74, 82, 106))
        samples = history.tracks[4]
        for prior, source, ttc, expected in ((first, "bytetrack", 0.8, True),
                                             (first, "bytetrack", None, False),
                                             (first, "verified_box", 0.8, False),
                                             (second, "bytetrack", 0.8, False),
                                             (BoundaryContact("left", 0.05), "bytetrack", 0.8, False)):
            with self.subTest(prior=prior, source=source, ttc=ttc):
                boundary = BoundaryHistory()
                self.assertFalse(boundary.update(4, 0.2, prior, Motion(None), samples, "bytetrack"))
                self.assertEqual(boundary.update(4, 0.3, second, Motion(None, ttc), samples, source), expected)

    def test_boundary_forecast_uses_two_inward_intervals_and_a_current_model_measurement(self):
        samples = self.history((1.3, 1.2, 1.1, 1.0), (65, 74, 82, 106)).tracks[4]
        first = BoundaryContact("right", -0.08, 0.47, "ridge")
        middle = BoundaryContact("right", 0.02, 0.52, "ridge")
        current = BoundaryContact("right", 0.06, 0.55)
        stationary = self.history((1.3, 1.2, 1.1, 1.0), (81, 82, 81, 82)).tracks[4]
        cases = (
            (middle, current, samples, 0.6, 0.4, 0.8, True),
            (first, current, samples, 0.6, 0.4, 0.8, False),
            (middle, BoundaryContact("right", 0.06, 0.55, "ridge"), samples, 0.6, 0.4, 0.8, False),
            (middle, BoundaryContact("right", 0.06, 0.68), samples, 0.6, 0.4, 0.8, False),
            (middle, current, stationary, 0.6, 0.4, 0.8, False),
            (middle, current, samples, 0.25, 0.4, 0.8, False),
            (middle, current, samples, 0.6, 0.05, 0.8, False),
            (middle, current, samples, 0.6, 0.4, 0.25, False),
        )
        for mid, last, observations, confidence, limit, ttc, expected in cases:
            with self.subTest(mid=mid, last=last, confidence=confidence, limit=limit, ttc=ttc):
                forecast = BoundaryForecast()
                motion = Motion(None, ttc)
                self.assertIsNone(forecast.update(4, 0.2, first, motion, observations, 0.6, limit))
                self.assertIsNone(forecast.update(4, 0.3, mid, motion, observations, 0.6, limit))
                entry = forecast.update(4, 0.4, last, motion, observations, confidence, limit)
                if expected:
                    self.assertAlmostEqual(entry, 0.08 / 0.7)
                else:
                    self.assertIsNone(entry)


if __name__ == "__main__":
    unittest.main()
