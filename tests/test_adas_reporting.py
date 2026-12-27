import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from adas_video_evaluation import score_video, write_suite
from adas_video_summary import TrackTally, render_summary
from hybrid_adas import HybridADAS


class VideoSummaryTest(unittest.TestCase):
    def test_detector_overlay_retains_untracked_non_vehicle_classes(self):
        pipeline = HybridADAS.__new__(HybridADAS)
        pipeline.confidence = 0.35
        pipeline.current_detection_boxes = []
        names = {0: "person", 1: "traffic light", 2: "motorcycle", 3: "cat"}
        data = SimpleNamespace(tolist=lambda: [[0, 0, 10, 20, .70, k] for k in names])
        result = SimpleNamespace(names=names, boxes=SimpleNamespace(data=data))
        pipeline._save_current_boxes(SimpleNamespace(results=[result]))
        self.assertEqual([(item.class_id, item.track_id) for item in pipeline.current_detection_boxes],
                         [(0, None), (9, None), (3, None)])

    def test_one_class_per_track_and_scene(self):
        tally = TrackTally()
        car = SimpleNamespace(track_id=4, class_id=2)
        truck = SimpleNamespace(track_id=4, class_id=7)
        pedestrian = SimpleNamespace(track_id=None, class_id=0)
        tally.observe(1, [car, car, pedestrian])
        tally.observe(1, [truck])
        self.assertEqual(sum(tally.counts().values()), 0)
        tally.observe(1, [car])
        for _ in range(3):
            tally.observe(2, [truck])
        self.assertEqual(tally.counts()["Otomobil"], 1)
        self.assertEqual(tally.counts()["Kamyon"], 1)
        self.assertEqual(sum(tally.counts().values()), 2)

    def test_end_card_uses_video_dimensions(self):
        for size in ((640, 360), (360, 640)):
            with self.subTest(size=size):
                frame = render_summary(size, TrackTally().counts(), [("Risk uyarısı", 0)],
                                       frames=30, fps=30, scenes=1, subtitle="Deney özeti")
                self.assertEqual(frame.shape, (size[1], size[0], 3))
                self.assertTrue(frame.flags["C_CONTIGUOUS"])


class SuiteTest(unittest.TestCase):
    def test_geometric_prediction_can_precede_crossing_without_warning(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "summary.json").write_text(json.dumps({
                "duration_s": 20, "scenes": 1, "yolo_weights": "yolo11s.pt", "confidence": 0.35,
                "ttc_limit_s": 3, "entry_limit_s": 1.2,
            }), encoding="utf-8")
            (root / "labels.csv").write_text(
                "event_id,scene,start_s,end_s,crossing_s,anchor_frame,x1,y1,x2,y2\n"
                "crossing,1,3,8,6,61,10,10,40,40\n"
                "control,1,10,15,,,,,,\n", encoding="utf-8",
            )
            (root / "tracks.csv").write_text(
                "scene,frame,time_s,track_id,x1,y1,x2,y2,entry_s,ttc_s\n"
                "1,53,5.2,8,10,10,40,40,0.9,4\n"
                "1,61,6.0,8,10,10,40,40,,\n", encoding="utf-8",
            )
            (root / "events.csv").write_text(
                "scene,time_s,track_id,rule\n1,6.0,8,legacy\n1,12.0,4,legacy\n",
                encoding="utf-8",
            )
            (root / "cases.csv").write_text("case,output_dir,reference\nclip,.,labels.csv\n", encoding="utf-8")
            meta_path = write_suite(root / "cases.csv", root / "report")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["pre_crossing_geometry_predictions"], 1)
            self.assertEqual(meta["geometry_median_lead_s"], 0.8)
            self.assertEqual(meta["estimated_crossing_mae_s"], 0.1)
            self.assertEqual(meta["rules"]["ttc_and_cut_in"]["missed"], 1)
            self.assertEqual(meta["rules"]["legacy"]["late"], 1)
            self.assertEqual(meta["rules"]["legacy"]["triggers_in_negative_windows"], 1)
            with (root / "report" / "geometry_metrics.csv").open(encoding="utf-8-sig") as stream:
                self.assertEqual(next(csv.DictReader(stream))["ttc_at_prediction_s"], "4.0")
            self.assertEqual(len(score_video(root, root / "labels.csv")), 6)


if __name__ == "__main__":
    unittest.main()
