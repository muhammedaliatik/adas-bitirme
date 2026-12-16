"""Çevrimdışı şeride giriş ve TTC uyarı deneyi."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from hybrid_adas import CLASS_INFO, FrameObject, HybridADAS, draw_badge


VEHICLE_CLASSES = {2, 3, 5, 7}
WINDOW_S = 0.70
MIN_HISTORY_S = 0.35
MAX_GAP_S = 0.25
MIN_INWARD_RATE = 0.10
EPISODE_GAP_S = 0.50
CONFIRMATION_FRAMES = 3


@dataclass(frozen=True)
class Observation:
    time_s: float
    inverse_height: float
    lane_position: float | None


@dataclass(frozen=True)
class Motion:
    lane_position: float | None
    ttc_s: float | None = None
    entry_s: float | None = None


def robust_slope(times: np.ndarray, values: np.ndarray) -> float | None:
    """Yakın karelerden gelen piksel titreşimini azaltmak için medyan eğim."""
    if len(times) < 4 or times[-1] - times[0] < MIN_HISTORY_S:
        return None
    first, second = np.triu_indices(len(times), k=1)
    elapsed = times[second] - times[first]
    valid = elapsed >= 0.15
    if not valid.any():
        return None
    return float(np.median((values[second] - values[first])[valid] / elapsed[valid]))


class MotionHistory:
    def __init__(self):
        self.tracks: dict[int, deque[Observation]] = {}

    def update(self, track_id: int, observation: Observation) -> Motion:
        history = self.tracks.setdefault(track_id, deque())
        now = observation.time_s
        if history and not 0 < now - history[-1].time_s <= MAX_GAP_S:
            history.clear()
        history.append(observation)
        while history[0].time_s < now - WINDOW_S:
            history.popleft()

        times = np.array([item.time_s for item in history])
        depths = np.array([item.inverse_height for item in history])
        depth_rate = robust_slope(times, depths)
        ttc_s = None
        if depth_rate is not None and depth_rate < 0:
            current_depth = float(np.median(depths + depth_rate * (now - times)))
            if current_depth > 0:
                ttc_s = current_depth / -depth_rate

        position = observation.lane_position
        entry_s = None
        if position is not None and not 0 <= position <= 1:
            valid = [item for item in history if item.lane_position is not None]
            if len(valid) >= 0.75 * len(history):
                lane_rate = robust_slope(
                    np.array([item.time_s for item in valid]),
                    np.array([item.lane_position for item in valid]),
                )
                if lane_rate is not None:
                    inward_rate = lane_rate if position < 0 else -lane_rate
                    distance_to_lane = -position if position < 0 else position - 1
                    if inward_rate >= MIN_INWARD_RATE and distance_to_lane <= 1.0:
                        entry_s = distance_to_lane / inward_rate
        return Motion(position, ttc_s, entry_s)

    def prune(self, timestamp_s: float) -> None:
        for track_id, history in list(self.tracks.items()):
            if timestamp_s - history[-1].time_s > WINDOW_S:
                del self.tracks[track_id]


def warning_reason(motion: Motion, ttc_limit_s: float, entry_limit_s: float) -> str | None:
    position, ttc_s, entry_s = motion.lane_position, motion.ttc_s, motion.entry_s
    if position is None or ttc_s is None or not 0 < ttc_s <= ttc_limit_s:
        return None
    if 0 <= position <= 1:
        return "in_lane_ttc"
    if entry_s is not None and 0 < entry_s <= entry_limit_s and entry_s < ttc_s:
        return "predicted_cut_in"
    return None


class WarningEpisodes:
    def __init__(self):
        self.streaks: dict[int, int] = {}
        self.active: dict[int, float] = {}

    def update(self, candidates: dict[int, str], timestamp_s: float) -> list[tuple[int, str]]:
        self.streaks = {track_id: self.streaks.get(track_id, 0) + 1 for track_id in candidates}
        self.active = {track_id: last for track_id, last in self.active.items()
                       if timestamp_s - last <= EPISODE_GAP_S}
        new_events = []
        for track_id, reason in candidates.items():
            if self.streaks[track_id] < CONFIRMATION_FRAMES:
                continue
            if track_id not in self.active:
                new_events.append((track_id, reason))
            self.active[track_id] = timestamp_s
        return new_events


def observe(obj: FrameObject, pipeline: HybridADAS, timestamp_s: float,
            width: int, height: int) -> Observation | None:
    x1, y1, x2, y2 = obj.box_xyxy
    box_height = y2 - y1
    if box_height < 12 or x1 < 1 or x2 >= width - 1 or y1 < 1 or y2 >= height - 1:
        return None
    bounds = pipeline.ego_lane_bounds(round(y2 - 2))
    position = None
    if bounds is not None:
        left, right = bounds
        position = ((x1 + x2) / 2 - left) / (right - left)
    return Observation(timestamp_s, 1.0 / box_height, position)


def reset_tracking(pipeline: HybridADAS) -> None:
    for tracker in getattr(pipeline.yolo11.predictor, "trackers", ()):
        tracker.reset()
    pipeline.track_states.clear()
    pipeline.display_id_map.clear()
    pipeline.next_display_id = 1
    pipeline.high_risk_frames = 0
    pipeline.last_warning_timestamp = -float("inf")


def run_experiment(args: argparse.Namespace) -> dict:
    out = args.output_dir
    for path in (args.input, args.yolopv2, args.yolo):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.input.resolve() == (out / "preview.mp4").resolve():
        raise ValueError("Giriş videosu ile önizleme dosyası aynı olamaz.")
    out.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(args.input))
    if not capture.isOpened():
        raise RuntimeError(f"Video açılamadı: {args.input}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    try:
        pipeline = HybridADAS(str(args.yolopv2), str(args.yolo), args.conf, audio_warning=False)
    except Exception:
        capture.release()
        raise
    preview = cv2.VideoWriter(str(out / "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not preview.isOpened():
        capture.release()
        raise RuntimeError(f"Çıkış videosu oluşturulamadı: {out}")

    event_fields = ("scene", "frame", "time_s", "rule", "reason", "track_id", "class_name",
                    "ttc_s", "entry_s", "distance_m", "legacy_risk")
    trace_fields = ("scene", "frame", "time_s", "track_id", "class_name", "x1", "y1", "x2", "y2",
                    "legacy_in_lane", "distance_m", "legacy_risk", "lane_position", "ttc_s", "entry_s", "candidate")
    counts = Counter()
    frame_index = 0
    timestamp_s = -1.0 / fps
    scene = 1
    reset_frames = set(args.scene_start_frame)
    history = MotionHistory()
    ttc_only = WarningEpisodes()
    combined = WarningEpisodes()

    try:
        with (out / "events.csv").open("w", newline="", encoding="utf-8-sig") as event_file, \
             (out / "tracks.csv").open("w", newline="", encoding="utf-8-sig") as trace_file:
            events = csv.writer(event_file)
            traces = csv.writer(trace_file)
            events.writerow(event_fields)
            traces.writerow(trace_fields)

            while args.max_frames is None or frame_index < args.max_frames:
                ok, raw = capture.read()
                if not ok:
                    break
                source_time_s = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if math.isfinite(source_time_s) and source_time_s >= 0 and source_time_s > timestamp_s:
                    timestamp_s = source_time_s
                else:
                    timestamp_s += 1.0 / fps
                frame_index += 1
                if frame_index in reset_frames:
                    reset_tracking(pipeline)
                    scene += 1
                    history = MotionHistory()
                    ttc_only = WarningEpisodes()
                    combined = WarningEpisodes()

                result, _ = pipeline.process_frame(raw, timestamp_s, detect_on_raw=True)
                objects = [obj for obj in pipeline.latest_objects if obj.class_id in VEHICLE_CLASSES]
                counts["vehicle_detections"] += len(objects)
                history.prune(timestamp_s)
                candidates = {}
                tracked = {}
                for obj in objects:
                    if obj.track_id is None:
                        continue
                    measurement = observe(obj, pipeline, timestamp_s, width, height)
                    motion = Motion(None) if measurement is None else history.update(obj.track_id, measurement)
                    tracked[obj.track_id] = obj, motion
                    reason = warning_reason(motion, args.ttc_limit, args.entry_limit)
                    if reason is not None:
                        candidates[obj.track_id] = reason
                    counts["tracked_vehicle_observations"] += 1
                    counts["lane_observations"] += motion.lane_position is not None
                    counts["ttc_estimates"] += motion.ttc_s is not None
                    traces.writerow((scene, frame_index, round(timestamp_s, 3), obj.track_id,
                                     CLASS_INFO[obj.class_id].name, *obj.box_xyxy, obj.lane_state,
                                     obj.distance_m, round(obj.risk_score, 2), motion.lane_position,
                                     motion.ttc_s, motion.entry_s, reason))

                legacy_target = max((obj for obj in objects if obj.lane_state is True),
                                    key=lambda obj: obj.risk_score, default=None)
                pipeline.latest_max_risk = legacy_target.risk_score if legacy_target else 0.0
                alerts = []
                if pipeline.legacy_warning_due(timestamp_s) and legacy_target is not None:
                    alerts.append(("legacy", "legacy_risk", legacy_target, Motion(None)))
                lane_candidates = {track_id: reason for track_id, reason in candidates.items()
                                   if reason == "in_lane_ttc"}
                for track_id, reason in ttc_only.update(lane_candidates, timestamp_s):
                    alerts.append(("ttc_only", reason, *tracked[track_id]))
                for track_id, reason in combined.update(candidates, timestamp_s):
                    alerts.append(("ttc_and_cut_in", reason, *tracked[track_id]))

                for rule, reason, obj, motion in alerts:
                    counts[rule] += 1
                    if rule == "ttc_and_cut_in" and reason == "predicted_cut_in":
                        counts["predicted_cut_in"] += 1
                    events.writerow((scene, frame_index, round(timestamp_s, 3), rule, reason,
                                     obj.track_id, CLASS_INFO[obj.class_id].name, motion.ttc_s,
                                     motion.entry_s, obj.distance_m, round(obj.risk_score, 2)))

                active_tracks = [track_id for track_id in candidates if track_id in combined.active]
                if active_tracks:
                    track_id = min(active_tracks, key=lambda key: tracked[key][1].ttc_s)
                    motion = tracked[track_id][1]
                    label = f"ID {track_id} | TTC {motion.ttc_s:.1f}s"
                    if candidates[track_id] == "predicted_cut_in":
                        label += f" | Seride giris {motion.entry_s:.1f}s"
                    draw_badge(result, label, (12, 25), (0, 0, 200))
                preview.write(result)

                if frame_index % 300 == 0:
                    print(f"{frame_index} kare işlendi", flush=True)
    finally:
        capture.release()
        preview.release()

    if frame_index == 0:
        raise RuntimeError("Videodan kare okunamadı.")
    summary = {
        "input": args.input.name, "yolo_weights": args.yolo.name, "frames": frame_index,
        "duration_s": round(timestamp_s + 1.0 / fps, 3), "scenes": scene,
        "scene_start_frames": args.scene_start_frame,
        "confidence": args.conf, "ttc_limit_s": args.ttc_limit, "entry_limit_s": args.entry_limit,
        **{key: counts[key] for key in ("vehicle_detections", "tracked_vehicle_observations",
                                       "lane_observations", "ttc_estimates", "legacy", "ttc_only",
                                       "ttc_and_cut_in", "predicted_cut_in")},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--yolo", type=Path, default=Path("yolo11s.pt"))
    parser.add_argument("--yolopv2", type=Path, default=Path("yolopv2.pt"))
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--ttc-limit", type=float, default=3.0, help="TTC deney eşiği, saniye")
    parser.add_argument("--entry-limit", type=float, default=1.2, help="Şeride giriş deney eşiği, saniye")
    parser.add_argument("--scene-start-frame", type=int, nargs="*", default=[], help="Kurgu kesimleri, ilk kare 1")
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    if not 0 < args.conf <= 1 or not 0 < args.ttc_limit or not 0 < args.entry_limit:
        parser.error("Güven eşiği ve süre eşikleri pozitif olmalı.")
    if any(frame < 2 for frame in args.scene_start_frame) or (args.max_frames is not None and args.max_frames < 1):
        parser.error("Kesim kareleri 2'den, kare limiti 1'den başlamalı.")
    return args


if __name__ == "__main__":
    print(json.dumps(run_experiment(parse_args()), indent=2))
