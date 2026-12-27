"""Short, image-supported recovery of already confirmed vehicle tracks."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from collections.abc import Iterable
from typing import TYPE_CHECKING

import cv2
import numpy as np

from adas_video_evaluation import iou

if TYPE_CHECKING:
    from hybrid_adas import Detection


ROAD_VEHICLES = {2, 3, 5, 7}
MIN_RECOVERY_CONFIDENCE = 0.15
MIN_CONFIRMED_FRAMES = 2
MAX_RECOVERY_SECONDS = 0.45
MAX_REATTACH_SECONDS = 0.55
MIN_FLOW_POINTS = 6
DETECTION_OVERLAP = 0.55
NEW_ID_OVERLAP = 0.65
UNCLASSIFIED_OVERLAP = 0.75
RECENT_BOX_MAX_AGE_S = 0.15
RECENT_BOX_OVERLAP = 0.50


@dataclass(frozen=True)
class TrackMemory:
    detection: Detection
    last_strong_s: float
    strong_frames: int
    last_observed_s: float


def boxes_to_refine(tracks: Iterable[TrackMemory], current: list[tuple[float, ...]],
                    time_s: float) -> list[tuple[float, ...]]:
    return [memory.detection.box_xyxy for memory in tracks
            if memory.strong_frames >= MIN_CONFIRMED_FRAMES and time_s - memory.last_strong_s <= MAX_RECOVERY_SECONDS
            and not any(iou(memory.detection.box_xyxy, box) >= DETECTION_OVERLAP for box in current)]


def supported_transform(start: np.ndarray, end: np.ndarray,
                        width: float, height: float) -> np.ndarray | None:
    # Yönü değişen bir aracın kutusu iki eksende farklı büyüyebilir.
    for estimate in (cv2.estimateAffinePartial2D, cv2.estimateAffine2D):
        affine, support = estimate(start, end, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if affine is None or support is None or support.sum() < max(MIN_FLOW_POINTS, 0.60 * len(start)):
            continue
        inliers = start[support.ravel().astype(bool)].reshape(-1, 2)
        if np.any(np.ptp(inliers, axis=0) < (0.20 * width, 0.20 * height)):
            continue
        linear = affine[:, :2]
        large, small = np.linalg.svd(linear, compute_uv=False)
        rotation = abs(np.degrees(np.arctan2(linear[1, 0], linear[0, 0])))
        if not 0.75 <= small <= large <= 1.35 or large / small > 1.20 or rotation > 20:
            continue
        shear = abs(np.dot(linear[:, 0], linear[:, 1])) / np.prod(np.linalg.norm(linear, axis=0))
        if shear <= 0.15 and np.linalg.det(linear) > 0:
            return affine
    return None


def follow_vehicle(previous: np.ndarray, current: np.ndarray,
                   box: tuple[float, float, float, float]) -> tuple[float, float, float, float] | None:
    """Use only interior image points that survive forward and backward matching."""
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    if min(width, height) < 24:
        return None
    height_px, width_px = previous.shape
    left = max(0, round(x1 + 0.15 * width))
    right = min(width_px, round(x2 - 0.15 * width))
    top = max(0, round(y1 + 0.15 * height))
    bottom = min(height_px, round(y2 - 0.15 * height))
    roi = previous[top:bottom, left:right]
    if min(roi.shape) < 8:
        return None
    points = cv2.goodFeaturesToTrack(roi, maxCorners=50, qualityLevel=0.03, minDistance=5)
    if points is None or len(points) < MIN_FLOW_POINTS:
        return None
    points += np.float32([[[left, top]]])
    next_points, forward, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    if next_points is None or forward is None:
        return None
    good = forward.ravel().astype(bool) & np.isfinite(next_points).all(axis=(1, 2))
    if good.sum() < MIN_FLOW_POINTS:
        return None
    points, next_points = points[good], next_points[good]
    reverse, backward, _ = cv2.calcOpticalFlowPyrLK(current, previous, next_points, None)
    if reverse is None or backward is None:
        return None
    consistent = backward.ravel().astype(bool) & (np.linalg.norm(points - reverse, axis=2).ravel() <= 1.5)
    if consistent.sum() < MIN_FLOW_POINTS:
        return None
    start, end = points[consistent], next_points[consistent]
    affine = supported_transform(start, end, width, height)
    if affine is None:
        return None
    corners = cv2.transform(np.float32([[[x1, y1], [x2, y1], [x1, y2], [x2, y2]]]), affine)[0]
    low, high = corners.min(axis=0), corners.max(axis=0)
    shift = (low + high) / 2 - ((x1 + x2) / 2, (y1 + y2) / 2)
    if np.any(np.abs(shift) > (max(20, 0.65 * width), max(20, 0.65 * height))):
        return None
    clipped = (max(0.0, float(low[0])), max(0.0, float(low[1])),
               min(float(width_px), float(high[0])), min(float(height_px), float(high[1])))
    actual_area = (clipped[2] - clipped[0]) * (clipped[3] - clipped[1])
    if clipped[2] <= clipped[0] or clipped[3] <= clipped[1] or actual_area < 0.75 * np.prod(high - low):
        return None
    return clipped


class VehicleTrackRecovery:
    def __init__(self, *, refine_measurements: bool = False):
        self.previous: np.ndarray | None = None
        self.tracks: dict[int, TrackMemory] = {}
        self.refine_measurements = refine_measurements

    def reset(self) -> None:
        self.previous = None
        self.tracks.clear()

    def update(self, frame: np.ndarray, time_s: float, detections: list[Detection],
               weak: list[Detection], new_ids: set[int],
               unclassified: Iterable[Detection] = ()) -> tuple[list[Detection], dict[int, int]]:
        current = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        strong = {item.track_id: item for item in detections
                  if item.track_id is not None and item.class_id in ROAD_VEHICLES}
        prop = {}
        recent_boxes = {}
        if self.previous is not None:
            for track_id, memory in self.tracks.items():
                age = time_s - memory.last_strong_s
                limit = MAX_RECOVERY_SECONDS
                if new_ids and memory.detection.source == "weak_detection":
                    limit = MAX_REATTACH_SECONDS
                if track_id in strong or memory.strong_frames < MIN_CONFIRMED_FRAMES or age > limit:
                    continue
                box = follow_vehicle(self.previous, current, memory.detection.box_xyxy)
                if box is not None:
                    prop[track_id] = box
                elif (self.refine_measurements and memory.detection.source != "optical_flow"
                      and time_s - memory.last_observed_s <= RECENT_BOX_MAX_AGE_S):
                    recent_boxes[track_id] = memory.detection.box_xyxy

        # Only a unique match to a freshly issued ID can reconnect an interrupted trace.
        recovery_boxes = prop | recent_boxes
        pairs = [(current_id, old_id) for current_id in new_ids & strong.keys()
                 for old_id, box in recovery_boxes.items()
                 if iou(box, strong[current_id].box_xyxy) >= NEW_ID_OVERLAP]
        new_matches = Counter(current_id for current_id, _ in pairs)
        old_matches = Counter(old_id for _, old_id in pairs)
        aliases = {current_id: old_id for current_id, old_id in pairs
                   if new_matches[current_id] == old_matches[old_id] == 1}
        output = [replace(item, track_id=aliases[item.track_id]) if item.track_id in aliases else item
                  for item in detections]
        updated = {}
        for current_id, item in strong.items():
            track_id = aliases.get(current_id, current_id)
            memory = self.tracks.get(track_id)
            updated[track_id] = TrackMemory(replace(item, track_id=track_id), time_s,
                                            1 if memory is None else memory.strong_frames + 1, time_s)

        available_weak = list(weak)
        supported = {}
        if self.refine_measurements:
            for candidate in unclassified:
                matches = [track_id for track_id, box in prop.items()
                           if iou(candidate.box_xyxy, box) >= UNCLASSIFIED_OVERLAP]
                if len(matches) == 1 and candidate.confidence >= 0.30:
                    track_id = matches[0]
                    if track_id not in supported or candidate.confidence > supported[track_id].confidence:
                        supported[track_id] = candidate
        for track_id, box in recovery_boxes.items():
            active = [item for item in output if item.track_id is not None or not self.refine_measurements]
            if track_id in updated or any(iou(box, item.box_xyxy) >= DETECTION_OVERLAP for item in active):
                continue
            memory = self.tracks[track_id]
            if time_s - memory.last_strong_s > MAX_RECOVERY_SECONDS:
                continue
            candidate = max(available_weak, key=lambda item: iou(box, item.box_xyxy), default=None)
            min_overlap = RECENT_BOX_OVERLAP if track_id in recent_boxes else DETECTION_OVERLAP
            unambiguous = candidate is not None and (track_id not in recent_boxes or
                not any(other_id != track_id and iou(other, candidate.box_xyxy) >= RECENT_BOX_OVERLAP
                        for other_id, other in recovery_boxes.items()))
            if unambiguous and iou(box, candidate.box_xyxy) >= min_overlap:
                recovered = replace(memory.detection, box_xyxy=candidate.box_xyxy,
                                    confidence=candidate.confidence, source="weak_detection")
                available_weak.remove(candidate)
            elif track_id in supported:
                candidate = supported[track_id]
                recovered = replace(memory.detection, box_xyxy=candidate.box_xyxy,
                                    confidence=candidate.confidence, source="verified_box")
            elif track_id in prop:
                recovered = replace(memory.detection, box_xyxy=box, confidence=0.0, source="optical_flow")
            else:
                continue
            if self.refine_measurements and recovered.source != "optical_flow":
                output = [item for item in output if item.track_id is not None
                          or iou(item.box_xyxy, recovered.box_xyxy) < DETECTION_OVERLAP]
            output.append(recovered)
            observed_s = memory.last_observed_s if recovered.source == "optical_flow" else time_s
            updated[track_id] = replace(memory, detection=recovered, last_observed_s=observed_s)

        self.previous = current
        self.tracks = updated
        return output, aliases
