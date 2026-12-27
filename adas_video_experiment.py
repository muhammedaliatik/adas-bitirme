"""Çevrimdışı şeride giriş ve TTC uyarı deneyi."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter, deque
from collections.abc import Callable, Set
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from hybrid_adas import CLASS_INFO, FrameObject, HybridADAS, draw_badge, _mux_warning_audio
from adas_video_summary import MIN_TRACK_FRAMES, TrackTally, append_summary


VEHICLE_CLASSES = {2, 3, 5, 7}
WINDOW_S = 0.70
MIN_HISTORY_S = 0.35
MAX_GAP_S = 0.25
MIN_INWARD_RATE = 0.10
EPISODE_GAP_S = 0.50
CONFIRMATION_FRAMES = 3
URGENT_TTC_S = 1.0
URGENT_ENTRY_S = 0.60
URGENT_HISTORY_S = 0.35
URGENT_MIN_SPAN_S = 0.20
URGENT_MAX_SAMPLE_GAP_S = 0.18
URGENT_MIN_SAMPLES = 4
URGENT_MIN_INWARD_SHIFT = 0.10
URGENT_MIN_HEIGHT_GAIN = 0.12
URGENT_MIN_TIME_MARGIN_S = 0.20
URGENT_MIN_ROAD_COVERAGE = 0.80
LANE_FILTER_TIME_S = 0.10
LANE_HOLD_TIME_S = 0.25
LANE_MAX_JUMP_WIDTH = 0.10
LANE_SAMPLE_ROWS = 35
LANE_FIT_MIN_SPAN = 0.10
LANE_FIT_RESIDUAL = 0.018
LANE_FIT_MAX_EXTRAPOLATION = 0.06
LANE_WIDTH_MAX_AGE_S = 0.35
BOUNDARY_MAX_EXTRAPOLATION = 0.10
BOUNDARY_TTC_LIMIT_S = 2.0
BOUNDARY_MIN_INTRUSION = 0.14
BOUNDARY_MIN_GAIN = 0.06
BOUNDARY_MIN_HEIGHT_GAIN = 0.15
BOUNDARY_FORECAST_WINDOW_S = 0.30
BOUNDARY_FORECAST_MIN_SPAN_S = 0.18
BOUNDARY_FORECAST_TTC_S = 1.25
BOUNDARY_FORECAST_MAX_ENTRY_S = 0.35
BOUNDARY_FORECAST_MIN_GAIN = 0.025


@dataclass(frozen=True)
class Observation:
    time_s: float
    inverse_height: float
    lane_position: float | None
    lane_source: str = "raw"
    track_source: str = "bytetrack"
    road_supported: bool = False


@dataclass(frozen=True)
class Motion:
    lane_position: float | None
    ttc_s: float | None = None
    entry_s: float | None = None


@dataclass(frozen=True)
class BoundaryContact:
    side: str
    intrusion: float
    lower_x: float | None = None
    source: str = "segmentation"


class TemporalLaneBounds:
    """Filter the lane at fixed image rows before measuring moving objects."""

    def __init__(self, width: int, height: int):
        self.rows = np.unique(np.linspace(0, height - 1, min(height, LANE_SAMPLE_ROWS), dtype=int))
        self.bounds = np.full((len(self.rows), 2), np.nan)
        self.last_seen = np.full(len(self.rows), -np.inf)
        self.accepted = np.zeros(len(self.rows), dtype=bool)
        self.max_jump = width * LANE_MAX_JUMP_WIDTH
        self.time_s = -np.inf

    def update(self, time_s: float, measure: Callable[[int], tuple[int, int] | None]) -> None:
        self.time_s = time_s
        for i, row in enumerate(self.rows):
            age = time_s - self.last_seen[i]
            raw = measure(int(row))
            self.accepted[i] = False
            if raw is None:
                continue
            if age > LANE_HOLD_TIME_S:
                self.bounds[i] = raw
            else:
                shift = np.asarray(raw) - self.bounds[i]
                if np.max(np.abs(shift)) > self.max_jump:
                    continue
                self.bounds[i] += -math.expm1(-age / LANE_FILTER_TIME_S) * shift
            self.last_seen[i] = time_s
            self.accepted[i] = True

    def at(self, row: int) -> tuple[tuple[float, float] | None, str]:
        row = int(np.clip(row, self.rows[0], self.rows[-1]))
        right = int(np.searchsorted(self.rows, row))
        left = right if self.rows[right] == row else right - 1
        if not np.isfinite(self.last_seen[[left, right]]).all():
            return None, "missing"
        if self.time_s - min(self.last_seen[left], self.last_seen[right]) > LANE_HOLD_TIME_S:
            return None, "missing"
        bounds = self.bounds[left]
        if left != right:
            fraction = (row - self.rows[left]) / (self.rows[right] - self.rows[left])
            bounds = bounds + fraction * (self.bounds[right] - bounds)
        source = "filtered" if self.accepted[left] and self.accepted[right] else "held"
        return (float(bounds[0]), float(bounds[1])), source


@dataclass(frozen=True)
class LaneLine:
    slope: float
    intercept: float
    start_y: float
    end_y: float

    def at(self, y: float) -> float | None:
        if self.start_y - LANE_FIT_MAX_EXTRAPOLATION <= y <= self.end_y + LANE_FIT_MAX_EXTRAPOLATION:
            return self.intercept + y * self.slope
        return None


def fit_lane_line(rows: np.ndarray, columns: np.ndarray) -> LaneLine | None:
    if len(rows) < 5 or rows[-1] - rows[0] < LANE_FIT_MIN_SPAN:
        return None

    first, second = np.triu_indices(len(rows), k=1)
    dy = rows[second] - rows[first]
    dx = columns[second] - columns[first]
    separated = dy >= LANE_FIT_MIN_SPAN / 2
    slope = float(np.median(dx[separated] / dy[separated]))
    intercept = float(np.median(columns - rows * slope))
    inlier = np.abs(columns - (intercept + rows * slope)) <= LANE_FIT_RESIDUAL
    support = rows[inlier]
    if len(support) < max(5, 0.50 * len(rows)) or support[-1] - support[0] < LANE_FIT_MIN_SPAN:
        return None
    slope, intercept = np.polyfit(support, columns[inlier], 1)
    return LaneLine(float(slope), float(intercept), float(support[0]), float(support[-1]))


class SpatialLaneBounds:
    """Recover missing rows from current markings, using only recent measured lane width."""

    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.rows = np.unique(np.rint(np.linspace(0.38, 0.92, LANE_SAMPLE_ROWS) * (height - 1)).astype(int))
        self.normalized_rows = self.rows / max(1, height - 1)
        self.left: LaneLine | None = None
        self.right: LaneLine | None = None
        self.width_profile: LaneLine | None = None
        self.width_edges: tuple[LaneLine, LaneLine] | None = None
        self.width_time_s = -math.inf
        self.time_s = 0.0

    def update(self, time_s: float, mask: np.ndarray | None) -> None:
        self.time_s = time_s
        self.left = self.right = None
        if mask is None or self.width < 3:
            return
        samples = mask[self.rows]
        center = self.width // 2
        left = np.where(samples[:, :center], np.arange(center), -1).max(axis=1)
        right = np.where(samples[:, center + 1:], np.arange(center + 1, self.width), self.width).min(axis=1)
        valid_left, valid_right = left >= 0, right < self.width
        self.left = fit_lane_line(self.normalized_rows[valid_left], left[valid_left] / self.width)
        self.right = fit_lane_line(self.normalized_rows[valid_right], right[valid_right] / self.width)
        if self.left is None or self.right is None:
            return

        start = max(self.left.start_y, self.right.start_y)
        end = min(self.left.end_y, self.right.end_y)
        slope = self.right.slope - self.left.slope
        intercept = self.right.intercept - self.left.intercept
        if (end - start >= LANE_FIT_MIN_SPAN and slope >= 0.10
                and 0.08 <= intercept + start * slope <= intercept + end * slope <= 0.85):
            self.width_profile = LaneLine(slope, intercept, start, end)
            self.width_edges = (self.left, self.right)
            self.width_time_s = time_s
        else:
            self.width_profile = None
            self.width_edges = None

    def at(self, row: int) -> tuple[tuple[float, float] | None, str]:
        y = row / max(1, self.height - 1)
        left = self.left.at(y) if self.left else None
        right = self.right.at(y) if self.right else None
        if left is None and right is None:
            return None, "missing"

        if (self.width_profile is None or self.width_edges is None
                or self.time_s - self.width_time_s > LANE_WIDTH_MAX_AGE_S):
            return None, "missing"
        width = self.width_profile.at(y)
        if width is None or not 0.08 <= width <= 0.85:
            return None, "missing"

        source = "spatial_pair"
        if left is None or right is None:
            side = 1 if left is None else 0
            visible = right if left is None else left
            last_edge = self.width_edges[side].at(y)
            if last_edge is None or abs(visible - last_edge) > 2 * LANE_FIT_RESIDUAL:
                return None, "missing"
            if left is None:
                left = visible - width
            else:
                right = visible + width
            source = "spatial_width"
        if not 0 <= left < right <= 1 or not 0.08 <= right - left <= 0.85:
            return None, "missing"
        return (left * self.width, right * self.width), source

    def contact(self, box: tuple[float, float, float, float]) -> BoundaryContact | None:
        x1, _, x2, y2 = box
        y = (y2 - 2) / (self.height - 1)
        center = (x1 + x2) / 2
        box_width = x2 - x1
        candidates = []
        for side, line, direction in (("left", self.left, -1), ("right", self.right, 1)):
            if line is None or not line.start_y - BOUNDARY_MAX_EXTRAPOLATION <= y <= line.end_y:
                continue
            if not 0.10 <= direction * line.slope <= 1.25:
                continue
            lower_edge = line.intercept + line.slope * 0.78
            if not 0.04 <= direction * (lower_edge - 0.5) <= 0.47:
                continue
            edge = (line.intercept + line.slope * y) * self.width
            reach = direction * (center - edge) / box_width
            if 0 <= reach <= 0.65:
                candidates.append(BoundaryContact(side, 0.43 - reach, lower_edge))
        return candidates[0] if len(candidates) == 1 else None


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

    def confirms_urgent_entry(self, track_id: int, motion: Motion) -> bool:
        position, ttc_s, entry_s = motion.lane_position, motion.ttc_s, motion.entry_s
        if (position is None or 0 <= position <= 1 or ttc_s is None or entry_s is None
                or not (0 < ttc_s <= URGENT_TTC_S and 0 < entry_s <= URGENT_ENTRY_S
                        and ttc_s - entry_s >= URGENT_MIN_TIME_MARGIN_S)):
            return False
        history = self.tracks.get(track_id)
        if not history:
            return False
        now = history[-1].time_s
        recent = [item for item in history if now - item.time_s <= URGENT_HISTORY_S
                  and item.lane_source == "raw" and item.track_source == "bytetrack"
                  and item.lane_position is not None]
        if len(recent) < URGENT_MIN_SAMPLES or recent[-1] is not history[-1]:
            return False
        if recent[-1].time_s - recent[0].time_s < URGENT_MIN_SPAN_S - 1e-9:
            return False
        if any(second.time_s - first.time_s > URGENT_MAX_SAMPLE_GAP_S for first, second in zip(recent, recent[1:])):
            return False

        left_side = position < 0
        offsets = [-item.lane_position if left_side else item.lane_position - 1.0 for item in recent]
        if any(offset <= 0 for offset in offsets):
            return False
        prior_changes = [first - second for first, second in zip(offsets[:-2], offsets[1:-1])]
        if (sum(change > 0 for change in prior_changes) < 2
                or offsets[0] - offsets[-2] < URGENT_MIN_INWARD_SHIFT or offsets[-1] > offsets[-2]):
            return False
        return recent[0].inverse_height / recent[-1].inverse_height - 1 >= URGENT_MIN_HEIGHT_GAIN

    def confirms_imminent_entry(self, track_id: int, motion: Motion) -> bool:
        """Require a near-term conflict with road support from recent observed frames."""
        position, ttc_s, entry_s = motion.lane_position, motion.ttc_s, motion.entry_s
        if (position is None or not (-0.15 <= position < 0 or 1 < position <= 1.15)
                or ttc_s is None or entry_s is None
                or not (0 < ttc_s <= 0.35 and 0 < entry_s <= 0.12 and ttc_s - entry_s >= 0.12)):
            return False
        recent = list(self.tracks[track_id])[-4:]
        if (len(recent) < 4 or recent[-1].time_s - recent[0].time_s > 0.35
                or any(item.track_source != "bytetrack" or item.lane_position is None for item in recent)
                or any(item.lane_source != "raw" for item in recent[:-1])
                or recent[-1].lane_source not in {"raw", "spatial_width", "spatial_pair"}
                or not any(item.road_supported for item in recent)):
            return False
        offsets = [-item.lane_position if position < 0 else item.lane_position - 1 for item in recent]
        return (offsets[-1] > 0 and offsets[0] - offsets[-1] >= 0.25
                and all(first > second for first, second in zip(offsets, offsets[1:]))
                and recent[0].inverse_height / recent[-1].inverse_height >= 1.30)


class BoundaryHistory:
    """Confirm progression over a visible marking when a full lane is unavailable."""

    def __init__(self):
        self.previous: dict[int, tuple[float, BoundaryContact]] = {}

    def update(self, track_id: int, timestamp_s: float, contact: BoundaryContact,
               motion: Motion, samples: deque[Observation], source: str) -> bool:
        previous = self.previous.get(track_id)
        self.previous[track_id] = (timestamp_s, contact)
        if (previous is None or source != "bytetrack" or motion.ttc_s is None
                or not 0 < motion.ttc_s <= BOUNDARY_TTC_LIMIT_S or contact.intrusion < BOUNDARY_MIN_INTRUSION):
            return False
        observed_s, prior = previous
        if (not 0 < timestamp_s - observed_s <= MAX_GAP_S or contact.side != prior.side
                or contact.intrusion - prior.intrusion < BOUNDARY_MIN_GAIN):
            return False
        return samples[0].inverse_height / samples[-1].inverse_height - 1 >= BOUNDARY_MIN_HEIGHT_GAIN

    def prune(self, timestamp_s: float) -> None:
        self.previous = {track_id: item for track_id, item in self.previous.items()
                         if timestamp_s - item[0] <= MAX_GAP_S}


def marking_ridges(frame: np.ndarray) -> np.ndarray:
    """Find bright narrow markings by comparing them with road on both sides."""
    h, w = frame.shape[:2]
    resized = cv2.resize(frame, (640, round(640 * h / w)))
    gray = cv2.GaussianBlur(cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.int16)
    ridge = np.zeros_like(gray)
    for offset in (3, 5, 8):
        middle = gray[:, offset:-offset]
        contrast = np.minimum(middle - gray[:, :-2 * offset], middle - gray[:, 2 * offset:])
        np.maximum(ridge[:, offset:-offset], contrast, out=ridge[:, offset:-offset])
    return (ridge >= 8).astype(np.uint8) * 255


def contact_from_ridge(ridge: np.ndarray, box: tuple[float, float, float, float],
                       image_width: int) -> BoundaryContact | None:
    height, width = ridge.shape
    x1, _, x2, y2 = (value * width / image_width for value in box)
    center = (x1 + x2) / 2
    top = max(round(0.46 * height), round(y2) + 3)
    bottom = round(0.822 * height)
    if bottom - top < 0.13 * height:
        return None
    matches = []
    for side, direction, limits in (("left", -1, (center - 5, x2 + 30)),
                                    ("right", 1, (x1 - 30, center + 5))):
        left = max(0, round(limits[0]))
        right = min(width, round(limits[1]))
        if right <= left:
            continue
        area = np.zeros_like(ridge)
        area[top:bottom, left:right] = ridge[top:bottom, left:right]
        found = cv2.HoughLinesP(area, 1, np.pi / 360, 16,
                                minLineLength=round(0.075 * height), maxLineGap=round(0.067 * height))
        if found is None:
            continue
        lines = []
        for xa, ya, xb, yb in found[:, 0]:
            span = abs(yb - ya)
            if span < 0.13 * height or min(ya, yb) - y2 > 0.09 * height:
                continue
            slope = (xb - xa) / (yb - ya)
            lower_x = (xa + slope * (0.78 * height - ya)) / width
            if not -0.20 <= direction * slope <= 1.7 or not -0.035 <= direction * (lower_x - 0.5) <= 0.47:
                continue
            edge_x = xa + slope * (y2 - ya)
            reach = direction * (center - edge_x) / (x2 - x1)
            if 0 <= reach <= 0.65:
                lines.append((span, reach, lower_x))
        if len(lines) >= 2:
            longest, reach, lower_x = max(lines, key=lambda line: line[0])
            support = [(gap, x) for span, gap, x in lines if span >= 0.80 * longest
                       and abs(gap - reach) <= 0.09 and abs(x - lower_x) <= 0.025]
            if len(support) >= 2:
                gap, anchor = np.median(support, axis=0)
                matches.append(BoundaryContact(side, 0.43 - float(gap), float(anchor), "ridge"))
    return matches[0] if len(matches) == 1 else None


class BoundaryForecast:
    """Forecast entry from the inward movement of the observed vehicle footprint."""

    def __init__(self):
        self.observations: dict[int, deque[tuple[float, BoundaryContact]]] = {}

    def prune(self, timestamp_s: float) -> None:
        self.observations = {track_id: observations for track_id, observations in self.observations.items()
                             if timestamp_s - observations[-1][0] <= BOUNDARY_FORECAST_WINDOW_S}

    def update(self, track_id: int, timestamp_s: float, contact: BoundaryContact, motion: Motion,
               samples: deque[Observation], confidence: float, entry_limit_s: float) -> float | None:
        recent = self.observations.setdefault(track_id, deque())
        if recent and (contact.side != recent[-1][1].side or timestamp_s - recent[-1][0] > URGENT_MAX_SAMPLE_GAP_S):
            recent.clear()
        recent.append((timestamp_s, contact))
        while timestamp_s - recent[0][0] > BOUNDARY_FORECAST_WINDOW_S:
            recent.popleft()
        if (len(recent) < 3 or timestamp_s - recent[0][0] < BOUNDARY_FORECAST_MIN_SPAN_S
                or contact.source != "segmentation" or motion.ttc_s is None
                or not 0 < motion.ttc_s <= BOUNDARY_FORECAST_TTC_S or confidence < 0.30
                or not -0.10 <= contact.intrusion < BOUNDARY_MIN_INTRUSION):
            return None
        first_s, first = recent[0]
        middle_s, middle = min(list(recent)[1:-1], key=lambda item: abs(item[0] - (first_s + timestamp_s) / 2))
        if first.intrusion > -0.03 or samples[0].inverse_height / samples[-1].inverse_height - 1 < BOUNDARY_MIN_HEIGHT_GAIN:
            return None
        rates = []
        for start, end, elapsed in ((first, middle, middle_s - first_s), (middle, contact, timestamp_s - middle_s)):
            gain = end.intrusion - start.intrusion
            if (gain < BOUNDARY_FORECAST_MIN_GAIN or start.lower_x is None or end.lower_x is None
                    or abs(end.lower_x - start.lower_x) > 0.65 * elapsed):
                return None
            rates.append(gain / elapsed)
        time_to_entry = (BOUNDARY_MIN_INTRUSION - contact.intrusion) / float(np.median(rates))
        if time_to_entry <= min(BOUNDARY_FORECAST_MAX_ENTRY_S, entry_limit_s, motion.ttc_s - URGENT_MIN_TIME_MARGIN_S):
            return time_to_entry
        return None


def road_corridor_visible(mask: np.ndarray | None, box: tuple[float, float, float, float],
                          ego_bounds: tuple[int, int] | None) -> bool:
    """Check ground support between the target and the lane below the vehicle box."""
    if mask is None or ego_bounds is None:
        return False
    height, width = mask.shape
    x1, y1, x2, y2 = box
    target_x = round((x1 + x2) / 2)
    lane_left, lane_right = ego_bounds
    if not (0 <= target_x < width and 0 <= lane_left < lane_right < width):
        return False
    if lane_left <= target_x <= lane_right:
        return False
    # Check entry toward the near side of the ego lane. A car farther inside
    # the lane can hide the road at its center without blocking this path.
    inset = (lane_right - lane_left) / 4
    lane_x = round(lane_left + inset if target_x < lane_left else lane_right - inset)

    start_y = max(0, round(y2 + 0.015 * height))
    end_y = min(height - 1, round(y2 + min(0.04 * height, 0.26 * (y2 - y1))))
    if end_y <= start_y:
        return False
    span = np.unique(np.rint(np.linspace(start_y, end_y, 7)).astype(int))
    rows = mask[span]
    margin = max(2, round(0.05 * (x2 - x1)))
    target = rows[:, max(0, target_x - margin):min(width, target_x + margin + 1)].mean(axis=1)
    ego = rows[:, max(0, lane_x - margin):min(width, lane_x + margin + 1)].mean(axis=1)
    left, right = sorted((lane_x, target_x))
    corridor = rows[:, left:right + 1].mean(axis=1)
    return bool(np.count_nonzero((target >= 0.60) & (ego >= 0.60) & (corridor >= URGENT_MIN_ROAD_COVERAGE)) >= 2)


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

    def update(self, candidates: dict[int, str], timestamp_s: float,
               confirmed_urgent: Set[int] = frozenset()) -> list[tuple[int, str]]:
        self.streaks = {track_id: self.streaks.get(track_id, 0) + 1 for track_id in candidates}
        self.active = {track_id: last for track_id, last in self.active.items()
                       if timestamp_s - last <= EPISODE_GAP_S}
        new_events = []
        for track_id, reason in candidates.items():
            is_urgent_entry = reason in {"predicted_cut_in", "boundary_intrusion"} and track_id in confirmed_urgent
            if self.streaks[track_id] < CONFIRMATION_FRAMES and not is_urgent_entry:
                continue
            if track_id not in self.active:
                new_events.append((track_id, reason))
            self.active[track_id] = timestamp_s
        return new_events


def observe(obj: FrameObject, pipeline: HybridADAS, timestamp_s: float,
            width: int, height: int, lane_filter: TemporalLaneBounds | None = None,
            lane_completion: SpatialLaneBounds | None = None) -> Observation | None:
    x1, y1, x2, y2 = obj.box_xyxy
    box_height = y2 - y1
    if box_height < 12 or x1 < 1 or x2 >= width - 1 or y1 < 1 or y2 >= height - 1:
        return None
    row = round(y2 - 2)
    if lane_filter is None:
        bounds, source = pipeline.ego_lane_bounds(row), "raw"
        if bounds is None and lane_completion is not None:
            bounds, source = lane_completion.at(row)
    else:
        bounds, source = lane_filter.at(row)
    position = None
    if bounds is not None:
        left, right = bounds
        position = ((x1 + x2) / 2 - left) / (right - left)
    return Observation(timestamp_s, 1.0 / box_height, position, source, obj.track_source)


def run_experiment(args: argparse.Namespace) -> dict:
    stabilize_lane = getattr(args, "stabilize_lane", False)
    complete_lane = getattr(args, "complete_lane", False)
    recover_tracks = getattr(args, "recover_tracks", False)
    urgent_cut_in = getattr(args, "urgent_cut_in", False)
    imminent_cut_in = getattr(args, "imminent_cut_in", False)
    refine_measurements = getattr(args, "refine_measurements", False)
    forecast_boundary = getattr(args, "forecast_boundary", False)
    filter_ego_hood = getattr(args, "filter_ego_hood", False)
    show_detector_only = getattr(args, "show_detector_only", False)
    compact_labels = getattr(args, "compact_labels", False)
    warning_audio = getattr(args, "warning_audio", False)
    export_overlay_data = getattr(args, "export_overlay_data", False)
    if complete_lane and stabilize_lane:
        raise ValueError("Şerit tamamlama ve zamansal şerit filtresi ayrı deney seçenekleridir.")
    if refine_measurements and not recover_tracks:
        raise ValueError("Ölçüm doğrulaması için iz kurtarma etkin olmalıdır.")
    if forecast_boundary and not refine_measurements:
        raise ValueError("Şerit sınırı tahmini için ölçüm doğrulaması etkin olmalıdır.")
    if imminent_cut_in and not urgent_cut_in:
        raise ValueError("Çok yakın geçiş için erken onay etkin olmalıdır.")
    boundary_limit_s = min(args.ttc_limit, BOUNDARY_TTC_LIMIT_S)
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
        pipeline_options = {"refine_measurements": True} if refine_measurements else {}
        if filter_ego_hood:
            pipeline_options["filter_ego_hood"] = True
        if show_detector_only:
            pipeline_options["show_detector_only"] = True
        if compact_labels:
            pipeline_options["compact_labels"] = True
        pipeline = HybridADAS(str(args.yolopv2), str(args.yolo), args.conf, audio_warning=False,
                              recover_tracks=recover_tracks, **pipeline_options)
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
    lane_filter = TemporalLaneBounds(width, height) if stabilize_lane else None
    lane_completion = SpatialLaneBounds(width, height) if complete_lane else None
    boundary_history = BoundaryHistory() if refine_measurements else None
    boundary_forecast = BoundaryForecast() if forecast_boundary else None
    raw_lane = lane_completion or (SpatialLaneBounds(width, height) if refine_measurements else None)
    if stabilize_lane or complete_lane:
        trace_fields += ("lane_source",)
    if recover_tracks:
        trace_fields += ("track_source", "detection_confidence")
    if urgent_cut_in or refine_measurements:
        event_fields += ("confirmation",)
    if urgent_cut_in:
        trace_fields += ("urgent_cut_in_confirmed",)
    if refine_measurements:
        trace_fields += ("boundary_side", "boundary_intrusion")
    if forecast_boundary:
        trace_fields += ("forecast_boundary_source", "forecast_boundary_intrusion", "forecast_boundary_entry_s")
    counts = Counter()
    frame_index = 0
    timestamp_s = -1.0 / fps
    scene = 1
    reset_frames = set(args.scene_start_frame)
    track_tally = TrackTally()
    history = MotionHistory()
    ttc_only = WarningEpisodes()
    combined = WarningEpisodes()

    started = time.perf_counter()
    summary_frames = 0
    audio_times: list[float] = []
    try:
        with ExitStack() as files:
            event_file = files.enter_context((out / "events.csv").open("w", newline="", encoding="utf-8-sig"))
            trace_file = files.enter_context((out / "tracks.csv").open("w", newline="", encoding="utf-8-sig"))
            events = csv.writer(event_file)
            traces = csv.writer(trace_file)
            events.writerow(event_fields)
            traces.writerow(trace_fields)
            overlay_data = None
            if export_overlay_data:
                overlay_file = files.enter_context((out / "objects.csv").open("w", newline="", encoding="utf-8-sig"))
                overlay_data = csv.writer(overlay_file)
                overlay_data.writerow(("scene", "frame", "time_s", "track_id", "class_name", "x1", "y1", "x2", "y2",
                                       "track_source", "detection_confidence", "distance_m", "legacy_risk", "legacy_in_lane"))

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
                    pipeline.reset_tracking()
                    scene += 1
                    history = MotionHistory()
                    ttc_only = WarningEpisodes()
                    combined = WarningEpisodes()
                    if stabilize_lane:
                        lane_filter = TemporalLaneBounds(width, height)
                    if complete_lane:
                        lane_completion = SpatialLaneBounds(width, height)
                    raw_lane = lane_completion or (SpatialLaneBounds(width, height) if refine_measurements else None)
                    if refine_measurements:
                        boundary_history = BoundaryHistory()
                    if forecast_boundary:
                        boundary_forecast = BoundaryForecast()

                result, _ = pipeline.process_frame(raw, timestamp_s, detect_on_raw=True)
                if lane_filter is not None:
                    lane_filter.update(timestamp_s, pipeline.ego_lane_bounds)
                if raw_lane is not None:
                    raw_lane.update(timestamp_s, pipeline.latest_lane_mask)
                if boundary_history is not None:
                    boundary_history.prune(timestamp_s)
                if boundary_forecast is not None:
                    boundary_forecast.prune(timestamp_s)
                alternate_lane = None
                ridge = None
                track_tally.observe(scene, pipeline.latest_objects)
                if overlay_data is not None:
                    overlay_data.writerows((scene, frame_index, round(timestamp_s, 3), obj.track_id,
                                             CLASS_INFO[obj.class_id].name, *obj.box_xyxy,
                                             obj.track_source, obj.detection_confidence, obj.distance_m,
                                             round(obj.risk_score, 2) if obj.track_source == "bytetrack" else None,
                                             obj.lane_state)
                                            for obj in pipeline.latest_objects)
                objects = [obj for obj in pipeline.latest_objects if obj.class_id in VEHICLE_CLASSES]
                counts["vehicle_detections"] += sum(obj.track_source != "optical_flow" for obj in objects)
                history.prune(timestamp_s)
                candidates = {}
                urgent_tracks = set()
                forecast_tracks = set()
                imminent_tracks = set()
                tracked = {}
                for obj in objects:
                    if obj.track_id is None:
                        continue
                    measurement = None
                    if obj.track_source != "optical_flow":
                        measurement = observe(obj, pipeline, timestamp_s, width, height, lane_filter, lane_completion)
                    if (imminent_cut_in and measurement is not None and measurement.lane_position is not None
                            and (-0.45 <= measurement.lane_position < 0 or 1 < measurement.lane_position <= 1.45)
                            and measurement.lane_source == "raw"
                            and road_corridor_visible(pipeline.latest_driving_mask, obj.box_xyxy,
                                                      pipeline.ego_lane_bounds(round(obj.box_xyxy[3] - 2)))):
                        measurement = replace(measurement, road_supported=True)
                    motion = Motion(None) if measurement is None else history.update(obj.track_id, measurement)
                    reason = warning_reason(motion, args.ttc_limit, args.entry_limit)
                    contact = None
                    if (boundary_history is not None and raw_lane is not None and measurement is not None
                            and reason is None and motion.lane_position is None
                            and (motion.ttc_s is None or motion.ttc_s <= boundary_limit_s)):
                        contact = raw_lane.contact(obj.box_xyxy)
                        if contact is None and motion.ttc_s is not None:
                            if alternate_lane is None:
                                alternate_lane = SpatialLaneBounds(width, height)
                                filtered = cv2.GaussianBlur(raw, (3, 3), 0)
                                _, mask = pipeline.lane_masks(filtered)
                                alternate_lane.update(timestamp_s, mask)
                            contact = alternate_lane.contact(obj.box_xyxy)
                        if contact is not None and boundary_history.update(
                                obj.track_id, timestamp_s, contact, motion, history.tracks[obj.track_id], obj.track_source):
                            reason = "boundary_intrusion"
                            urgent_tracks.add(obj.track_id)
                    forecast_contact = None
                    forecast_entry = None
                    if (boundary_forecast is not None and raw_lane is not None and measurement is not None
                            and reason is None and (motion.ttc_s is None or motion.ttc_s <= min(
                                args.ttc_limit, BOUNDARY_FORECAST_TTC_S))):
                        forecast_contact = raw_lane.contact(obj.box_xyxy) or contact
                        if forecast_contact is None and motion.ttc_s is not None:
                            if ridge is None:
                                ridge = marking_ridges(raw)
                            forecast_contact = contact_from_ridge(ridge, obj.box_xyxy, width)
                        if forecast_contact is not None:
                            forecast_entry = boundary_forecast.update(
                                obj.track_id, timestamp_s, forecast_contact, motion, history.tracks[obj.track_id],
                                obj.detection_confidence or 0.0, args.entry_limit)
                            if forecast_entry is not None:
                                motion = replace(motion, entry_s=forecast_entry)
                                reason = "predicted_cut_in"
                                urgent_tracks.add(obj.track_id)
                                forecast_tracks.add(obj.track_id)
                    tracked[obj.track_id] = obj, motion
                    if reason is not None:
                        candidates[obj.track_id] = reason
                    if (urgent_cut_in and reason == "predicted_cut_in"
                            and history.confirms_urgent_entry(obj.track_id, motion)
                            and road_corridor_visible(pipeline.latest_driving_mask, obj.box_xyxy,
                                                      pipeline.ego_lane_bounds(round(obj.box_xyxy[3] - 2)))):
                        urgent_tracks.add(obj.track_id)
                    if (imminent_cut_in and reason == "predicted_cut_in" and obj.track_id not in urgent_tracks
                            and history.confirms_imminent_entry(obj.track_id, motion)):
                        urgent_tracks.add(obj.track_id)
                        imminent_tracks.add(obj.track_id)
                    counts["tracked_vehicle_observations"] += 1
                    counts["lane_observations"] += motion.lane_position is not None
                    counts["ttc_estimates"] += motion.ttc_s is not None
                    trace = (scene, frame_index, round(timestamp_s, 3), obj.track_id,
                             CLASS_INFO[obj.class_id].name, *obj.box_xyxy, obj.lane_state,
                             obj.distance_m, round(obj.risk_score, 2), motion.lane_position,
                             motion.ttc_s, motion.entry_s, reason)
                    if stabilize_lane or complete_lane:
                        source = measurement.lane_source if measurement and motion.lane_position is not None else "missing"
                        trace += (source,)
                        counts[f"lane_{source}"] += 1
                    if recover_tracks:
                        trace += (obj.track_source, obj.detection_confidence)
                        counts[f"track_{obj.track_source}"] += 1
                    if urgent_cut_in:
                        trace += (reason == "predicted_cut_in" and obj.track_id in urgent_tracks,)
                    if refine_measurements:
                        trace += (contact.side, contact.intrusion) if contact is not None else (None, None)
                    if forecast_boundary:
                        trace += ((forecast_contact.source, forecast_contact.intrusion, forecast_entry)
                                  if forecast_contact is not None else (None, None, None))
                    traces.writerow(trace)

                legacy_target = max((obj for obj in objects if obj.lane_state is True and obj.track_source == "bytetrack"),
                                    key=lambda obj: obj.risk_score, default=None)
                pipeline.latest_max_risk = legacy_target.risk_score if legacy_target else 0.0
                alerts = []
                if pipeline.legacy_warning_due(timestamp_s) and legacy_target is not None:
                    alerts.append(("legacy", "legacy_risk", legacy_target, Motion(None)))
                lane_candidates = {track_id: reason for track_id, reason in candidates.items()
                                   if reason == "in_lane_ttc"}
                for track_id, reason in ttc_only.update(lane_candidates, timestamp_s):
                    alerts.append(("ttc_only", reason, *tracked[track_id]))
                for track_id, reason in combined.update(candidates, timestamp_s, urgent_tracks):
                    alerts.append(("ttc_and_cut_in", reason, *tracked[track_id]))

                for rule, reason, obj, motion in alerts:
                    counts[rule] += 1
                    is_forecast = reason == "predicted_cut_in" and obj.track_id in forecast_tracks
                    is_urgent = (reason == "predicted_cut_in" and obj.track_id in urgent_tracks and not is_forecast
                                 and combined.streaks[obj.track_id] < CONFIRMATION_FRAMES)
                    if rule == "ttc_and_cut_in":
                        if reason == "predicted_cut_in":
                            counts["predicted_cut_in"] += 1
                        if is_urgent:
                            counts["urgent_cut_in"] += 1
                        if is_forecast:
                            counts["forecast_boundary"] += 1
                        if reason == "boundary_intrusion":
                            counts["boundary_intrusion"] += 1
                        if warning_audio:
                            audio_times.append(timestamp_s)
                    event = (scene, frame_index, round(timestamp_s, 3), rule, reason,
                             obj.track_id, CLASS_INFO[obj.class_id].name, motion.ttc_s,
                             motion.entry_s, obj.distance_m, round(obj.risk_score, 2))
                    if urgent_cut_in or refine_measurements:
                        confirmation = "standard"
                        if is_urgent:
                            confirmation = "urgent_history"
                            if obj.track_id in imminent_tracks:
                                confirmation = "imminent_history"
                        elif is_forecast:
                            confirmation = "boundary_forecast"
                        elif reason == "boundary_intrusion":
                            confirmation = "boundary_contact"
                        event += (confirmation,)
                    events.writerow(event)

                active_tracks = [track_id for track_id in candidates if track_id in combined.active]
                if active_tracks:
                    track_id = min(active_tracks, key=lambda key: tracked[key][1].ttc_s)
                    motion = tracked[track_id][1]
                    label = f"ID {track_id} | TTC {motion.ttc_s:.1f}s"
                    if candidates[track_id] == "predicted_cut_in":
                        label += f" | Seride giris {motion.entry_s:.1f}s"
                    elif candidates[track_id] == "boundary_intrusion":
                        label += " | Serit siniri gecisi"
                    if track_id in urgent_tracks:
                        label = f"Acil | {label}"
                    draw_badge(result, label, (12, 25), (0, 0, 200))
                preview.write(result)

                if frame_index % 300 == 0:
                    print(f"{frame_index} kare işlendi", flush=True)

        if not frame_index:
            raise RuntimeError("Videodan kare okunamadı.")
        elapsed = max(1e-6, time.perf_counter() - started)
        tracked_by_class = track_tally.counts()
        if not getattr(args, "no_summary", False):
            summary_frames = append_summary(
                preview, (width, height), tracked_by_class,
                [("Eski risk kuralı", counts["legacy"]), ("Yalnız TTC", counts["ttc_only"]),
                 ("TTC + şeride giriş", counts["ttc_and_cut_in"])],
                frames=frame_index, fps=fps, scenes=scene,
                subtitle=f"Birleşik kuralda şeride giriş kaynaklı uyarı: {counts['predicted_cut_in']}",
            )
    finally:
        capture.release()
        preview.release()

    if warning_audio:
        _mux_warning_audio(str(out / "preview.mp4"), audio_times, (frame_index + summary_frames) / fps)

    summary = {
        "input": args.input.name, "yolo_weights": args.yolo.name, "frames": frame_index,
        "duration_s": round(timestamp_s + 1.0 / fps, 3), "scenes": scene,
        "scene_start_frames": args.scene_start_frame,
        "confidence": args.conf, "ttc_limit_s": args.ttc_limit, "entry_limit_s": args.entry_limit,
        "source_fps": fps, "processing_fps": round(frame_index / elapsed, 2),
        "tracked_objects": sum(tracked_by_class.values()), "tracked_by_class": tracked_by_class,
        "min_track_frames": MIN_TRACK_FRAMES, "summary_frames": summary_frames,
        **{key: counts[key] for key in ("vehicle_detections", "tracked_vehicle_observations",
                                       "lane_observations", "ttc_estimates", "legacy", "ttc_only",
                                       "ttc_and_cut_in", "predicted_cut_in")},
    }
    if stabilize_lane:
        summary["lane_stabilization"] = {"filter_time_s": LANE_FILTER_TIME_S, "hold_s": LANE_HOLD_TIME_S,
                                         "max_jump_width_fraction": LANE_MAX_JUMP_WIDTH, "sample_rows": LANE_SAMPLE_ROWS}
        summary["lane_observation_sources"] = {source: counts[f"lane_{source}"]
                                               for source in ("filtered", "held", "missing")}
    if complete_lane:
        summary["lane_completion"] = {"sample_rows": LANE_SAMPLE_ROWS, "minimum_fit_span": LANE_FIT_MIN_SPAN,
                                       "residual_width_fraction": LANE_FIT_RESIDUAL,
                                       "max_extrapolation_height_fraction": LANE_FIT_MAX_EXTRAPOLATION,
                                       "width_max_age_s": LANE_WIDTH_MAX_AGE_S}
        summary["lane_observation_sources"] = {source: counts[f"lane_{source}"]
                                               for source in ("raw", "spatial_pair", "spatial_width", "missing")}
    if recover_tracks:
        from adas_track_recovery import MAX_REATTACH_SECONDS, MAX_RECOVERY_SECONDS, MIN_CONFIRMED_FRAMES

        summary["track_recovery"] = {"observed_confidence_floor": pipeline.tracking_confidence,
                                     "max_gap_s": MAX_RECOVERY_SECONDS, "max_reattach_s": MAX_REATTACH_SECONDS,
                                     "confirm_frames": MIN_CONFIRMED_FRAMES}
        track_sources = ("bytetrack", "weak_detection", "optical_flow")
        if refine_measurements:
            track_sources += ("verified_box",)
        summary["track_observation_sources"] = {source: counts[f"track_{source}"] for source in track_sources}
    if urgent_cut_in:
        summary["urgent_cut_in_confirmation"] = {"ttc_limit_s": URGENT_TTC_S, "entry_limit_s": URGENT_ENTRY_S,
                                                  "history_s": URGENT_HISTORY_S, "min_span_s": URGENT_MIN_SPAN_S,
                                                  "min_inward_shift": URGENT_MIN_INWARD_SHIFT,
                                                  "min_height_gain": URGENT_MIN_HEIGHT_GAIN,
                                                  "min_time_margin_s": URGENT_MIN_TIME_MARGIN_S,
                                                  "min_road_coverage": URGENT_MIN_ROAD_COVERAGE}
        summary["urgent_cut_in"] = counts["urgent_cut_in"]
    if refine_measurements:
        summary["measurement_refinement"] = {"ttc_limit_s": boundary_limit_s,
                                             "min_intrusion": BOUNDARY_MIN_INTRUSION,
                                             "min_intrusion_gain": BOUNDARY_MIN_GAIN,
                                             "min_height_gain": BOUNDARY_MIN_HEIGHT_GAIN,
                                             "max_edge_extrapolation": BOUNDARY_MAX_EXTRAPOLATION}
        summary["boundary_intrusion"] = counts["boundary_intrusion"]
    if forecast_boundary:
        summary["boundary_forecast"] = {"history_s": BOUNDARY_FORECAST_WINDOW_S,
                                       "min_span_s": BOUNDARY_FORECAST_MIN_SPAN_S,
                                       "ttc_limit_s": min(args.ttc_limit, BOUNDARY_FORECAST_TTC_S),
                                       "entry_limit_s": min(args.entry_limit, BOUNDARY_FORECAST_MAX_ENTRY_S),
                                       "target_intrusion": BOUNDARY_MIN_INTRUSION}
        summary["forecast_boundary"] = counts["forecast_boundary"]
    if filter_ego_hood:
        summary["ego_hood_filter"] = True
        summary["hood_boxes_rejected"] = pipeline.hood_boxes_rejected
    if imminent_cut_in:
        summary["imminent_cut_in"] = True
    if show_detector_only:
        summary["show_detector_only"] = True
        summary["detector_only_boxes"] = pipeline.detector_only_boxes
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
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
    parser.add_argument("--no-summary", action="store_true", help="Videonun sonuna özet ekranı ekleme")
    lane_method = parser.add_mutually_exclusive_group()
    lane_method.add_argument("--stabilize-lane", action="store_true", help="Şerit sınırlarına kısa süreli zamansal filtre uygula")
    lane_method.add_argument("--complete-lane", action="store_true", help="Eksik şerit ölçümünü görünür çizgi parçalarından tamamla")
    parser.add_argument("--recover-tracks", action="store_true", help="Kısa tespit kopukluklarında mevcut araç izini doğrula")
    parser.add_argument("--urgent-cut-in", action="store_true", help="Doğrulanmış yakın girişte uyarıyı erkene al")
    parser.add_argument("--imminent-cut-in", action="store_true", help="Yakın geçişin son karesinde geçmiş yol desteğini kullan")
    parser.add_argument("--refine-measurements", action="store_true", help="Eksik araç ve şerit sınırı ölçümlerini doğrula")
    parser.add_argument("--forecast-boundary", action="store_true", help="Tek şerit sınırına göre yakın geçişi öngör")
    parser.add_argument("--filter-ego-hood", action="store_true", help="Kamera aracının kaputuna uyan kutuları çıkar")
    parser.add_argument("--show-detector-only", action="store_true", help="İz kimliği çıkmamış desteklenen nesne tespitlerini göster")
    parser.add_argument("--compact-labels", action="store_true", help="Sunum için araç etiketlerini kısalt")
    parser.add_argument("--export-overlay-data", action="store_true", help="Tüm sınıfların iz kutularını objects.csv dosyasına yaz")
    parser.add_argument("--warning-audio", action="store_true", help="Birleşik kuralın uyarılarını videoya bip olarak ekle")
    args = parser.parse_args()
    if args.refine_measurements and not args.recover_tracks:
        parser.error("--refine-measurements için --recover-tracks gereklidir.")
    if args.imminent_cut_in and not args.urgent_cut_in:
        parser.error("--imminent-cut-in için --urgent-cut-in gereklidir.")
    if args.forecast_boundary and not args.refine_measurements:
        parser.error("--forecast-boundary için --refine-measurements gereklidir.")
    if not 0 < args.conf <= 1 or not 0 < args.ttc_limit or not 0 < args.entry_limit:
        parser.error("Güven eşiği ve süre eşikleri pozitif olmalı.")
    if any(frame < 2 for frame in args.scene_start_frame) or (args.max_frames is not None and args.max_frames < 1):
        parser.error("Kesim kareleri 2'den, kare limiti 1'den başlamalı.")
    return args


if __name__ == "__main__":
    print(json.dumps(run_experiment(parse_args()), indent=2))
