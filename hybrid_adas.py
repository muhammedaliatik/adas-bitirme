"""Hibrit ADAS video pipeline.

YOLOPv2 şerit/sürüş alanı segmentasyonu ile YOLO11 nesne tespitini
aynı video karesinde birleştirir. Colab'a özel kod içermez; yerel ortamda
tekrar üretilebilir bir çalıştırma noktası sağlar.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import time
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from adas_video_summary import MIN_TRACK_FRAMES, TrackTally, append_summary

try:
    import winsound
except ImportError:  # Windows dışındaki ortamlarda ses özelliği devre dışı kalır.
    winsound = None


@dataclass(frozen=True)
class ClassInfo:
    name: str
    real_height_m: float
    color_bgr: Tuple[int, int, int]


@dataclass
class TrackState:
    distance_m: float
    timestamp_s: float
    approach_speed_mps: float = 0.0


@dataclass(frozen=True)
class Detection:
    class_id: int
    track_id: int | None
    box_xyxy: tuple[float, float, float, float]
    confidence: float
    source: str = "bytetrack"


@dataclass(frozen=True)
class FrameObject:
    class_id: int
    track_id: int | None
    box_xyxy: tuple[float, float, float, float]
    lane_state: bool | None
    distance_m: float
    risk_score: float
    track_source: str = "bytetrack"
    detection_confidence: float | None = None


# Monoküler mesafe hesabında kullanılan yaklaşık nesne yükseklikleri.
# Bu değerler kamera kalibrasyonu yapılana kadar başlangıç varsayımlarıdır.


CLASS_INFO: Dict[int, ClassInfo] = {
    0: ClassInfo("Yaya", 1.70, (0, 230, 255)),
    1: ClassInfo("Bisiklet", 1.20, (0, 255, 128)),
    2: ClassInfo("Araba", 1.50, (0, 0, 255)),
    3: ClassInfo("Motosiklet", 1.30, (203, 108, 240)),
    5: ClassInfo("Otobus", 3.20, (0, 165, 255)),
    7: ClassInfo("Kamyon", 3.50, (255, 200, 0)),
    9: ClassInfo("Trafik Isigi", 0.85, (180, 0, 180)),
    11: ClassInfo("Dur Levhasi", 0.80, (255, 100, 100)),
}

# Risk hesabına yalnızca hareketli/çarpışma açısından anlamlı sınıflar dahil
# edilir. Değerler güvenlik önceliğini temsil eden ağırlıklardır; fiziksel bir
# çarpışma olasılığı olarak yorumlanmamalıdır.
RISK_CLASS_WEIGHT: Dict[int, float] = {
    0: 1.25,  # yaya
    1: 1.10,  # bisiklet
    2: 1.00,  # araba
    3: 1.05,  # motosiklet
    5: 1.10,  # otobüs
    7: 1.10,  # kamyon
}

DETECTOR_CLASS_IDS = {
    "person": 0, "bicycle": 1, "car": 2, "motorcycle": 3, "motor": 3,
    "bus": 5, "truck": 7, "traffic light": 9, "stop sign": 11,
}


def is_ego_hood_box(box: tuple[float, float, float, float], width: int, height: int) -> bool:
    """Recognize a wide, shallow box covering the camera vehicle's foreground."""
    left, top, right, bottom = box
    box_width, box_height = right - left, bottom - top
    return (box_width >= 0.78 * width and top >= 0.72 * height and bottom >= 0.95 * height
            and 0 < box_height <= box_width / 3.2)


def distance_color(distance_m: float) -> Tuple[int, int, int]:
    if distance_m < 15.0:
        return (0, 0, 255)
    if distance_m <= 30.0:
        return (0, 140, 255)
    return (0, 230, 70)


def focal_length_from_fov(frame_height: int, vertical_fov_deg: float) -> float:
    """Dikey görüş açısından piksel cinsinden yaklaşık odak uzaklığını üretir.

    Pinhole kamera modelinde f = (H/2) / tan(FOV/2) bağıntısı kullanılır.
    Gerçek kamera iç parametreleri bilinmediği için bu değer yaklaşık mesafe
    tahmini amacıyla kullanılır.
    """
    if frame_height <= 0:
        raise ValueError("Kare yüksekliği pozitif olmalıdır.")
    if not 1.0 < vertical_fov_deg < 179.0:
        raise ValueError("Dikey görüş açısı 1 ile 179 derece arasında olmalıdır.")
    return (frame_height / 2.0) / np.tan(np.radians(vertical_fov_deg) / 2.0)


def estimate_distance_m(real_height_m: float, pixel_height: int,
                        focal_length_px: float) -> float:
    """Pinhole modeline göre nesnenin yaklaşık mesafesini metre cinsinden hesaplar."""
    if real_height_m <= 0 or focal_length_px <= 0:
        raise ValueError("Nesne yüksekliği ve odak uzaklığı pozitif olmalıdır.")
    return (real_height_m * focal_length_px) / max(1, pixel_height)


def collision_risk_score(class_id: int, distance_m: float,
                         approach_speed_mps: float,
                         outside_driving_area: bool = False) -> float:
    """Mesafe, yaklaşma hızı ve sınıfa göre açıklanabilir bir risk skoru üretir.

    Sürüş alanı bilgisi yalnızca ek bir güvenlik bileşenidir; kesin şerit
    ihlali veya çarpışma olasılığı olarak yorumlanmamalıdır.
    """
    class_weight = RISK_CLASS_WEIGHT.get(class_id)
    if class_weight is None:
        return 0.0

    # Çok yakın mesafede skorun hız tahminindeki küçük hatalar nedeniyle
    # düşük kalmaması için 5 m ve altını doğrudan kritik mesafe kabul ediyoruz.
    if distance_m <= 5.0:
        distance_component = 1.0
    else:
        distance_component = np.clip((25.0 - distance_m) / 20.0, 0.0, 1.0)
    speed_component = np.clip(max(0.0, approach_speed_mps) / 12.0, 0.0, 1.0)
    area_component = 1.0 if outside_driving_area else 0.0
    score = 100.0 * (
        0.70 * distance_component
        + 0.20 * speed_component
        + 0.10 * area_component
    )
    return float(np.clip(score * class_weight, 0.0, 100.0))


def risk_level(score: float) -> str:
    if score >= 60.0:
        return "YUKSEK"
    if score >= 30.0:
        return "ORTA"
    return "DUSUK"


def draw_badge(frame: np.ndarray, text: str, origin: Tuple[int, int],
               color: Tuple[int, int, int]) -> None:
    x, y = origin
    font = cv2.FONT_HERSHEY_DUPLEX
    scale, thickness, pad = 0.48, 1, 4
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x1, y1 = max(0, x - pad), max(0, y - th - pad)
    x2, y2 = min(frame.shape[1], x + tw + pad), min(frame.shape[0], y + baseline + pad)
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, cv2.FILLED)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.putText(frame, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


class HybridADAS:
    def __init__(self, yolopv2_path: str, yolo_path: str,
                 confidence: float = 0.35, device: str | None = None,
                 vertical_fov_deg: float = 70.0,
                 tracker_config: str = "bytetrack.yaml",
                 audio_warning: bool = True,
                 *, record_warnings: bool | None = None, recover_tracks: bool = False,
                 refine_measurements: bool = False, filter_ego_hood: bool = False,
                 show_detector_only: bool = False, compact_labels: bool = False):
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.yolopv2 = self._load_yolopv2(yolopv2_path)
        self.yolo11 = YOLO(yolo_path)
        self.confidence = confidence
        self.tracking_confidence = confidence
        self.track_recovery = None
        self.refine_measurements = refine_measurements
        self.filter_ego_hood = filter_ego_hood
        self.show_detector_only = show_detector_only
        self.compact_labels = compact_labels
        self.hood_boxes_rejected = 0
        self.detector_only_boxes = 0
        self.weak_detections: list[Detection] = []
        self.unclassified_boxes: list[Detection] = []
        self.current_detection_boxes: list[Detection] = []
        if filter_ego_hood:
            self.yolo11.add_callback("on_predict_postprocess_end", self._exclude_hood_predictions)
        if recover_tracks:
            from adas_track_recovery import MIN_RECOVERY_CONFIDENCE, VehicleTrackRecovery

            self.track_recovery = VehicleTrackRecovery(refine_measurements=refine_measurements)
            self.tracking_confidence = min(confidence, MIN_RECOVERY_CONFIDENCE)
            if self.tracking_confidence < confidence or refine_measurements:
                self.yolo11.add_callback("on_predict_postprocess_end", self._collect_weak_detections)
        if show_detector_only:
            self.yolo11.add_callback("on_predict_postprocess_end", self._save_current_boxes)
        self.vertical_fov_deg = vertical_fov_deg
        self.tracker_config = tracker_config
        # Ultralytics/ByteTrack'in ham ID'leri video içinde yüksek sayılara
        # ulaşabilir. Kullanıcıya göstermek için 1'den başlayan yerel ID'ler
        # tutuyoruz; eşleştirme yapılırken ham ID kullanılmaya devam eder.
        self.display_id_map: Dict[int, int] = {}
        self.next_display_id = 1
        self.track_states: Dict[int, TrackState] = {}
        self.latest_driving_mask: np.ndarray | None = None
        self.latest_lane_mask: np.ndarray | None = None
        self.latest_max_risk = 0.0
        self.latest_objects: list[FrameObject] = []
        self.high_risk_frames = 0
        self.last_warning_timestamp = -1e9
        self.warning_events: list[float] = []
        self.audio_warning = audio_warning
        self.record_warnings = audio_warning if record_warnings is None else record_warnings

    @staticmethod
    def _play_warning_sound() -> None:
        if winsound is None:
            return
        try:
            winsound.Beep(1200, 110)
            time.sleep(0.08)
            winsound.Beep(1200, 110)
        except RuntimeError:
            # Bazı Windows oturumlarında canlı ses aygıtı yoktur. Video sesi ayrı yazılır.
            return

    def legacy_warning_due(self, timestamp_s: float) -> bool:
        if self.latest_max_risk >= 70.0:
            self.high_risk_frames += 1
        else:
            self.high_risk_frames = 0

        # Risk devam ederse 1,5 saniyede bir hatırlatma uyarısı üret.
        if (self.high_risk_frames >= 3
                and timestamp_s - self.last_warning_timestamp >= 1.5):
            self.last_warning_timestamp = timestamp_s
            return True
        return False

    def _maybe_audio_warning(self, timestamp_s: float) -> None:
        if self.record_warnings and self.legacy_warning_due(timestamp_s):
            self.warning_events.append(timestamp_s)
            if self.audio_warning and winsound is not None:
                threading.Thread(target=self._play_warning_sound, daemon=True).start()

    def reset_tracking(self) -> None:
        for tracker in getattr(self.yolo11.predictor, "trackers", ()):
            tracker.reset()
        self.track_states.clear()
        self.display_id_map.clear()
        self.next_display_id = 1
        self.high_risk_frames = 0
        self.last_warning_timestamp = -float("inf")
        if self.track_recovery is not None:
            self.track_recovery.reset()

    def _load_yolopv2(self, path: str):
        model_path = Path(path)
        if not model_path.exists():
            raise FileNotFoundError(f"YOLOPv2 ağırlığı bulunamadı: {model_path}")
        model = torch.jit.load(str(model_path), map_location=self.device).to(self.device)
        if self.device != "cpu":
            model.half()
        model.eval()
        return model

    def lane_masks(self, frame: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
        height, width = frame.shape[:2]
        image = cv2.resize(frame, (640, 640))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(self.device)
        tensor = tensor.half() if self.device != "cpu" else tensor.float()
        tensor /= 255.0

        with torch.inference_mode():
            outputs = self.yolopv2(tensor)

        if not isinstance(outputs, (tuple, list)) or len(outputs) < 3:
            return None, None

        _, driving_area, lane_line = outputs[:3]
        lane_mask = torch.round(lane_line).squeeze().byte().cpu().numpy()
        lane_mask = cv2.resize(lane_mask, (width, height), interpolation=cv2.INTER_NEAREST)

        # YOLOPv2 sürüş alanı çıktısı çoğunlukla [batch, classes, h, w] biçimindedir.
        driving_tensor = driving_area[0] if isinstance(driving_area, (tuple, list)) else driving_area
        if driving_tensor.ndim == 4 and driving_tensor.shape[1] > 1:
            driving_tensor = driving_tensor[0, 1]
        elif driving_tensor.ndim == 3 and driving_tensor.shape[0] > 1:
            driving_tensor = driving_tensor[1]
        else:
            driving_tensor = driving_tensor.squeeze()
        driving_mask = torch.round(driving_tensor).byte().cpu().numpy()
        driving_mask = cv2.resize(driving_mask, (width, height), interpolation=cv2.INTER_NEAREST)
        return driving_mask == 1, lane_mask == 1

    def _lane_overlay(self, frame: np.ndarray) -> np.ndarray:
        self.latest_driving_mask, self.latest_lane_mask = self.lane_masks(frame)
        result = frame.copy()
        if self.latest_driving_mask is not None and self.latest_lane_mask is not None:
            road, lane = self.latest_driving_mask, self.latest_lane_mask
            result[road] = (result[road] * 0.70 + np.array([40, 200, 80]) * 0.30).astype(np.uint8)
            result[lane] = (0, 255, 255)
        return result

    def ego_lane_bounds(self, bottom_y: int) -> tuple[int, int] | None:
        """Verilen görüntü satırına yakın tahmini sol ve sağ sınırı döndürür."""
        mask = self.latest_lane_mask
        if mask is None:
            return None
        height, width = mask.shape[:2]
        y = int(np.clip(bottom_y, 0, height - 1))
        band = max(8, int(height * 0.018))
        y1, y2 = max(0, y - band), min(height, y + band + 1)
        xs = np.where(mask[y1:y2].any(axis=0))[0]
        center = width / 2.0
        left = xs[xs < center]
        right = xs[xs > center]
        if left.size == 0 or right.size == 0:
            return None

        left_boundary = int(left.max())
        right_boundary = int(right.min())
        if right_boundary - left_boundary < int(width * 0.08):
            return None
        return left_boundary, right_boundary

    def _is_in_ego_lane(self, x_center: int, bottom_y: int) -> bool | None:
        bounds = self.ego_lane_bounds(bottom_y)
        if bounds is None:
            return None
        return bounds[0] <= x_center <= bounds[1]

    def _collect_weak_detections(self, predictor) -> None:
        """Save weak vehicle boxes before ByteTrack receives the original high cutoff."""
        from adas_track_recovery import ROAD_VEHICLES

        for index, result in enumerate(predictor.results):
            boxes = result.boxes.data
            if self.refine_measurements:
                boxes = self._refine_vehicle_boxes(predictor, result)
                result = result.new()
                result.update(boxes=boxes)
            strong = result.boxes.conf > self.confidence
            pool = boxes if self.refine_measurements else boxes[~strong]
            for x1, y1, x2, y2, confidence, detector_class in pool.tolist():
                name = result.names[int(detector_class)].strip().lower()
                class_id = DETECTOR_CLASS_IDS.get(name)
                if class_id in ROAD_VEHICLES:
                    self.weak_detections.append(Detection(class_id, None, (x1, y1, x2, y2), confidence))
                elif self.refine_measurements and name == "train":
                    # Recovery can use the box geometry after a unique flow match to a road vehicle.
                    self.unclassified_boxes.append(Detection(-1, None, (x1, y1, x2, y2), confidence))
            predictor.results[index] = result[strong]

    def _without_hood_boxes(self, result):
        from adas_track_recovery import ROAD_VEHICLES

        height, width = result.orig_shape
        rejected = [DETECTOR_CLASS_IDS.get(result.names[int(row[5])].strip().lower()) in ROAD_VEHICLES
                    and is_ego_hood_box(tuple(row[:4]), width, height) for row in result.boxes.data.tolist()]
        if not any(rejected):
            return result
        self.hood_boxes_rejected += sum(rejected)
        keep = torch.tensor(rejected, device=result.boxes.data.device, dtype=torch.bool).logical_not()
        return result[keep]

    def _exclude_hood_predictions(self, predictor) -> None:
        predictor.results = [self._without_hood_boxes(result) for result in predictor.results]

    def _save_current_boxes(self, predictor) -> None:
        for result in predictor.results:
            for x1, y1, x2, y2, confidence, detector_class in result.boxes.data.tolist():
                class_id = DETECTOR_CLASS_IDS.get(result.names[int(detector_class)].strip().lower())
                if class_id is not None and confidence > self.confidence:
                    self.current_detection_boxes.append(
                        Detection(class_id, None, (x1, y1, x2, y2), confidence, "detector_only"))

    def _refine_vehicle_boxes(self, predictor, result) -> torch.Tensor:
        from adas_track_recovery import ROAD_VEHICLES, boxes_to_refine, iou

        boxes = result.boxes.data

        def road_box(row):
            return DETECTOR_CLASS_IDS.get(result.names[int(row[5])].strip().lower()) in ROAD_VEHICLES

        strong = [tuple(row[:4]) for row in boxes.tolist() if row[4] > self.confidence and road_box(row)]
        missing = boxes_to_refine(self.track_recovery.tracks.values(), strong, self.tracking_time_s)
        if not missing:
            return boxes
        filtered = cv2.GaussianBlur(result.orig_img, (3, 3), 0)
        batch = predictor.preprocess([filtered])
        alternate = predictor.postprocess(predictor.inference(batch), batch, [filtered])[0]
        if self.filter_ego_hood:
            alternate = self._without_hood_boxes(alternate)
        alternate = alternate.boxes.data
        supplements = []
        for index, row in enumerate(alternate.tolist()):
            box = tuple(row[:4])
            if row[4] <= self.confidence or not road_box(row):
                continue
            if any(iou(box, other) >= 0.50 for other in strong):
                continue
            if sum(iou(box, old) >= 0.35 for old in missing) == 1:
                supplements.append(index)
                strong.append(box)
        return torch.cat((boxes, alternate[supplements])) if supplements else boxes

    def _tracked_detections(self, frame: np.ndarray, timestamp_s: float) -> list[Detection]:
        self.weak_detections.clear()
        self.unclassified_boxes.clear()
        self.current_detection_boxes.clear()
        self.tracking_time_s = timestamp_s
        results = self.yolo11.track(
            frame,
            conf=self.tracking_confidence,
            device=0 if self.device.startswith("cuda") else "cpu",
            tracker=self.tracker_config,
            persist=True,
            verbose=False,
        )
        detections = []
        new_ids = {}
        if results:
            names = results[0].names
            for box in results[0].boxes:
                detector_class_id = int(box.cls[0].item())
                class_id = DETECTOR_CLASS_IDS.get(names[detector_class_id].strip().lower())
                if class_id is None:
                    continue
                track_id = None
                source = "bytetrack"
                if box.id is not None:
                    raw_track_id = int(box.id[0].item())
                    if raw_track_id not in self.display_id_map:
                        self.display_id_map[raw_track_id] = self.next_display_id
                        new_ids[self.next_display_id] = raw_track_id
                        self.next_display_id += 1
                    track_id = self.display_id_map[raw_track_id]
                elif self.show_detector_only:
                    source = "detector_only"
                detections.append(Detection(class_id, track_id, tuple(box.xyxy[0].tolist()), float(box.conf[0]), source))

        if self.track_recovery is not None:
            detections, aliases = self.track_recovery.update(frame, timestamp_s, detections,
                                                             self.weak_detections, set(new_ids), self.unclassified_boxes)
            for new_id, old_id in aliases.items():
                for raw_id, display_id in list(self.display_id_map.items()):
                    if display_id == old_id:
                        del self.display_id_map[raw_id]
                self.display_id_map[new_ids[new_id]] = old_id
            if self.filter_ego_hood:
                height, width = frame.shape[:2]
                kept = []
                for item in detections:
                    if item.source != "bytetrack" and is_ego_hood_box(item.box_xyxy, width, height):
                        self.hood_boxes_rejected += 1
                        self.track_recovery.tracks.pop(item.track_id, None)
                    else:
                        kept.append(item)
                detections = kept
        if self.show_detector_only:
            from adas_track_recovery import ROAD_VEHICLES
            from adas_video_evaluation import iou

            for item in sorted(self.current_detection_boxes, key=lambda detection: detection.confidence, reverse=True):
                if any((item.class_id == existing.class_id and iou(item.box_xyxy, existing.box_xyxy) >= 0.50)
                       or (item.class_id in ROAD_VEHICLES and existing.class_id in ROAD_VEHICLES
                           and iou(item.box_xyxy, existing.box_xyxy) >= 0.75) for existing in detections):
                    continue
                detections.append(item)
            self.detector_only_boxes += sum(item.source == "detector_only" for item in detections)
        return detections

    def _draw_objects(self, frame: np.ndarray, focal_length_px: float,
                      timestamp_s: float, *, detection_frame: np.ndarray | None = None) -> int:
        self.latest_max_risk = 0.0
        self.latest_objects.clear()
        detections = self._tracked_detections(frame if detection_frame is None else detection_frame, timestamp_s)
        for detection in detections:
            class_id, track_id, xyxy = detection.class_id, detection.track_id, detection.box_xyxy
            info = CLASS_INFO[class_id]
            x1, y1, x2, y2 = map(int, xyxy)
            pixel_height = max(1, y2 - y1)
            distance_m = round(
                estimate_distance_m(info.real_height_m, pixel_height, focal_length_px), 1
            )
            risk_color = distance_color(distance_m)

            approach_speed_mps = None
            if track_id is not None and detection.source == "bytetrack":
                previous = self.track_states.get(track_id)
                if previous is not None:
                    delta_t = timestamp_s - previous.timestamp_s
                    if delta_t > 1e-6:
                        # Pozitif değer nesnenin kameraya yaklaştığını gösterir.
                        raw_speed = (previous.distance_m - distance_m) / delta_t
                        # Tek karelik sıçramaların etiketi bozmasını azaltmak için
                        # önceki hız ile basit üstel yumuşatma uygulanır.
                        approach_speed_mps = (
                            0.65 * previous.approach_speed_mps + 0.35 * raw_speed
                        )
                if approach_speed_mps is None:
                    approach_speed_mps = 0.0
                self.track_states[track_id] = TrackState(
                    distance_m, timestamp_s, approach_speed_mps
                )

            id_text = f"ID:{track_id}" if track_id is not None else "ID:-"
            score = (collision_risk_score(class_id, distance_m, approach_speed_mps or 0.0)
                     if detection.source == "bytetrack" else 0.0)
            ego_lane_state = self._is_in_ego_lane(
                int((x1 + x2) / 2), int(y2 - 2)
            )
            self.latest_objects.append(FrameObject(
                class_id, track_id, xyxy, ego_lane_state, distance_m, score,
                detection.source, detection.confidence if detection.source != "optical_flow" else None,
            ))
            if detection.source != "bytetrack":
                color = (190, 135, 40)
                label = "Akis izi" if detection.source == "optical_flow" else "Destekli tespit"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                text = "Arac | Tespit" if detection.source == "detector_only" else f"{info.name} {id_text} | {label}"
                if self.compact_labels:
                    text = info.name if track_id is None else f"{info.name} #{track_id}"
                draw_badge(frame, text, (x1 + 3, max(18, y1 - 6)), color)
                continue
            cv2.rectangle(frame, (x1, y1), (x2, y2), risk_color, 2)
            # Sesli uyarı yalnızca hareketli ve ego şerit sınırları içinde
            # olduğu doğrulanabilen nesnelerden üretilecek.
            if class_id in RISK_CLASS_WEIGHT and ego_lane_state is True:
                self.latest_max_risk = max(self.latest_max_risk, score)
            level = risk_level(score)
            risk_badge_color = (
                (0, 0, 220) if level == "YUKSEK" else
                (0, 140, 255) if level == "ORTA" else
                (0, 170, 70)
            )
            # Tek satırlık ve kısa etiket: kutuların birbirine girmesini azaltır.
            label = f"{info.name} {id_text} | {distance_m:.1f}m | R:{score:.0f}"
            if self.compact_labels:
                label = info.name if track_id is None else f"{info.name} #{track_id}"
            draw_badge(frame, label, (x1 + 3, max(18, y1 - 6)), risk_badge_color)
        return len(detections)

    def process_frame(self, frame: np.ndarray,
                      timestamp_s: float = 0.0, *, detect_on_raw: bool = False) -> Tuple[np.ndarray, int]:
        height = frame.shape[0]
        focal_length_px = focal_length_from_fov(height, self.vertical_fov_deg)
        result = self._lane_overlay(frame)
        count = self._draw_objects(
            result, focal_length_px, timestamp_s,
            detection_frame=frame if detect_on_raw else None,
        )
        self._maybe_audio_warning(timestamp_s)
        return result, count


def _create_warning_wav(path: Path, events: list[float], duration_s: float) -> None:
    sample_rate = 44100
    total_samples = max(1, int(math.ceil(duration_s * sample_rate)))
    audio = np.zeros(total_samples, dtype=np.float32)
    beep_length = int(0.11 * sample_rate)
    pause = int(0.08 * sample_rate)
    frequency = 1200.0
    tone = 0.22 * np.sin(2.0 * np.pi * frequency * np.arange(beep_length) / sample_rate)

    for event_s in events:
        start = max(0, int(event_s * sample_rate))
        for offset in (0, beep_length + pause):
            end = min(total_samples, start + offset + beep_length)
            if end > start + offset:
                audio[start + offset:end] += tone[:end - (start + offset)]

    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())


def _mux_warning_audio(video_path: str, events: list[float], duration_s: float) -> None:
    """Bip seslerini MP4'e ses kanalı olarak ekler; ffmpeg yoksa videoyu korur."""
    if not events:
        return
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print("Uyarı: ffmpeg bulunamadı; bip sesi MP4'e eklenemedi.")
        return

    video_file = Path(video_path)
    wav_file = video_file.with_suffix(".warning.wav")
    muxed_file = video_file.with_name(video_file.stem + "_audio.mp4")
    _create_warning_wav(wav_file, events, duration_s)
    try:
        subprocess.run(
            [ffmpeg, "-y", "-i", str(video_file), "-i", str(wav_file),
             "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
             "-c:a", "aac", str(muxed_file)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
        )
        muxed_file.replace(video_file)
        print(f"Ses eklendi: {video_file}")
    except (OSError, subprocess.CalledProcessError):
        print("Uyarı: Ses kanalı oluşturulamadı; görüntü videosu korundu.")
        if muxed_file.exists():
            muxed_file.unlink()
    finally:
        if wav_file.exists():
            wav_file.unlink()


def process_video(input_path: str, output_path: str, yolopv2_path: str,
                  yolo_path: str, confidence: float, max_frames: int | None,
                  vertical_fov_deg: float,
                  tracker_config: str, audio_warning: bool, *,
                  scene_start_frames: tuple[int, ...] = (), show_summary: bool = True,
                  filter_ego_hood: bool = False, show_detector_only: bool = False,
                  compact_labels: bool = False) -> None:
    input_file = Path(input_path)
    output_file = Path(output_path)
    if not input_file.exists():
        raise FileNotFoundError(f"Giriş videosu bulunamadı: {input_file}")
    if input_file.resolve() == output_file.resolve():
        raise ValueError("Giriş videosu ile çıkış dosyası aynı olamaz.")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(input_file))
    if not capture.isOpened():
        raise RuntimeError(f"Video açılamadı: {input_file}")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames is not None:
        total = min(total, max_frames)

    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Çıkış videosu oluşturulamadı: {output_path}")

    frame_index = 0
    detections = 0
    metric_rows = []
    scene = 1
    reset_frames = set(scene_start_frames)
    track_tally = TrackTally()
    summary_frames = 0

    try:
        pipeline = HybridADAS(yolopv2_path, yolo_path, confidence,
                              vertical_fov_deg=vertical_fov_deg,
                              tracker_config=tracker_config,
                              audio_warning=audio_warning, record_warnings=True, filter_ego_hood=filter_ego_hood,
                              show_detector_only=show_detector_only, compact_labels=compact_labels)
        started = time.perf_counter()
        while max_frames is None or frame_index < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index + 1 in reset_frames:
                scene += 1
                pipeline.reset_tracking()
            warning_count_before = len(pipeline.warning_events)
            result, count = pipeline.process_frame(frame, frame_index / fps)
            track_tally.observe(scene, pipeline.latest_objects)
            writer.write(result)
            detections += count
            frame_index += 1
            metric_rows.append({
                "frame": frame_index,
                "timestamp_s": round(frame_index / fps, 3),
                "detections": count,
                "max_risk": round(pipeline.latest_max_risk, 1),
                "warning_event": int(
                    len(pipeline.warning_events) > warning_count_before
                ),
            })

            if frame_index % 30 == 0:
                elapsed = max(1e-6, time.perf_counter() - started)
                print(f"[{frame_index}/{total}] {frame_index / elapsed:.1f} FPS")

        if not frame_index:
            raise RuntimeError("Videodan kare okunamadı.")
        elapsed = max(1e-6, time.perf_counter() - started)
        tracked_by_class = track_tally.counts()
        tracked_objects = sum(tracked_by_class.values())
        warning_count = len(pipeline.warning_events)
        if show_summary:
            summary_frames = append_summary(
                writer, (width, height), tracked_by_class,
                [("Takip edilen nesne", tracked_objects), ("Risk uyarısı", warning_count),
                 ("Kare bazlı tespit", detections)],
                frames=frame_index, fps=fps, scenes=scene, subtitle="Uyarılar mevcut risk puanı kuralına aittir.",
            )
    finally:
        capture.release()
        writer.release()

    if audio_warning:
        print(f"Ses uyarısı olayı: {warning_count}")
        _mux_warning_audio(output_path, pipeline.warning_events, (frame_index + summary_frames) / fps)
    metrics_path = output_file.with_name(output_file.stem + "_metrics.csv")
    with metrics_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer_csv = csv.DictWriter(csv_file, fieldnames=metric_rows[0].keys()) if metric_rows else None
        if writer_csv is not None:
            writer_csv.writeheader()
            writer_csv.writerows(metric_rows)
    summary_path = output_file.with_name(output_file.stem + "_summary.json")
    summary = {
        "input": input_file.name, "frames": frame_index, "duration_s": round(frame_index / fps, 3),
        "source_fps": fps, "processing_fps": round(frame_index / elapsed, 2),
        "scenes": scene, "detections": detections, "warning_events": warning_count,
        "tracked_objects": tracked_objects, "tracked_by_class": tracked_by_class,
        "min_track_frames": MIN_TRACK_FRAMES, "summary_frames": summary_frames,
    }
    if filter_ego_hood:
        summary["hood_boxes_rejected"] = pipeline.hood_boxes_rejected
    if show_detector_only:
        summary["detector_only_boxes"] = pipeline.detector_only_boxes
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Metrik günlüğü: {metrics_path}")
    print(f"Sürüş özeti: {summary_path}")
    print(f"Tamamlandı: {output_path}")
    print(f"Kare: {frame_index} | Ortalama FPS: {frame_index / elapsed:.1f} | Tespit: {detections}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLOPv2 + YOLO11 hibrit ADAS pipeline")
    parser.add_argument("--input", default="test.mp4", help="Giriş videosu")
    parser.add_argument("--output", default="test_hibrit.mp4", help="Çıkış videosu")
    parser.add_argument("--yolopv2", default="yolopv2.pt", help="YOLOPv2 TorchScript ağırlığı")
    parser.add_argument("--yolo", default="yolo11s.pt", help="YOLO11 ağırlığı")
    parser.add_argument("--conf", type=float, default=0.35, help="Nesne güven eşiği")
    parser.add_argument(
        "--vertical-fov", type=float, default=70.0,
        help="Kameranın yaklaşık dikey görüş açısı (derece)",
    )
    parser.add_argument(
        "--tracker", default="bytetrack.yaml",
        help="Ultralytics takip yapılandırması (varsayılan: bytetrack.yaml)",
    )
    parser.add_argument(
        "--no-audio", action="store_true",
        help="Sesli risk uyarısını devre dışı bırak",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="İsteğe bağlı kare limiti")
    parser.add_argument("--scene-start-frame", type=int, nargs="*", default=[], help="Kurgu kesimleri, ilk kare 1")
    parser.add_argument("--no-summary", action="store_true", help="Videonun sonuna özet ekranı ekleme")
    parser.add_argument("--filter-ego-hood", action="store_true", help="Kamera aracının kaputuna uyan kutuları çıkar")
    parser.add_argument("--show-detector-only", action="store_true", help="İz kimliği çıkmamış desteklenen nesne tespitlerini göster")
    parser.add_argument("--compact-labels", action="store_true", help="Sunum için araç etiketlerini kısalt")
    args = parser.parse_args()
    if any(frame < 2 for frame in args.scene_start_frame) or (args.max_frames is not None and args.max_frames < 1):
        parser.error("Kesim kareleri 2'den, kare limiti 1'den başlamalı.")
    return args


if __name__ == "__main__":
    args = parse_args()
    process_video(
        args.input, args.output, args.yolopv2, args.yolo,
        args.conf, args.max_frames, args.vertical_fov, args.tracker,
        not args.no_audio, scene_start_frames=tuple(args.scene_start_frame), show_summary=not args.no_summary,
        filter_ego_hood=args.filter_ego_hood,
        show_detector_only=args.show_detector_only,
        compact_labels=args.compact_labels,
    )
