"""Hibrit ADAS video pipeline.

YOLOPv2 şerit/sürüş alanı segmentasyonu ile YOLO11 nesne tespitini
aynı video karesinde birleştirir. Colab'a özel kod içermez; yerel ortamda
tekrar üretilebilir bir çalıştırma noktası sağlar.
"""

from __future__ import annotations

import argparse
import csv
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
class FrameObject:
    class_id: int
    track_id: int | None
    box_xyxy: tuple[float, float, float, float]
    lane_state: bool | None
    distance_m: float
    risk_score: float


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
                 audio_warning: bool = True):
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.yolopv2 = self._load_yolopv2(yolopv2_path)
        self.yolo11 = YOLO(yolo_path)
        self.confidence = confidence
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
        self.audio_warning = audio_warning and winsound is not None

    @staticmethod
    def _play_warning_sound() -> None:
        if winsound is None:
            return
        winsound.Beep(1200, 110)
        time.sleep(0.08)
        winsound.Beep(1200, 110)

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
        if self.audio_warning and self.legacy_warning_due(timestamp_s):
            self.warning_events.append(timestamp_s)
            threading.Thread(target=self._play_warning_sound, daemon=True).start()

    def _load_yolopv2(self, path: str):
        model_path = Path(path)
        if not model_path.exists():
            raise FileNotFoundError(f"YOLOPv2 ağırlığı bulunamadı: {model_path}")
        model = torch.jit.load(str(model_path), map_location=self.device).to(self.device)
        if self.device != "cpu":
            model.half()
        model.eval()
        return model

    def _lane_overlay(self, frame: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        image = cv2.resize(frame, (640, 640))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(self.device)
        tensor = tensor.half() if self.device != "cpu" else tensor.float()
        tensor /= 255.0

        with torch.inference_mode():
            outputs = self.yolopv2(tensor)

        if not isinstance(outputs, (tuple, list)) or len(outputs) < 3:
            self.latest_driving_mask = None
            self.latest_lane_mask = None
            return frame.copy()

        _, driving_area, lane_line = outputs[:3]
        lane_mask = torch.round(lane_line).squeeze().byte().cpu().numpy()
        lane_mask = cv2.resize(lane_mask, (width, height), interpolation=cv2.INTER_NEAREST)
        self.latest_lane_mask = lane_mask == 1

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
        self.latest_driving_mask = driving_mask == 1

        result = frame.copy()
        road = driving_mask == 1
        lane = lane_mask == 1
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

    def _draw_objects(self, frame: np.ndarray, focal_length_px: float,
                      timestamp_s: float, *, detection_frame: np.ndarray | None = None) -> int:
        self.latest_max_risk = 0.0
        self.latest_objects.clear()
        # Ultralytics'in ByteTrack uygulaması kareler arasında nesne kimliklerini
        # korur. Bu kimlikler ileride göreli hız ve TTC hesabının temelidir.
        results = self.yolo11.track(
            frame if detection_frame is None else detection_frame,
            conf=self.confidence,
            device=0 if self.device.startswith("cuda") else "cpu",
            tracker=self.tracker_config,
            persist=True,
            verbose=False,
        )
        count = 0
        if not results:
            return count

        names = results[0].names
        for box in results[0].boxes:
            detector_class_id = int(box.cls[0].item())
            class_id = DETECTOR_CLASS_IDS.get(names[detector_class_id].strip().lower())
            if class_id is None:
                continue
            info = CLASS_INFO[class_id]

            xyxy = tuple(box.xyxy[0].tolist())
            x1, y1, x2, y2 = map(int, xyxy)
            pixel_height = max(1, y2 - y1)
            distance_m = round(
                estimate_distance_m(info.real_height_m, pixel_height, focal_length_px), 1
            )
            risk_color = distance_color(distance_m)

            track_id = None
            approach_speed_mps = None
            if box.id is not None:
                raw_track_id = int(box.id[0].item())
                if raw_track_id not in self.display_id_map:
                    self.display_id_map[raw_track_id] = self.next_display_id
                    self.next_display_id += 1
                track_id = self.display_id_map[raw_track_id]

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

            cv2.rectangle(frame, (x1, y1), (x2, y2), risk_color, 2)
            id_text = f"ID:{track_id}" if track_id is not None else "ID:-"
            score = collision_risk_score(
                class_id, distance_m, approach_speed_mps or 0.0,
            )
            ego_lane_state = self._is_in_ego_lane(
                int((x1 + x2) / 2), int(y2 - 2)
            )
            self.latest_objects.append(FrameObject(
                class_id, track_id, xyxy, ego_lane_state, distance_m, score,
            ))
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
            draw_badge(frame, label, (x1 + 3, max(18, y1 - 6)), risk_badge_color)
            count += 1
        return count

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
             "-c:a", "aac", "-shortest", str(muxed_file)],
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
                  tracker_config: str, audio_warning: bool) -> None:
    input_file = Path(input_path)
    if not input_file.exists():
        raise FileNotFoundError(f"Giriş videosu bulunamadı: {input_file}")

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

    pipeline = HybridADAS(yolopv2_path, yolo_path, confidence,
                          vertical_fov_deg=vertical_fov_deg,
                          tracker_config=tracker_config,
                          audio_warning=audio_warning)
    started = time.perf_counter()
    frame_index = 0
    detections = 0
    metric_rows = []

    try:
        while frame_index < total:
            ok, frame = capture.read()
            if not ok:
                break
            warning_count_before = len(pipeline.warning_events)
            result, count = pipeline.process_frame(frame, frame_index / fps)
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
    finally:
        capture.release()
        writer.release()

    elapsed = max(1e-6, time.perf_counter() - started)
    if audio_warning:
        print(f"Ses uyarısı olayı: {len(pipeline.warning_events)}")
        _mux_warning_audio(output_path, pipeline.warning_events, frame_index / fps)
    metrics_path = Path(output_path).with_name(
        Path(output_path).stem + "_metrics.csv"
    )
    with metrics_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer_csv = csv.DictWriter(csv_file, fieldnames=metric_rows[0].keys()) if metric_rows else None
        if writer_csv is not None:
            writer_csv.writeheader()
            writer_csv.writerows(metric_rows)
    print(f"Metrik günlüğü: {metrics_path}")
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
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    process_video(
        args.input, args.output, args.yolopv2, args.yolo,
        args.conf, args.max_frames, args.vertical_fov, args.tracker,
        not args.no_audio,
    )
