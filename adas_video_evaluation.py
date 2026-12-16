"""Uyarı kayıtlarını elle etiketlenen video aralıklarında değerlendirir."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path


RULES = ("legacy", "ttc_only", "ttc_and_cut_in")
BOX_FIELDS = ("x1", "y1", "x2", "y2")
OUTPUT_FIELDS = (
    "event_id", "scene", "rule", "status", "track_id", "trigger_count",
    "first_warning_s", "crossing_s", "lead_s", "start_s", "end_s",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


@dataclass(frozen=True)
class Reference:
    event_id: str
    scene: int
    start_s: float
    end_s: float
    crossing_s: float | None = None
    anchor_frame: int | None = None
    anchor_box: tuple[float, ...] = ()

    @classmethod
    def from_row(cls, row: dict[str, str]) -> Reference:
        scene = int(row["scene"])
        start_s, end_s = float(row["start_s"]), float(row["end_s"])
        if not 0 <= start_s < end_s or scene < 1:
            raise ValueError(f"Geçersiz referans aralığı: {row['event_id']}")
        if not row["crossing_s"].strip():
            return cls(row["event_id"], scene, start_s, end_s)
        crossing_s = float(row["crossing_s"])
        anchor_frame = int(row["anchor_frame"])
        box = tuple(float(row[key]) for key in BOX_FIELDS)
        if not start_s <= crossing_s < end_s or anchor_frame < 1 or box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f"Geçersiz şerit geçişi etiketi: {row['event_id']}")
        return cls(row["event_id"], scene, start_s, end_s, crossing_s, anchor_frame, box)


def iou(box_a: tuple[float, ...], box_b: tuple[float, ...]) -> float:
    width = max(0.0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
    height = max(0.0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    intersection = width * height
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return intersection / (area_a + area_b - intersection)


def target_track(reference: Reference, tracks: list[dict[str, str]]) -> str | None:
    candidates = [
        (iou(reference.anchor_box, tuple(float(row[key]) for key in BOX_FIELDS)), row["track_id"])
        for row in tracks
        if int(row["scene"]) == reference.scene and int(row["frame"]) == reference.anchor_frame
    ]
    candidates.sort(reverse=True)
    if not candidates or candidates[0][0] < 0.50:
        return None
    if len(candidates) > 1 and abs(candidates[0][0] - candidates[1][0]) < 1e-6:
        return None
    return candidates[0][1]


def score_video(output_dir: Path, reference_path: Path) -> list[dict]:
    references = [Reference.from_row(row) for row in read_csv(reference_path)]
    if not references or len({row.event_id for row in references}) != len(references):
        raise ValueError("Referans dosyasında benzersiz olay adları olmalı.")
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    if any(ref.end_s > summary["duration_s"] or ref.scene > summary["scenes"] for ref in references):
        raise ValueError("Referans aralığı işlenen videonun süresini veya sahne sayısını aşıyor.")
    events = read_csv(output_dir / "events.csv")
    tracks = read_csv(output_dir / "tracks.csv") if any(ref.crossing_s is not None for ref in references) else []
    rows = []
    for reference in references:
        track_id = target_track(reference, tracks) if reference.crossing_s is not None else None
        in_window = [
            event for event in events
            if int(event["scene"]) == reference.scene
            and reference.start_s <= float(event["time_s"]) < reference.end_s
            and (reference.crossing_s is None or event["track_id"] == track_id)
        ]
        for rule in RULES:
            times = [float(event["time_s"]) for event in in_window if event["rule"] == rule]
            first_warning = min(times, default=None)
            lead = None
            if reference.crossing_s is None:
                status = "warning_in_negative_window" if times else "no_warning_in_negative_window"
            elif track_id is None:
                status = "target_not_matched"
            elif first_warning is None:
                status = "missed"
            else:
                lead = round(reference.crossing_s - first_warning, 3)
                status = "early" if lead > 0 else "at_or_after_crossing"
            rows.append({
                "event_id": reference.event_id, "scene": reference.scene,
                "rule": rule, "status": status, "track_id": track_id,
                "trigger_count": len(times), "first_warning_s": first_warning,
                "crossing_s": reference.crossing_s, "lead_s": lead,
                "start_s": reference.start_s, "end_s": reference.end_s,
            })
    return rows


def write_scores(output_dir: Path, reference_path: Path) -> Path:
    rows = score_video(output_dir, reference_path)
    path = output_dir / "reference_metrics.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    print(write_scores(args.output_dir, args.reference))
