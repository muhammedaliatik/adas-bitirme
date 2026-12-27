"""Uyarı kayıtlarını elle etiketlenen video aralıklarında değerlendirir."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median


RULES = ("legacy", "ttc_only", "ttc_and_cut_in")
BOX_FIELDS = ("x1", "y1", "x2", "y2")
OUTPUT_FIELDS = (
    "event_id", "scene", "rule", "status", "track_id", "trigger_count",
    "first_warning_s", "crossing_s", "lead_s", "start_s", "end_s",
)
GEOMETRY_FIELDS = (
    "event_id", "scene", "track_id", "status", "crossing_s", "first_prediction_s",
    "prediction_lead_s", "estimated_entry_s", "predicted_crossing_s", "crossing_error_s",
    "ttc_at_prediction_s",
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


def evaluate_video(output_dir: Path, reference_path: Path, *,
                   include_geometry: bool = True) -> tuple[dict, list[dict], list[dict]]:
    references = [Reference.from_row(row) for row in read_csv(reference_path)]
    if not references or len({row.event_id for row in references}) != len(references):
        raise ValueError("Referans dosyasında benzersiz olay adları olmalı.")
    if include_geometry:
        negatives = sorted((ref for ref in references if ref.crossing_s is None),
                           key=lambda ref: (ref.scene, ref.start_s))
        if any(a.scene == b.scene and a.end_s > b.start_s for a, b in zip(negatives, negatives[1:])):
            raise ValueError("Aynı sahnedeki negatif kontrol aralıkları örtüşmemeli.")
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    if any(ref.end_s > summary["duration_s"] or ref.scene > summary["scenes"] for ref in references):
        raise ValueError("Referans aralığı işlenen videonun süresini veya sahne sayısını aşıyor.")
    events = read_csv(output_dir / "events.csv")
    tracks = read_csv(output_dir / "tracks.csv") if any(ref.crossing_s is not None for ref in references) else []
    tracks_by_id = {}
    if include_geometry:
        for row in tracks:
            tracks_by_id.setdefault((int(row["scene"]), row["track_id"]), []).append(row)
    rows = []
    geometry = []
    for reference in references:
        track_id = target_track(reference, tracks) if reference.crossing_s is not None else None
        if include_geometry and reference.crossing_s is not None:
            geometry.append(score_geometry(reference, track_id, tracks_by_id.get((reference.scene, track_id), []),
                                           float(summary["entry_limit_s"])))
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
    return summary, rows, geometry


def score_geometry(reference: Reference, track_id: str | None, track: list[dict[str, str]], limit_s: float) -> dict:
    assert reference.crossing_s is not None
    first = min((row for row in track
                 if reference.start_s <= float(row["time_s"]) < reference.crossing_s
                 and row["entry_s"] and 0 < float(row["entry_s"]) <= limit_s),
                key=lambda row: float(row["time_s"]), default=None)
    row = dict.fromkeys(GEOMETRY_FIELDS)
    row.update(event_id=reference.event_id, scene=reference.scene, track_id=track_id,
               crossing_s=reference.crossing_s, status="missed" if track_id else "target_not_matched")
    if first is not None:
        first_s = float(first["time_s"])
        entry_s = float(first["entry_s"])
        predicted_s = first_s + entry_s
        row.update(status="predicted", first_prediction_s=first_s, estimated_entry_s=round(entry_s, 3),
                   prediction_lead_s=round(reference.crossing_s - first_s, 3),
                   predicted_crossing_s=round(predicted_s, 3),
                   crossing_error_s=round(predicted_s - reference.crossing_s, 3),
                   ttc_at_prediction_s=float(first["ttc_s"]) if first["ttc_s"] else None)
    return row


def score_video(output_dir: Path, reference_path: Path) -> list[dict]:
    return evaluate_video(output_dir, reference_path, include_geometry=False)[1]


def write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_scores(output_dir: Path, reference_path: Path) -> Path:
    rows = score_video(output_dir, reference_path)
    path = output_dir / "reference_metrics.csv"
    write_csv(path, rows, OUTPUT_FIELDS)
    return path


def write_suite(manifest: Path, report_dir: Path) -> Path:
    cases = read_csv(manifest)
    if not cases or len({case["case"] for case in cases}) != len(cases):
        raise ValueError("Deney listesinde benzersiz klip adları olmalı.")
    warnings, geometry = [], []
    settings = None
    for case in cases:
        meta, warning_rows, geometry_rows = evaluate_video(
            manifest.parent / case["output_dir"], manifest.parent / case["reference"],
        )
        case_settings = {key: meta[key] for key in ("yolo_weights", "confidence", "ttc_limit_s", "entry_limit_s")}
        for key in ("lane_stabilization", "lane_completion", "track_recovery", "urgent_cut_in_confirmation",
                    "measurement_refinement", "boundary_forecast", "ego_hood_filter", "show_detector_only"):
            if key in meta:
                case_settings[key] = meta[key]
        if settings is not None and case_settings != settings:
            raise ValueError("Bir deney grubunda ağırlıklar, eşikler ve yöntemler aynı olmalı.")
        settings = case_settings
        warnings.extend({"case": case["case"], **row} for row in warning_rows)
        geometry.extend({"case": case["case"], **row} for row in geometry_rows)

    rule_stats = {}
    for rule in RULES:
        rule_rows = [row for row in warnings if row["rule"] == rule]
        positives = [row for row in rule_rows if row["crossing_s"] is not None]
        negatives = [row for row in rule_rows if row["crossing_s"] is None]
        early_leads = [row["lead_s"] for row in positives if row["status"] == "early"]
        rule_stats[rule] = {
            "early": len(early_leads), "late": sum(row["status"] == "at_or_after_crossing" for row in positives),
            "missed": sum(row["status"] == "missed" for row in positives),
            "target_not_matched": sum(row["status"] == "target_not_matched" for row in positives),
            "median_early_lead_s": round(median(early_leads), 3) if early_leads else None,
            "negative_windows_with_warning": sum(row["trigger_count"] > 0 for row in negatives),
            "triggers_in_negative_windows": sum(row["trigger_count"] for row in negatives),
        }

    predictions = [row for row in geometry if row["status"] == "predicted"]
    negative_windows = [row for row in warnings if row["rule"] == RULES[0] and row["crossing_s"] is None]
    stats = {
        "settings": settings, "clips": len(cases), "labeled_crossings": len(geometry),
        "matched_crossings": sum(row["track_id"] is not None for row in geometry),
        "pre_crossing_geometry_predictions": len(predictions),
        "geometry_median_lead_s": round(median(row["prediction_lead_s"] for row in predictions), 3) if predictions else None,
        "estimated_crossing_mae_s": round(mean(abs(row["crossing_error_s"]) for row in predictions), 3) if predictions else None,
        "negative_windows": len(negative_windows),
        "labeled_negative_window_seconds": round(sum(row["end_s"] - row["start_s"] for row in negative_windows), 3),
        "rules": rule_stats,
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    write_csv(report_dir / "reference_metrics.csv", warnings, ("case", *OUTPUT_FIELDS))
    write_csv(report_dir / "geometry_metrics.csv", geometry, ("case", *GEOMETRY_FIELDS))
    path = report_dir / "suite_summary.json"
    path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Tek bir video deneyinin çıktı klasörü")
    parser.add_argument("--reference", type=Path, help="Tek bir video için olay etiketleri")
    parser.add_argument("--suite", type=Path, help="case,output_dir,reference sütunlu deney listesi")
    parser.add_argument("--report-dir", type=Path, help="Toplu deney raporu klasörü")
    args = parser.parse_args()
    if args.suite and args.report_dir and not (args.output_dir or args.reference):
        print(write_suite(args.suite, args.report_dir))
    elif args.output_dir and args.reference and not (args.suite or args.report_dir):
        print(write_scores(args.output_dir, args.reference))
    else:
        parser.error("--output-dir ve --reference veya --suite ve --report-dir birlikte kullanılmalı.")
