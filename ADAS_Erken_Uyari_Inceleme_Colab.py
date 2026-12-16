"""Kaydedilmiş video deneyindeki şeride giriş adaylarını gösterir."""

import csv
import json
from pathlib import Path


default_run = Path(
    "/content/drive/MyDrive/BDD100K/adas_video_experiment/20261216T070356075674Z"
)
run = Path(globals().get("experiment_results", default_run))
if not run.is_dir() and run == default_run:
    from google.colab import drive

    drive.mount("/content/drive")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


for model in ("standard", "bottom_center"):
    folder = run / model
    events = list(rows(folder / "events.csv"))
    stopped = [
        event for event in events
        if event["scene"] == "3" and 45.0 <= float(event["time_s"]) < 51.0
    ]
    stop_counts = {
        rule: sum(event["rule"] == rule for event in stopped)
        for rule in ("legacy", "ttc_only", "ttc_and_cut_in")
    }
    print(f"{model} | Duran trafik uyarıları: {stop_counts}")

    cut_ins = [
        event for event in events
        if event["rule"] == "ttc_and_cut_in" and event["reason"] == "predicted_cut_in"
    ]
    if not cut_ins:
        print("Şeride giriş adayı yok.")
        continue

    tracks = list(rows(folder / "tracks.csv"))
    for event in cut_ins:
        keys = ("scene", "frame", "track_id")
        vehicle = next((row for row in tracks if all(row[key] == event[key] for key in keys)), None)
        print(json.dumps({
            "scene": int(event["scene"]),
            "frame": int(event["frame"]),
            "warning_s": float(event["time_s"]),
            "track_id": int(event["track_id"]),
            "vehicle_class": event["class_name"],
            "ttc_s": round(float(event["ttc_s"]), 3),
            "entry_s": round(float(event["entry_s"]), 3),
            "predicted_crossing_s": round(float(event["time_s"]) + float(event["entry_s"]), 3),
            "box_xyxy": [round(float(vehicle[key]), 1) for key in ("x1", "y1", "x2", "y2")] if vehicle else None,
        }, ensure_ascii=False, indent=2))
