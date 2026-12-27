# Colab'da yeni bir hücreye yapıştırın. GPU çalışma zamanı önerilir.
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from shutil import copy2, copyfileobj, copytree
from zipfile import ZipFile
import csv
import os
import subprocess
import sys

from google.colab import drive

drive_root = Path("/content/drive/MyDrive/BDD100K")
if not drive_root.is_dir():
    drive.mount("/content/drive")
video_bundle = drive_root / "ADAS_Video_Colab.zip"
sample_bundle = drive_root / "ADAS_PREVENTION_Ornekleri.zip"
pilot = drive_root / "adas_yolo11s_pilot" / "20261215T214054065941Z"
checkpoints = {
    "standard": pilot / "standard_last.pt",
    "bottom_center": pilot / "bottom_center_last.pt",
}
for path in (video_bundle, sample_bundle, *checkpoints.values()):
    if not path.is_file():
        raise FileNotFoundError(path)

for package, required in {"ultralytics": "8.3.228", "lap": "0.5.14"}.items():
    try:
        present = version(package)
    except PackageNotFoundError:
        present = None
    if present != required:
        subprocess.run([sys.executable, "-m", "pip", "-q", "install", f"{package}=={required}"], check=True)

stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
local = Path("/content/adas_prevention") / stamp
results = drive_root / "adas_prevention" / stamp
local.mkdir(parents=True)
results.mkdir(parents=True)
case_ids = ("track_1510", "track_2117", "track_2181")
runtime_files = ("hybrid_adas.py", "adas_video_experiment.py", "adas_video_evaluation.py", "yolopv2.pt")
sample_files = tuple(name for case in case_ids for name in (f"{case}.mp4", f"{case}_reference.csv"))
for bundle, members in ((video_bundle, runtime_files), (sample_bundle, sample_files)):
    with ZipFile(bundle) as archive:
        if bundle == video_bundle:
            members += tuple(name for name in ("adas_video_summary.py", "adas_track_recovery.py")
                             if name in archive.namelist())
        for member in members:
            with archive.open(member) as source, (local / member).open("wb") as target:
                copyfileobj(source, target)

env = dict(os.environ, YOLO_CONFIG_DIR=str(local), YOLO_AUTOINSTALL="false")
def geometric_summary(run, score_row, model_name):
    crossing = float(score_row["crossing_s"])
    track = score_row["track_id"]
    with (run / "tracks.csv").open(encoding="utf-8-sig", newline="") as stream:
        predictions = [
            row for row in csv.DictReader(stream)
            if row["track_id"] == track and row["scene"] == score_row["scene"]
            and float(score_row["start_s"]) <= float(row["time_s"]) < crossing
            and row["entry_s"] and 0 < float(row["entry_s"]) <= 1.2
        ]
    first = min(predictions, key=lambda row: float(row["time_s"]), default=None)
    prediction_time = float(first["time_s"]) if first else None
    predicted_crossing = prediction_time + float(first["entry_s"]) if first else None
    return {
        "model": model_name,
        "event_id": score_row["event_id"],
        "crossing_s": crossing,
        "first_prediction_s": prediction_time,
        "prediction_lead_s": round(crossing - prediction_time, 3) if first else None,
        "predicted_crossing_s": round(predicted_crossing, 3) if first else None,
        "crossing_error_s": round(predicted_crossing - crossing, 3) if first else None,
        "ttc_at_prediction_s": round(float(first["ttc_s"]), 3) if first and first["ttc_s"] else None,
        "warning_lead_s": score_row["lead_s"],
    }


combined_rows = []
geometry_rows = []
for model_name, source_weights in checkpoints.items():
    weights = local / source_weights.name
    copy2(source_weights, weights)
    (results / model_name).mkdir()
    for case in case_ids:
        print(f"\n{model_name} | {case}", flush=True)
        run = local / "runs" / model_name / case
        subprocess.run([
            sys.executable, "-u", "adas_video_experiment.py", "--input", f"{case}.mp4",
            "--yolo", str(weights), "--yolopv2", "yolopv2.pt", "--output-dir", str(run),
            "--conf", "0.35", "--ttc-limit", "3.0", "--entry-limit", "1.2",
        ], cwd=local, env=env, check=True)
        subprocess.run([
            sys.executable, "adas_video_evaluation.py", "--output-dir", str(run),
            "--reference", f"{case}_reference.csv",
        ], cwd=local, env=env, check=True)
        with (run / "reference_metrics.csv").open(encoding="utf-8-sig", newline="") as source:
            case_rows = list(csv.DictReader(source))
        combined_rows.extend({"model": model_name, **row} for row in case_rows)
        combined_rule = next(row for row in case_rows if row["rule"] == "ttc_and_cut_in")
        geometry_rows.append(geometric_summary(run, combined_rule, model_name))
        copytree(run, results / model_name / case)

with (results / "prevention_comparison.csv").open("w", encoding="utf-8-sig", newline="") as target:
    writer = csv.DictWriter(target, fieldnames=list(combined_rows[0]))
    writer.writeheader()
    writer.writerows(combined_rows)

print("\nModel | Olay | Kural | Durum | Geçişten önceki süre (sn)")
for row in combined_rows:
    print(" | ".join(row[key] or "-" for key in ("model", "event_id", "rule", "status", "lead_s")))
with (results / "prevention_geometry.csv").open("w", encoding="utf-8-sig", newline="") as target:
    writer = csv.DictWriter(target, fieldnames=list(geometry_rows[0]))
    writer.writeheader()
    writer.writerows(geometry_rows)

print("\nŞeride giriş tahminleri")
for row in geometry_rows:
    print(row)
print("Drive çıktı klasörü:", results)
