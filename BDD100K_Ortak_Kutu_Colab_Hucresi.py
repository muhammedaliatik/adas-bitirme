# Bu hücreyi pilot notebook'unun sonuna ekleyin ve tek başına çalıştırın.
# Girdi olarak iki kayıtlı _last.pt dosyası ile pilotun doğrulama listesini kullanır.
from collections import Counter
import csv
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

packages = {"ultralytics": "8.3.228", "ijson": "3.4.0.post0"}
for package, required_version in packages.items():
    try:
        installed_version = version(package)
    except PackageNotFoundError:
        installed_version = None
    if installed_version != required_version:
        subprocess.run(
            [sys.executable, "-m", "pip", "-q", "install", f"{package}=={required_version}"],
            check=True,
        )

import ijson
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
import torch
from ultralytics import YOLO, settings
from ultralytics.utils.metrics import box_iou

settings.update({"sync": False, "hub": False})

drive_root = Path("/content/drive/MyDrive/BDD100K")
if not drive_root.is_dir():
    from google.colab import drive
    drive.mount("/content/drive")

saved_run = Path(globals().get(
    "output_dir",
    drive_root / "adas_yolo11s_pilot" / "20261215T214054065941Z",
))
config = json.loads((saved_run / "deney_ayarlari.json").read_text(encoding="utf-8"))
val_names = json.loads((saved_run / "sample_manifest.json").read_text(encoding="utf-8"))["val"]
class_names = config["class_names"]
class_ids = {name: idx for idx, name in enumerate(class_names)}
class_ids["motor"] = class_ids["motorcycle"]
device = 0 if torch.cuda.is_available() else "cpu"

def restore_validation(image_dir):
    archive_path = drive_root / "archive (1).zip"
    with ZipFile(archive_path) as archive:
        members = {}
        for info in archive.infolist():
            path = PurePosixPath(info.filename.replace("\\", "/"))
            if "val" in path.parts[:-1] and path.name in target_names:
                members[path.name] = info
        for filename in val_names:
            (image_dir / filename).write_bytes(archive.read(members[filename]))

    label_path = drive_root / "bdd100k_labels_images_val.json"
    truths = {}
    with label_path.open("rb") as source:
        while (first := source.read(1)) and first in b" \t\r\n":
            pass
        source.seek(0)
        prefix = "item" if first == b"[" else "frames.item"
        for frame in ijson.items(source, prefix):
            name = PurePosixPath(str(frame.get("name", "")).replace("\\", "/")).name
            if name not in target_names or name in truths:
                continue
            with Image.open(image_dir / name) as image:
                width, height = image.size
            rows = []
            for label in frame.get("labels") or []:
                class_id = class_ids.get(label.get("category"))
                box = label.get("box2d")
                if class_id is None or not isinstance(box, dict):
                    continue
                coords = [float(box[key]) for key in ("x1", "y1", "x2", "y2")]
                if not np.isfinite(coords).all():
                    continue
                x1, y1, x2, y2 = np.clip(coords, 0, (width, height, width, height))
                if x2 > x1 and y2 > y1:
                    rows.append([class_id, x1, y1, x2, y2])
            truths[name] = torch.tensor(rows, dtype=torch.float32).reshape(-1, 5)
            if len(truths) == len(val_names):
                break
    if len(truths) != len(val_names):
        raise RuntimeError(f"Pilotun {len(val_names) - len(truths)} doğrulama etiketi bulunamadı.")
    return truths

def match_errors(truth, predicted_boxes):
    if len(truth) == 0 or len(predicted_boxes) == 0:
        return {}
    overlaps = box_iou(truth[:, 1:], predicted_boxes.xyxy).numpy()
    same_class = truth[:, :1].to(torch.int64).numpy() == predicted_boxes.cls.to(torch.int64).numpy()[None, :]
    valid = same_class & (overlaps >= config["match_iou"])
    # Pilottaki sınıf, IoU ve bire bir eşleştirme kuralı.
    priority = min(overlaps.shape) + 1
    gt_indices, pred_indices = linear_sum_assignment(
        np.where(valid, priority + overlaps, 0.0), maximize=True,
    )
    keep = valid[gt_indices, pred_indices]
    gt_indices, pred_indices = gt_indices[keep], pred_indices[keep]
    truth_boxes = truth[gt_indices, 1:]
    detections = predicted_boxes.xyxy[pred_indices]
    dx = ((detections[:, 0] + detections[:, 2]) - (truth_boxes[:, 0] + truth_boxes[:, 2])) / 2
    dy = detections[:, 3] - truth_boxes[:, 3]
    errors = torch.hypot(dx, dy).tolist()
    return {int(gt_index): error for gt_index, error in zip(gt_indices, errors)}

def collect_errors(model_path, image_dir, truths):
    model = YOLO(str(model_path))
    if [model.names[idx] for idx in range(len(model.names))] != class_names:
        raise ValueError(f"Sınıf sırası pilotla uyuşmuyor: {model_path.name}")
    predictions = model.predict(
        source=str(image_dir),
        imgsz=config["imgsz"], conf=config["eval_conf"], batch=config["batch"],
        device=device, stream=True, verbose=False,
    )
    errors = {}
    checked_names = set()
    for result in predictions:
        name = Path(result.path).name
        if name not in target_names:
            raise RuntimeError(f"Pilot listesinde olmayan doğrulama görseli: {name}")
        checked_names.add(name)
        for gt_idx, error in match_errors(truths[name], result.boxes.cpu()).items():
            errors[name, gt_idx] = error
    if checked_names != target_names:
        raise RuntimeError("Model, pilot doğrulama listesindeki tüm görselleri işlemedi.")
    return errors

target_names = set(val_names)
if len(target_names) != len(val_names) or len(val_names) != config["sample_sizes"]["val"]:
    raise ValueError("Pilotun doğrulama listesinde beklenmeyen görsel sayısı var.")

with TemporaryDirectory(prefix="adas_ortak_kutu_") as temp_dir:
    current_images = globals().get("val_images")
    current_loader = globals().get("load_truth")
    if current_images and callable(current_loader) and all((Path(current_images) / name).is_file() for name in val_names):
        image_dir = Path(current_images)
        truths = {}
        for name in val_names:
            with Image.open(image_dir / name) as image:
                width, height = image.size
            truths[name] = current_loader(name, width, height)
    else:
        image_dir = Path(temp_dir)
        truths = restore_validation(image_dir)

    standard = collect_errors(saved_run / "standard_last.pt", image_dir, truths)
    modified = collect_errors(saved_run / "bottom_center_last.pt", image_dir, truths)

paired_keys = sorted(standard.keys() & modified.keys())
if not paired_keys:
    raise RuntimeError("İki modelin de eşleştiği ortak bir kutu bulunamadı.")

rows = []
image_counts = Counter()
image_delta_sums = Counter()
for name, gt_idx in paired_keys:
    standard_px = standard[name, gt_idx]
    modified_px = modified[name, gt_idx]
    delta_px = modified_px - standard_px
    image_counts[name] += 1
    image_delta_sums[name] += delta_px
    rows.append({
        "image": name,
        "gt_box_index": gt_idx,
        "class": class_names[int(truths[name][gt_idx, 0].item())],
        "standard_px": standard_px,
        "bottom_center_px": modified_px,
        "delta_px": delta_px,
    })

deltas = np.array([row["delta_px"] for row in rows])
same_tolerance = 0.001
image_names = list(image_counts)
counts = np.array([image_counts[name] for name in image_names])
delta_sums = np.array([image_delta_sums[name] for name in image_names])
indices = np.random.default_rng(config["seed"]).integers(
    0, len(image_names), size=(2000, len(image_names)),
)
boot_means = delta_sums[indices].sum(axis=1) / counts[indices].sum(axis=1)

summary = {
    "validation_images": len(val_names),
    "truth_boxes": sum(len(boxes) for boxes in truths.values()),
    "standard_matched": len(standard),
    "bottom_center_matched": len(modified),
    "common_boxes": len(rows),
    "standard_only_boxes": len(standard) - len(rows),
    "bottom_center_only_boxes": len(modified) - len(rows),
    "common_images": len(image_names),
    "standard_mean_px_on_common": float(np.mean([row["standard_px"] for row in rows])),
    "bottom_center_mean_px_on_common": float(np.mean([row["bottom_center_px"] for row in rows])),
    "mean_delta_px": float(deltas.mean()),
    "median_delta_px": float(np.median(deltas)),
    "image_bootstrap_95pct_mean_delta_px": np.percentile(boot_means, [2.5, 97.5]).tolist(),
    "improved_boxes": int((deltas < -same_tolerance).sum()),
    "worsened_boxes": int((deltas > same_tolerance).sum()),
    "tied_boxes": int((np.abs(deltas) <= same_tolerance).sum()),
}
with (saved_run / "ortak_kutu_hatalari.csv").open("w", encoding="utf-8", newline="") as output:
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
(saved_run / "ortak_kutu_ozet.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

print(json.dumps(summary, indent=2))
print("Negatif delta, alt orta nokta kayıplı modelde daha küçük hata demek.")
print("Drive çıktı klasörü:", saved_run)
