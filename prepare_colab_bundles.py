"""Yerel video ve model dosyalarından Colab deney paketlerini oluşturur."""

from __future__ import annotations

import argparse
import csv
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile


ROOT = Path(__file__).resolve().parent
PREVENTION_LABELS = ROOT / "docs" / "deneyler" / "prevention"


def write_bundle(output: Path, files: dict[str, Path]) -> None:
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".adas-zip-") as directory:
        temporary = Path(directory) / output.name
        with ZipFile(temporary, "w", ZIP_STORED) as archive:
            for name, path in files.items():
                archive.write(path, name)
        with ZipFile(temporary) as archive:
            bad_member = archive.testzip()
            if bad_member:
                raise RuntimeError(f"ZIP doğrulaması başarısız: {bad_member}")
        temporary.replace(output)


def build_dashcam(video: Path, lane_model: Path, output_dir: Path) -> Path:
    code_files = (
        "hybrid_adas.py", "adas_video_experiment.py", "adas_video_evaluation.py", "adas_video_summary.py", "adas_track_recovery.py",
        "ADAS_Dashcam_Referans.csv",
    )
    output = output_dir / "ADAS_Video_Colab.zip"
    write_bundle(output, {
        **{name: ROOT / name for name in code_files},
        "dashcam_input.mp4": video,
        "yolopv2.pt": lane_model,
    })
    return output


def build_prevention(video: Path, output_dir: Path) -> Path:
    if not video.is_file():
        raise FileNotFoundError(video)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "ADAS_PREVENTION_Ornekleri.zip"
    with TemporaryDirectory(dir=output_dir, prefix=".prevention-") as directory:
        files = {"PREVENTION_sources.txt": PREVENTION_LABELS / "PREVENTION_sources.txt"}
        for reference in sorted(PREVENTION_LABELS.glob("track_*_reference.csv")):
            with reference.open(encoding="utf-8", newline="") as stream:
                row = next(csv.DictReader(stream))
            first_frame = int(row["source_first_frame"])
            frames = int(row["source_f2"]) + 16 - first_frame
            clip = Path(directory) / f"{row['event_id']}.mp4"
            subprocess.run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{first_frame / 10:.1f}",
                "-i", str(video.resolve()), "-frames:v", str(frames), "-an", "-c:v", "libx264",
                "-crf", "15", "-preset", "fast", "-movflags", "+faststart", str(clip),
            ], check=True)
            files.update({clip.name: clip, reference.name: reference})
        write_bundle(output, files)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    dashcam = commands.add_parser("dashcam")
    dashcam.add_argument("--video", required=True, type=Path)
    dashcam.add_argument("--lane-model", type=Path, default=Path("yolopv2.pt"))
    dashcam.add_argument("--output-dir", type=Path, default=Path("outputs"))
    prevention = commands.add_parser("prevention")
    prevention.add_argument("--video", required=True, type=Path, help="Record 4 Drive 3 video_camera1.mp4")
    prevention.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.command == "dashcam":
        print(build_dashcam(args.video, args.lane_model, args.output_dir))
    else:
        print(build_prevention(args.video, args.output_dir))


if __name__ == "__main__":
    main()
