"""Render the five-chapter presentation from its recorded observations and local footage."""

import argparse
import gzip
import json
import math
import subprocess
from collections import namedtuple
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from hybrid_adas import CLASS_INFO, RISK_CLASS_WEIGHT, HybridADAS, _create_warning_wav
from sunum.tasarim import HEIGHT, WIDTH, scene, summary


FPS = 30
CARD_FRAMES = 6 * FPS
OBSERVATIONS = Path(__file__).with_name("gozlemler.json.gz")
Item = namedtuple("Item", "track_id name box distance score")
RISK_CLASSES = {CLASS_INFO[key].name for key in RISK_CLASS_WEIGHT} | {"Otobüs", "Minibüs", "Sürücü"}


def footage(shot, source, preview):
    path = source / shot["dosya"]
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if abs(fps - shot["fps"]) > .01 or size != (shot["genislik"], shot["yukseklik"]):
            raise ValueError(f"Girdi kayıtla eşleşmiyor: {path.name} ({size[0]}×{size[1]}, {fps:g} kare/sn)")
        limit = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
        previous_index = -2
        for j in range(1 if preview else shot["kare_adedi"]):
            seconds = j / FPS
            index = min(math.floor((shot["baslangic"] + seconds) * fps + 1e-6), limit)
            if index != previous_index:
                if index != previous_index + 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, image = cap.read()
                if not ok:
                    raise OSError(f"Kare okunamadı: {path.name} / {index}")
                previous_index = index
            yield j, seconds, index, image
    finally:
        cap.release()


def chapter_frames(chapter, pipeline, source, preview):
    duration = sum(shot["kare_adedi"] for shot in chapter["kesitler"]) / FPS
    offset = 0
    for shot in chapter["kesitler"]:
        previous_tags = {}
        previous_index = None
        for j, seconds, index, image in footage(shot, source, preview):
            if index != previous_index:
                masks = pipeline.lane_masks(image)
                previous_index = index
            active = next((event for event in reversed(shot["olaylar"]) if 0 <= seconds - event[0] <= .85), None)
            items = [Item(*row) for row in shot["nesneler"].get(str(index + 1), ())]
            frame, previous_tags = scene(
                image, masks, items, active, chapter["baslik"], shot["caption"], (offset + j) / FPS,
                duration, RISK_CLASSES, previous_tags,
            )
            yield frame
        offset += shot["kare_adedi"]


def encode(chapter, frames, card, work):
    stem = chapter["dosya"]
    output = work / (stem + ".mp4")
    wav = work / (stem + ".wav")
    length = sum(shot["kare_adedi"] for shot in chapter["kesitler"]) + CARD_FRAMES
    if chapter["uyarilar"]:
        _create_warning_wav(wav, chapter["uyarilar"], length / FPS)
        audio = ["-i", str(wav), "-af", "apad"]
    else:
        audio = ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono"]
    process = subprocess.Popen([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "pipe:0", *audio, "-map", "0:v:0", "-map", "1:a:0",
        "-t", f"{length / FPS:.6f}", "-c:v", "libx264", "-threads", "4", "-preset", "veryfast",
        "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "44100", "-ac", "1", "-b:a", "96k",
        str(output),
    ], stdin=subprocess.PIPE)
    try:
        for frame in frames:
            process.stdin.write(frame.tobytes())
        payload = card.tobytes()
        for _ in range(CARD_FRAMES):
            process.stdin.write(payload)
    finally:
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f"Bölüm kodlanamadı: {output.name}")
    return output, length


def join(chapters, work, destination):
    manifest = work / "bolumler.txt"
    manifest.write_text("".join(f"file '{path.name}'\n" for path, _, _ in chapters), encoding="ascii")
    metadata = work / "bolumler.ffmeta"
    sections = [";FFMETADATA1", "title=ADAS · Sunum"]
    start = 0
    for _, label, count in chapters:
        end = start + count
        sections.extend(("[CHAPTER]", f"TIMEBASE=1/{FPS}", f"START={start}", f"END={end}", f"title={label}"))
        start = end
    metadata.write_text("\n".join(sections) + "\n", encoding="utf-8")
    pending = work / destination.name
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(manifest),
        "-f", "ffmetadata", "-i", str(metadata), "-map", "0:v", "-map", "0:a", "-map_metadata", "1",
        "-map_chapters", "1", "-c", "copy", "-movflags", "+faststart", str(pending),
    ], check=True)
    pending.replace(destination)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--girdi", type=Path, required=True, help="Özgün video dosyalarının bulunduğu klasör.")
    cli.add_argument("--cikti", type=Path, default=Path("outputs/sunum"))
    cli.add_argument("--yol-modeli", type=Path, default=Path("yolopv2.pt"))
    cli.add_argument("--nesne-modeli", type=Path, default=Path("yolo11s.pt"))
    cli.add_argument("--ornek", action="store_true", help="Video yerine kontrol karelerini ve sonuç kartlarını üret.")
    args = cli.parse_args()
    with gzip.open(OBSERVATIONS, "rt", encoding="utf-8") as file:
        records = json.load(file)
    inputs = {args.girdi / shot["dosya"] for chapter in records for shot in chapter["kesitler"]}
    inputs.update((args.yol_modeli, args.nesne_modeli))
    missing = sorted(str(path) for path in inputs if not path.is_file())
    if missing:
        cli.error("Eksik girdi dosyaları: " + ", ".join(missing))
    args.cikti.mkdir(parents=True, exist_ok=True)
    pipeline = HybridADAS(str(args.yol_modeli), str(args.nesne_modeli), audio_warning=False)
    chapters = []
    with TemporaryDirectory(dir=args.cikti) as folder:
        work = Path(folder)
        for chapter in records:
            card = summary(chapter["baslik"], chapter["kapsam"], chapter["sayim"],
                           len(chapter["uyarilar"]), chapter["erken_s"])
            frames = chapter_frames(chapter, pipeline, args.girdi, args.ornek)
            if args.ornek:
                card.save(args.cikti / (chapter["dosya"] + "_sonuc.png"))
                for i, frame in enumerate(frames, start=1):
                    frame.save(args.cikti / f"{chapter['dosya']}_kesit_{i}.png")
            else:
                path, count = encode(chapter, frames, card, work)
                chapters.append((path, chapter["baslik"], count))
        if not args.ornek:
            join(chapters, work, args.cikti / "ADAS_Sunum_Yeni_Tasarim.mp4")


if __name__ == "__main__":
    main()
