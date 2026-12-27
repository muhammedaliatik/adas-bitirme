"""Counts ByteTrack trajectories and renders the video end card."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

if TYPE_CHECKING:
    import cv2

    from hybrid_adas import FrameObject


OBJECT_LABELS = {
    2: "Otomobil", 7: "Kamyon", 5: "Otobüs", 3: "Motosiklet",
    0: "Yaya", 1: "Bisiklet", 9: "Trafik ışığı", 11: "Dur levhası",
}
MIN_TRACK_FRAMES = 3
SUMMARY_SECONDS = 5.0


class TrackTally:
    """One vote per track and frame. Scene cuts start a new identity space."""

    def __init__(self) -> None:
        self.votes: dict[tuple[int, int], Counter[int]] = {}

    def observe(self, scene: int, objects: list[FrameObject]) -> None:
        frame_ids = set()
        for obj in objects:
            if obj.track_id is None or obj.track_id in frame_ids:
                continue
            frame_ids.add(obj.track_id)
            self.votes.setdefault((scene, obj.track_id), Counter())[obj.class_id] += 1

    def counts(self) -> dict[str, int]:
        classes = Counter(
            votes.most_common(1)[0][0]
            for votes in self.votes.values() if votes.total() >= MIN_TRACK_FRAMES
        )
        return {label: classes[class_id] for class_id, label in OBJECT_LABELS.items()}


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    options = (
        Path("C:/Windows/Fonts") / ("segoeuib.ttf" if bold else "segoeui.ttf"),
        Path("/usr/share/fonts/truetype/dejavu") / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
    )
    for path in options:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def render_summary(
    size: tuple[int, int], counts: dict[str, int], metrics: list[tuple[str, int]],
    *, frames: int, fps: float, scenes: int, subtitle: str,
) -> np.ndarray:
    """Return a BGR frame at the same size as the source video."""
    portrait = size[0] / size[1] < 1.25
    width, height = (840, 1040) if portrait else (1280, 720)
    margin, gap = (34, 12) if portrait else (48, 14)
    canvas = Image.new("RGB", (width, height), "#101824")
    draw = ImageDraw.Draw(canvas)
    foreground, muted, accent, panel = "#f1f5fa", "#b9c6d5", "#55e6c1", "#1c2a3a"
    title_font = _font(54, True)
    label_font = _font(22 if portrait else 23)
    value_font = _font(45, True)
    small_font = _font(19)
    duration = round(frames / fps)
    duration_label = f"{duration // 60:02d}:{duration % 60:02d}"
    draw.rounded_rectangle((margin, 43, margin + 7, 97), radius=3, fill=accent)
    draw.text((margin + 24, 70), "Sürüş özeti", fill=foreground, font=title_font, anchor="lm")
    draw.text((margin, 121), f"{duration_label}  ·  {frames:,} kare  ·  {scenes} sahne".replace(",", "."),
              fill=muted, font=label_font)
    draw.line((margin, 158, width - margin, 158), fill="#354659", width=2)

    card_width = (width - 2 * margin - 2 * gap) // 3
    for column, (label, value) in enumerate(metrics):
        x = margin + column * (card_width + gap)
        draw.rounded_rectangle((x, 182, x + card_width, 308), radius=15, fill=panel)
        draw.text((x + 17, 202), label, fill=muted, font=label_font)
        draw.text((x + 17, 236), f"{value:,}".replace(",", "."), fill=accent, font=value_font)

    title = f"Sınıfa göre takip  ·  {sum(counts.values()):,} iz".replace(",", ".")
    draw.text((margin, 337), title, fill=foreground, font=_font(26, True))
    columns = 2 if portrait else 4
    item_width = (width - 2 * margin - (columns - 1) * gap) // columns
    for i, (label, value) in enumerate(counts.items()):
        x = margin + (i % columns) * (item_width + gap)
        y = 384 + (i // columns) * 87
        draw.rounded_rectangle((x, y, x + item_width, y + 73), radius=11, fill=panel)
        draw.text((x + 15, y + 36), label, fill=foreground, font=label_font, anchor="lm")
        draw.text((x + item_width - 15, y + 36), str(value), fill=foreground, font=_font(28, True), anchor="rm")

    footer = 755 if portrait else 571
    draw.text((margin, footer), subtitle, fill=foreground, font=label_font)
    draw.line((margin, footer + 45, width - margin, footer + 45), fill="#354659", width=2)
    draw.text((margin, footer + 66), f"Her iz için en az {MIN_TRACK_FRAMES} kare gözlem aranır.", fill=muted, font=small_font)
    draw.text((margin, footer + 94), "Takip koparsa aynı nesne yeni bir iz olarak sayılabilir.", fill=muted, font=small_font)
    framed = ImageOps.pad(canvas, size, Image.Resampling.LANCZOS, color="#101824")
    return np.asarray(framed)[:, :, ::-1].copy()


def append_summary(
    writer: cv2.VideoWriter, size: tuple[int, int], counts: dict[str, int],
    metrics: list[tuple[str, int]], *, frames: int, fps: float, scenes: int, subtitle: str,
) -> int:
    frame = render_summary(size, counts, metrics, frames=frames, fps=fps, scenes=scenes, subtitle=subtitle)
    added = max(1, round(SUMMARY_SECONDS * fps))
    for _ in range(added):
        writer.write(frame)
    return added
