"""Display the existing ADAS observations and warnings on the presentation footage."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 1600, 900
CAMERA = (28, 95, 1252, 785)
BG = "#0b121c"
PANEL = "#101c29"
PANEL_EDGE = "#243646"
TEXT = "#f2f6f9"
DIM = "#afbfcd"
ACCENT = "#74dbcc"
LANE = "#b8e8f7"
ROAD = "#3bbaaa"
RISK = ("#67dfa3", "#f3c66e", "#ff7c87")
NEUTRAL = "#aed4f2"
FONT_DIR = Path("C:/Windows/Fonts")


@lru_cache(maxsize=None)
def font(size, family="normal"):
    path = {"normal": "segoeui.ttf", "bold": "segoeuib.ttf", "numbers": "bahnschrift.ttf", "mono": "consola.ttf"}
    return ImageFont.truetype(str(FONT_DIR / path[family]), size)


def write(draw, xy, text, size, fill=TEXT, family="normal", anchor="la"):
    draw.text(xy, text, font=font(size, family), fill=fill, anchor=anchor)


def mark(draw, x, y):
    draw.rounded_rectangle((x, y, x + 38, y + 38), radius=9, fill="#15352f", outline="#296156")
    for offset, flip in ((0, 1), (1, -1)):
        x1 = x + 10 + 18 * offset
        draw.line((x1, y + 28, x1 + flip * 5, y + 10), fill=ACCENT, width=2)
    draw.line((x + 19, y + 17, x + 19, y + 23), fill="#b0f1e3", width=2)


def number(value, digits=1):
    return f"{value:.{digits}f}".replace(".", ",")


def grade(score):
    return 0 if score < 30 else 1 if score < 60 else 2


def distance_color(meters):
    return RISK[2] if meters < 15 else RISK[1] if meters <= 30 else RISK[0]


def object_color(item, in_risk):
    if not in_risk:
        return NEUTRAL
    return distance_color(item.distance) if item.score is None else RISK[grade(item.score)]


def overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def camera_image(raw, road_mask, lane_mask, width, height):
    frame = cv2.resize(raw, (width, height), interpolation=cv2.INTER_AREA if raw.shape[1] > width else cv2.INTER_LINEAR)
    if road_mask is not None and lane_mask is not None:
        road = cv2.resize(road_mask.astype(np.uint8) * 255, (width, height), interpolation=cv2.INTER_LINEAR)
        lane = cv2.resize(lane_mask.astype(np.uint8) * 255, (width, height), interpolation=cv2.INTER_LINEAR)
        # Keep the original segmentations while allowing painted markings and road details to show through.
        for mask, paint, opacity in ((road, (155, 177, 43), .20), (lane, (247, 232, 184), .78)):
            color = np.array(paint, dtype=np.float32)
            alpha = (mask.astype(np.float32) * (opacity / 255.0))[..., None]
            frame = (frame * (1 - alpha) + color * alpha).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def frame_box(item, view, scale):
    left, top, right, bottom = view
    x1, y1, x2, y2 = item.box
    return (
        max(left, min(right, left + round(x1 * scale))),
        max(top, min(bottom, top + round(y1 * scale))),
        max(left, min(right, left + round(x2 * scale))),
        max(top, min(bottom, top + round(y2 * scale))),
    )


def outline(draw, box, color, is_target):
    x1, y1, x2, y2 = box
    draw.rectangle(box, outline="#101c29", width=3)
    arm = max(4, min(14, (x2 - x1) // 3, (y2 - y1) // 3))
    if min(x2 - x1, y2 - y1) < 15:
        draw.rectangle(box, outline=color, width=2)
        return
    width = 3 if is_target else 2
    for x, y, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        draw.line((x + dx * arm, y, x, y, x, y + dy * arm), fill=color, width=width, joint="curve")


def tag_position(box, width, height, view, occupied, boxes, previous):
    x1, y1, x2, y2 = box
    middle = (x1 + x2) // 2
    options = (
        (x1, y1 - height - 5),
        (middle - width // 2, y1 - height - 5),
        (x2 - width, y1 - height - 5),
        (x2 + 7, y1),
        (x1 - width - 7, y1),
        (x1, y2 + 5),
        (x2 - width, y2 + 5),
        (x1 + 50, y1 - 2 * height - 12),
        (x2 - width - 50, y1 - 2 * height - 12),
        (x1, y1 - 3 * height - 18),
        (x2 + 28, y2 + 17),
        (x1 - width - 28, y2 + 17),
        (x1 - width - 32, y1 - height - 18),
        (x2 + 32, y1 - height - 18),
    )
    left, top, right, bottom = view
    best = None
    for index, (x, y) in enumerate(options):
        x = max(left + 4, min(x, right - width - 4))
        y = max(top + 4, min(y, bottom - height - 4))
        rect = (x, y, x + width, y + height)
        cost = (
            sum(overlap(rect, other) for other in occupied) * 9
            + sum(overlap(rect, other) for other in boxes) * 1.1
            + abs(x + width / 2 - middle) * .60
            + min(abs(y + height - y1), abs(y - y2)) * 1.26
            + (22 if previous is not None and index != previous else 0)
            + index * 1.8
        )
        if best is None or cost < best[0]:
            best = cost, index, rect
    return best[1], best[2]


def annotations(draw, items, view, scale, alert, risk_classes, last_tags):
    target = alert[1] if alert is not None else None
    placed = []
    for item in items:
        box = frame_box(item, view, scale)
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        danger = target is not None and item.track_id == target
        in_risk = item.name in risk_classes
        color = RISK[2] if danger else object_color(item, in_risk)
        placed.append((item, box, color, in_risk, danger))

    # Suppress two nearly identical display boxes for the same class when an ID changes.
    # Raw observations and the independently measured counts are not edited.
    placed.sort(key=lambda row: (
        row[4], row[0].track_id in last_tags, row[0].score is not None, row[0].score or 0,
    ), reverse=True)
    visible = []
    for item, bounds, color, in_risk, danger in placed:
        area = overlap(bounds, bounds)
        duplicate = False
        for prior, prior_bounds, _, _, _ in visible:
            if item.name == prior.name:
                intersection = overlap(bounds, prior_bounds)
                if intersection >= .78 * (area + overlap(prior_bounds, prior_bounds) - intersection):
                    duplicate = True
                    break
        if not duplicate:
            outline(draw, bounds, color, danger)
            visible.append((item, bounds, color, in_risk, danger))

    boxes = [bounds for _, bounds, _, _, _ in visible]
    blocked = []
    used = {}
    visible.sort(key=lambda row: (row[4], row[3], row[0].score or 0, -row[0].distance), reverse=True)
    for item, bounds, color, in_risk, _ in visible:
        identifier = f"#{item.track_id:02}" if item.track_id is not None else ""
        first_width = draw.textlength(item.name, font=font(17, "bold"))
        if identifier:
            first_width += 9 + draw.textlength(identifier, font=font(15, "mono"))
        detail = f"≈{number(item.distance)} m" if in_risk else ""
        if item.score is not None and in_risk:
            detail += f"   R {round(item.score)}"
        second_width = draw.textlength(detail, font=font(15, "mono"))
        width = round(max(first_width, second_width)) + 22
        height = 43 if detail else 27
        index, tag = tag_position(bounds, width, height, view, blocked, boxes, last_tags.get(item.track_id))
        if item.track_id is not None:
            used[item.track_id] = index
        blocked.append(tag)
        x, y, right, bottom = tag
        x1, y1, x2, y2 = bounds
        anchor_x = (x1 + x2) // 2
        anchor_y = y1 if y <= y1 else y2
        end_x = min(right - 4, max(x + 4, anchor_x))
        end_y = bottom if anchor_y >= bottom else y
        if abs(end_x - anchor_x) > 10 or abs(end_y - anchor_y) > 11:
            draw.line((anchor_x, anchor_y, end_x, end_y), fill=color, width=1)
        draw.rounded_rectangle(tag, radius=4, fill="#0b1521", outline="#344858")
        draw.line((x + 1, y + 5, x + 1, bottom - 4), fill=color, width=2)
        write(draw, (x + 10, y + 2), item.name, 17, family="bold")
        if identifier:
            write(draw, (right - 9, y + 4), identifier, 15, DIM, "mono", "ra")
        if detail:
            write(draw, (x + 10, y + 25), detail, 15, color, "mono")
    return used


def risk_panel(draw, focus, alert):
    x, y, right, bottom = 1270, 95, 1572, 785
    draw.rounded_rectangle((x, y, right, bottom), radius=11, fill=PANEL, outline=PANEL_EDGE)
    write(draw, (x + 23, y + 25), "Öncelikli nesne", 19, DIM, "bold")
    if focus is None:
        write(draw, (x + 23, y + 70), "—", 37, TEXT, "numbers")
    else:
        write(draw, (x + 23, y + 69), focus.name, 33, family="bold")
        if focus.track_id is not None:
            write(draw, (right - 23, y + 81), f"#{focus.track_id:02}", 20, DIM, "mono", "ra")
        draw.line((x + 23, y + 136, right - 23, y + 136), fill=PANEL_EDGE)
        write(draw, (x + 23, y + 159), "Tahmini mesafe", 19, DIM)
        distance = number(focus.distance)
        write(draw, (x + 21, y + 193), distance, 57, family="numbers")
        text_end = draw.textlength(distance, font=font(57, "numbers"))
        write(draw, (x + 34 + text_end, y + 221), "m", 25, DIM)
        write(draw, (x + 23, y + 290), "Risk puanı", 19, DIM)
        if focus.score is None:
            write(draw, (right - 23, y + 286), "—", 25, DIM, "numbers", "ra")
        else:
            score = float(focus.score)
            color = RISK[grade(score)]
            write(draw, (right - 23, y + 277), f"{round(score)}", 38, color, "numbers", "ra")
            base, end = x + 23, right - 23
            full_width = end - base
            for start, stop, segment_color in ((0, .30, "#326a53"), (.30, .60, "#7e663e"), (.60, 1, "#7c4651")):
                draw.rounded_rectangle(
                    (round(base + full_width * start), y + 331, round(base + full_width * stop) - 3, y + 338),
                    radius=3, fill=segment_color,
                )
            px = round(base + full_width * max(0, min(1, score / 100)))
            draw.ellipse((px - 5, y + 329, px + 5, y + 340), fill=color, outline=PANEL)
            write(draw, (base, y + 358), ("Düşük", "Orta", "Yüksek")[grade(score)], 20, color, "bold")

    if alert:
        _, _, ttc = alert
        panel = (x + 14, bottom - 135, right - 14, bottom - 14)
        draw.rounded_rectangle(panel, radius=7, fill="#371e2b", outline="#a95361", width=2)
        draw.ellipse((x + 29, bottom - 110, x + 39, bottom - 100), fill=RISK[2])
        write(draw, (x + 47, bottom - 118), "Çarpışma uyarısı", 22, "#ffdce0", "bold")
        write(draw, (x + 28, bottom - 78), "TTC", 18, "#e7a4ae", "mono")
        write(draw, (right - 28, bottom - 86), f"{number(ttc, 2)} sn", 33, "#ffdce0", "numbers", "ra")


def scene(raw, masks, items, alert, weather, caption, seconds, duration, risk_classes, last_tags):
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)
    x, y, right, bottom = CAMERA
    height, width = raw.shape[:2]
    scale = min((right - x) / width, (bottom - y) / height)
    picture_w, picture_h = round(width * scale), round(height * scale)
    ox, oy = x + (right - x - picture_w) // 2, y + (bottom - y - picture_h) // 2
    viewport = (ox, oy, ox + picture_w - 1, oy + picture_h - 1)
    draw.rounded_rectangle((x - 1, y - 1, right, bottom), radius=10, fill="#090f18", outline=PANEL_EDGE)
    image.paste(camera_image(raw, *masks, picture_w, picture_h), (ox, oy))

    mark(draw, 28, 26)
    write(draw, (79, 22), "ADAS", 34, family="bold")
    draw.line((184, 31, 184, 61), fill=PANEL_EDGE)
    write(draw, (204, 29), weather, 24, ACCENT, "bold")
    offset = round(draw.textlength(weather, font=font(24, "bold"))) + 224
    if caption:
        write(draw, (offset, 30), f"·  {caption}", 23, DIM)
    timecode = f"{int(seconds // 60):02}:{int(seconds % 60):02}.{int(seconds * 10) % 10}"
    write(draw, (1571, 30), timecode, 25, DIM, "mono", "ra")

    tracked = [item for item in items if item.name in risk_classes]
    target = next((item for item in tracked if alert and item.track_id == alert[1]), None)
    focus = target or max(tracked, key=lambda item: (
        item.score is not None, item.score if item.score is not None else 0, -item.distance,
    ), default=None)
    if alert:
        draw.rectangle((x - 1, y - 1, right, bottom), outline="#ad485b", width=2)
    current_tags = annotations(draw, items, viewport, scale, alert, risk_classes, last_tags)
    risk_panel(draw, focus, alert)

    draw.rounded_rectangle((x, 809, right, 812), radius=2, fill="#283846")
    end = min(right, max(x + 3, round(x + (right - x) * seconds / duration)))
    draw.rounded_rectangle((x, 809, end, 812), radius=2, fill=ACCENT)
    for start, caption, color in ((x, "Sürülebilir alan", ROAD), (x + 213, "Şerit çizgisi", LANE)):
        draw.rounded_rectangle((start, 850, start + 23, 855), radius=2, fill=color)
        write(draw, (start + 34, 839), caption, 19, DIM)
    for start, title, color in ((867, "Düşük", RISK[0]), (991, "Orta", RISK[1]), (1100, "Yüksek", RISK[2])):
        draw.ellipse((start, 847, start + 8, 855), fill=color)
        write(draw, (start + 16, 839), title, 19, DIM)
    return image, current_tags


def summary(weather, scope, rows, alerts, lead):
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)
    mark(draw, 73, 65)
    write(draw, (125, 64), "ADAS", 31, family="bold")
    draw.line((74, 126, 1525, 126), fill=PANEL_EDGE)
    title = "Nesne sınıfları" if weather == "Nesne sınıfları" else f"{weather} özeti"
    write(draw, (74, 161), title, 70, family="bold")
    write(draw, (77, 260), scope, 24, DIM)

    x, y = 74, 340
    table_end = 1062 if alerts else 1525
    width = table_end - x
    ref_x = round(x + width * .60)
    found_x = round(x + width * .83)
    height = 404 if len(rows) > 3 else 326
    draw.rounded_rectangle((x, y, table_end, y + height), radius=12, fill=PANEL, outline=PANEL_EDGE)
    write(draw, (x + 28, y + 24), "Nesne sınıfı", 23, DIM, "bold")
    write(draw, (ref_x, y + 24), "Elle sayılan", 23, DIM, "bold", "ma")
    write(draw, (found_x, y + 24), "Doğru bulunan", 23, DIM, "bold", "ma")
    row_height = (height - 80) // len(rows)
    for index, (name, truth, found) in enumerate(rows):
        line = y + 71 + index * row_height
        draw.line((x + 28, line, table_end - 28, line), fill=PANEL_EDGE)
        baseline = line + row_height // 2
        write(draw, (x + 28, baseline), name, 32, TEXT, "bold", "lm")
        write(draw, (ref_x, baseline), str(truth), 41, TEXT, "numbers", "mm")
        write(draw, (found_x, baseline), str(found), 41, ACCENT if found else DIM, "numbers", "mm")

    if alerts:
        px = 1091
        draw.rounded_rectangle((px, y, 1525, y + height), radius=12, fill=PANEL, outline=PANEL_EDGE)
        write(draw, (px + 32, y + (24 if lead is not None else 65)), "Sesli uyarı", 23, DIM, "bold")
        write(draw, (px + 27, y + (52 if lead is not None else 96)), str(alerts), 94, TEXT, "numbers")
        if lead is not None:
            draw.line((px + 32, y + 175, 1493, y + 175), fill=PANEL_EDGE)
            write(draw, (px + 31, y + 195), f"{number(lead, 2)} sn", 57, ACCENT, "numbers")
            write(draw, (px + 32, y + 263), "CCD olay etiketinden önce", 24, DIM)
    return image
