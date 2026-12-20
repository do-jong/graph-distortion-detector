"""Measure planar pie charts and associate percentages by position."""
from dataclasses import dataclass
import math
import re
import unicodedata

import cv2
import numpy as np

from chart_analysis import Verdict
from detector import ChartGeometry, box_iou


ANGLES = 720
GEOMETRY_TOLERANCE_PP = 1.5
_PERCENT = re.compile(r"(?<![\d.,])([+-]?\d+(?:[.,]\d+)?)\s*%")


@dataclass(frozen=True)
class Slice:
    start: float
    sweep: float

    @property
    def percent(self):
        return self.sweep / 3.6

    def contains(self, angle):
        return (angle - self.start) % 360 < self.sweep


@dataclass(frozen=True)
class PieRow:
    name: str
    text: str
    shown: float
    measured: float | None
    difference: float | None
    verdict: str


@dataclass(frozen=True)
class PieReport:
    rows: tuple[PieRow, ...]
    total: float | None
    sum_check: Verdict
    size_check: Verdict
    slices: tuple[Slice, ...]
    circle: tuple[float, float, float]


def _circle_samples(image, circle, fractions):
    x, y, radius = circle
    theta = np.arange(ANGLES) * (2 * np.pi / ANGLES)
    radii = radius * np.asarray(fractions)[:, None]
    px = (x + radii * np.cos(theta)).astype(np.float32)
    py = (y + radii * np.sin(theta)).astype(np.float32)
    return cv2.remap(image, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _angular_boundaries(image, circle):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    samples = _circle_samples(lab, circle, (.51, .60, .69, .78, .86)).astype(np.float32)
    changes = np.linalg.norm(np.roll(samples, -4, axis=1) - np.roll(samples, 4, axis=1), axis=2)
    strength = np.median(changes, axis=0)
    origin = int(np.argmin(strength))
    rotated = np.roll(strength, -origin)
    active = cv2.morphologyEx((rotated >= 14).astype(np.uint8), cv2.MORPH_CLOSE,
                             np.ones((3, 1), np.uint8)).ravel()
    bounds = np.flatnonzero(np.diff(active != 0, prepend=False, append=False))
    edges = []
    unresolved = False
    for first, end in zip(bounds[::2], bounds[1::2]):
        if end - first < 3:
            continue
        position = round(float(np.average(np.arange(first, end), weights=rotated[first:end])))
        edges.append((position + origin) % ANGLES)
        # A single sharp edge spans roughly eight samples at this comparison distance.
        # A wider band can hide two nearby boundaries or a blurred wedge.
        unresolved |= end - first >= 14
    return sorted(edges), samples, unresolved


def measure_slices(image, circle):
    return _measurements(image, circle)[0]


def _measurements(image, circle):
    edges, samples, unresolved = _angular_boundaries(image, circle)
    if not 2 <= len(edges) <= 24:
        return (), True
    result = []
    for start, end in zip(edges, edges[1:] + [edges[0] + ANGLES]):
        interior = samples[:, np.arange(start + 3, end - 2) % ANGLES]
        if interior.shape[1] < 2:
            return (), True
        spread = np.linalg.norm(interior - np.median(interior, axis=1, keepdims=True), axis=2)
        if np.percentile(spread, 70) > 20:
            return (), True
        result.append(Slice(start * 360 / ANGLES, (end - start) * 360 / ANGLES))
    return tuple(result), unresolved


def detect_pies(frame, *, min_radius=.055, saturation=28, gray_threshold=220, min_aspect=.64):
    height, width = frame.shape[:2]
    factor = min(1, 760 / max(height, width))
    image = cv2.resize(frame, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    # Colored slices and gray fills on a nearly white background both contribute.
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = ((hsv[:, :, 1] > saturation) | (gray < gray_threshold)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:25]:
        hull = cv2.convexHull(contour)
        if len(hull) < 5:
            continue
        (x, y), (axis1, axis2), _ = cv2.fitEllipse(hull)
        radius = (axis1 + axis2) / 4
        if radius < max(17, min(image.shape[:2]) * min_radius) or radius > max(image.shape[:2]) * .48:
            continue
        aspect = min(axis1, axis2) / max(axis1, axis2)
        if aspect < min_aspect or cv2.contourArea(hull) < .76 * np.pi * axis1 * axis2 / 4:
            continue
        circle = (x, y, radius)
        boundaries, _, _ = _angular_boundaries(image, circle)
        if not 2 <= len(boundaries) <= 24:
            continue
        cx, cy, rad = (float(pos / factor) for pos in circle)
        left, top = max(0, round(cx - 1.30 * rad)), max(0, round(cy - 1.24 * rad))
        right, bottom = min(width, round(cx + 1.30 * rad)), min(height, round(cy + 1.24 * rad))
        box = (left, top, right - left, bottom - top)
        reason = ""
        if aspect < .89 or min(x, y, image.shape[1] - x, image.shape[0] - y) < radius * .97:
            reason = "원판이 잘렸거나 타원·원근 형태입니다."
        if all(box_iou(box, chart.box) < .5 for chart in found):
            found.append(ChartGeometry(box, (), True, "pie", (cx, cy, rad), reason))
    return tuple(found)


def _leader_angle(edges, token_box, circle):
    x, y, radius = circle
    a,b,c,d = token_box
    def near_label(px, py):
        return math.hypot(max(a-px, 0, px-c), max(b-py, 0, py-d)) <= max(5, radius*.08)
    angles = []
    for first_x, first_y, last_x, last_y in edges:
        for lx,ly,px,py in ((first_x,first_y,last_x,last_y),(last_x,last_y,first_x,first_y)):
            distance = math.hypot(px-x,py-y) / radius
            if near_label(lx,ly) and .82 <= distance <= 1.08 and math.hypot(lx-x,ly-y) > radius*1.04:
                angles.append(math.degrees(math.atan2(py-y, px-x)) % 360)
    return angles


def analyze_pie(image, circle, tokens, reason=""):
    x, y, radius = circle
    slices, unresolved = ((), True) if reason else _measurements(image, circle)
    matches = {}
    rows = []
    rounding = 0.0
    percentages = []
    leaders = None
    for token in tokens:
        if token.get("score", 1) < .6:
            continue
        text = unicodedata.normalize("NFKC", token["text"])
        match = _PERCENT.search(text)
        if not match:
            continue
        number = match[1].replace(",", ".")
        shown = float(number)
        if not math.isfinite(shown):
            continue
        decimal_places = len(number.partition(".")[2])
        rounding += .5 * 10 ** -decimal_places
        percentages.append(shown)
        left, top, right, bottom = token["box"]
        dx, dy = (left + right) / 2 - x, (top + bottom) / 2 - y
        angle = math.degrees(math.atan2(dy, dx)) % 360
        distance = math.hypot(dx, dy) / radius
        name = text[:match.start()].strip(" (:-") or f"표기 {len(percentages)}"
        slice_id = None
        if .20 <= distance <= .98:
            corners = [math.degrees(math.atan2(py-y, px-x)) % 360
                       for px, py in ((left, top), (right, top), (left, bottom), (right, bottom))]
            slice_id = next((i for i, item in enumerate(slices)
                             if item.contains(angle) and all(item.contains(a) for a in corners)), None)
        elif distance > .98 and slices:
            if leaders is None:
                edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 55, 135)
                lines = cv2.HoughLinesP(edges, 1, np.pi/180, max(12, round(radius*.10)),
                                        minLineLength=max(8, round(radius*.08)), maxLineGap=4)
                leaders = [] if lines is None else lines[:,0].tolist()
            candidates = {i for angle in _leader_angle(leaders, token["box"], circle)
                          for i, item in enumerate(slices) if item.contains(angle)}
            if len(candidates) == 1:
                slice_id = candidates.pop()
        if slice_id is not None:
            matches.setdefault(slice_id, []).append((len(rows), decimal_places))
        rows.append(PieRow(name, match[0], shown, None, None, "판단 보류"))
    flagged = False
    for index, candidates in matches.items():
        if len(candidates) != 1:
            continue
        row_id, places = candidates[0]
        item = rows[row_id]
        measured = slices[index].percent
        difference = measured - item.shown
        outlier = abs(difference) > GEOMETRY_TOLERANCE_PP + .5 * 10 ** -places
        flagged |= outlier
        rows[row_id] = PieRow(item.name, item.text, item.shown, measured, difference, "불일치" if outlier else "일치")
    complete = bool(slices) and not unresolved and len(rows) == len(slices) and all(row.measured is not None for row in rows)
    total = sum(percentages) if percentages else None
    hold = reason or ("작은 조각이나 흐린 경계를 확정할 수 없습니다." if unresolved
                      else "일부 표기와 조각의 대응을 확인할 수 없습니다.")
    sum_check = (Verdict("flag" if abs(total - 100) > rounding + 1e-8 else "ok",
                         f"표기 합계 {total:g}% · 표시 자릿수 합산 허용 오차 {rounding:g}%p")
                 if complete else Verdict("hold", hold))
    size_check = (Verdict("flag" if flagged else "ok", "위치가 확인된 모든 조각을 비교했습니다.")
                  if complete else Verdict("hold", hold))
    return PieReport(tuple(rows), total, sum_check, size_check, slices, circle)


def draw_pie(image, report, tokens):
    canvas = image.copy()
    x, y, radius = report.circle
    cv2.circle(canvas, (round(x), round(y)), round(radius), (40, 170, 40), 2)
    for part in report.slices:
        theta = math.radians(part.start)
        cv2.line(canvas, (round(x), round(y)),
                 (round(x + radius * math.cos(theta)), round(y + radius * math.sin(theta))), (0, 90, 245), 2)
    for token in tokens:
        left, top, right, bottom = map(round, token["box"])
        cv2.rectangle(canvas, (left, top), (right, bottom), (200, 90, 25), 1)
    return canvas
