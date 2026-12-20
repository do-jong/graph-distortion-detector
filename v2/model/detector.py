from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ChartGeometry:
    box: tuple[int, int, int, int]
    bars: tuple[tuple[int, int, int, int], ...]
    full_chart: bool = False
    kind: str = "bar"
    circle: tuple[float, float, float] | None = None
    hold_reason: str = ""


@dataclass(frozen=True)
class BarRules:
    min_width: float = .012
    contrast: int = 14
    baseline_ratio: float = .16
    baseline_cap: float = 9
    min_width_ratio: float = .69
    max_width_ratio: float = 1.42


def detect_chart(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    """BGR 이미지에서 가장 뚜렷한 세로 막대 모음의 (x, y, 너비, 높이)를 반환한다."""
    chart = detect_geometry(frame)
    return chart.box if chart else None


def detect_geometry(frame: np.ndarray) -> ChartGeometry | None:
    charts = detect_opencv(frame)
    return charts[0] if charts else None


def detect_opencv(frame: np.ndarray, rules: BarRules = BarRules()) -> tuple[ChartGeometry, ...]:
    height, width = frame.shape[:2]
    if min(height, width) < 24:
        return ()

    scale = min(1.0, 1280 / max(height, width))
    image = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    image_height, image_width = image.shape[:2]
    edges = _vertical_edges(image, rules.contrast)
    bars = _filled_rectangles(image, edges, rules)
    groups = _baseline_groups(bars, min(image_height, image_width), rules)
    selected = []
    used = set()
    for group in groups:
        if used.intersection(group):
            continue
        complete, unresolved = _recover_bars(image, group)
        complete = _align_bars(image, complete)
        chart = _chart_geometry(complete, unresolved, width / image_width, height / image_height, width, height)
        if chart is not None and all(box_iou(chart.box, item.box) < .55 for item in selected):
            selected.append(chart)
            used.update(group)
    return tuple(selected)


def _vertical_edges(image, min_contrast=14):
    # 수평 기준선이나 격자와 이어진 막대도 수직 경계를 따로 추출한다.
    # 회색 영역의 채널 차이는 명암 대비이고, 유채색은 가장 뚜렷한 채널 경계를 사용한다.
    bands = _strongest_channel(cv2.absdiff(image[:, 4:], image[:, :-4]))
    mask = cv2.copyMakeBorder(cv2.compare(bands, min_contrast, cv2.CMP_GE), 0, 0, 2, 2, cv2.BORDER_CONSTANT)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 1), np.uint8))
    sharp = cv2.copyMakeBorder(_strongest_channel(cv2.absdiff(image[:, 1:], image[:, :-1])),
                               0, 0, 1, 0, cv2.BORDER_CONSTANT)
    segments = []
    for x in np.flatnonzero(mask.any(axis=0)):
        runs = np.flatnonzero(np.diff(mask[:, x] != 0, prepend=False, append=False))
        for top, bottom in zip(runs[::2], runs[1::2]):
            if bottom - top >= 7:
                strength = float(sharp[top:bottom, x].mean())
                segments.append((strength, int(x), int(top), int(bottom)))
    columns = {}
    for _, x, top, bottom in sorted(segments, reverse=True):
        nearby = (segment for px in range(x - 3, x + 4) for segment in columns.get(px, ()))
        if all(min(bottom, pb) - max(top, pt) < 0.7 * (bottom - top) for pt, pb in nearby):
            columns.setdefault(x, []).append((top, bottom))
    return sorted((x, top, bottom) for x, spans in columns.items() for top, bottom in spans)


def _contrast(inside, outside):
    return _strongest_channel(np.abs(inside.astype(np.int16) - outside))


def _strongest_channel(difference):
    return np.maximum(np.maximum(difference[..., 0], difference[..., 1]), difference[..., 2])


def _cap(image, cols, target, radius):
    # 후보 윗면·밑면 주변에서 여러 열이 동시에 바뀌는 좌표를 고른다.
    rows = np.arange(max(1, target - radius), min(image.shape[0], target + radius + 1))
    if not rows.size:
        return target, 0
    def strip(indices):
        return np.median(image[indices[:, None], cols], axis=1).astype(np.int16)

    direct = _contrast(strip(rows), strip(rows - 1))
    strength = _contrast(strip(np.minimum(image.shape[0] - 1, rows + 1)), strip(np.maximum(0, rows - 2)))
    score = direct + strength * .45 - np.abs(rows - target) * 3
    best = int(np.argmax(score))
    return int(rows[best]), float(strength[best])


def _filled_rectangles(image, edges, rules=BarRules()):
    height, width = image.shape[:2]
    min_width = max(6, min(height, width) * rules.min_width)
    boxes = []
    if not edges:
        return boxes
    xs, tops, bottoms = np.asarray(edges).T
    for index, (left, top, bottom) in enumerate(edges):
        widths = xs - left
        overlap = np.minimum(bottoms, bottom) - np.maximum(tops, top)
        possible = np.flatnonzero(
            (widths >= min_width) & (widths <= width * .42)
            & (overlap >= np.maximum(8, widths * .55)) & (overlap <= height * .95)
            & (np.abs(bottoms - bottom) <= np.maximum(6, widths * .64))
        )
        for other_index in possible:
            right, other_top, other_bottom = edges[other_index]
            w = right - left
            y = max(top, other_top)
            h = min(bottom, other_bottom) - y

            # 얇은 표 테두리 양쪽은 배경이 같지만, 채워진 막대는 양쪽에서 대비가 이어진다.
            reach = max(2, min(7, w // 5))
            rows = y + (np.array([.24, .45, .63, .81]) * h).astype(int)
            step_left = _contrast(image[rows, left + reach], image[rows, max(0, left - 2 * reach)])
            step_right = _contrast(image[rows, right - reach], image[rows, min(width - 1, right + 2 * reach)])
            if np.count_nonzero(np.minimum(step_left, step_right) >= rules.contrast) < 3:
                continue
            if any(left + reach < x < right - reach and end >= y + h * 0.85 and start <= y + h * 0.30
                   for x, start, end in edges[index + 1:other_index]):
                continue
            # 윗면 대비와 일관된 옆면을 같이 확인해 글자나 그림자 조각을 억제한다.
            cols = _sample_columns(left, w)
            actual_top, top_step = _cap(image, cols, y, max(4, w // 5))
            actual_bottom, bottom_step = _cap(image, cols, y + h, max(3, min(5, w // 8)))
            if min(top_step, bottom_step) < 13 or actual_bottom - actual_top < max(8, w * .55):
                continue
            midpoint = image[rows, left + 2:right - 2]
            interior = _contrast(midpoint[:, 1:], midpoint[:, :-1])
            if np.count_nonzero(interior > 15) > interior.size * 0.14:
                continue
            box = (left, actual_top, w, actual_bottom - actual_top)
            boxes.append(box)

    unique = []
    for box in sorted(boxes, key=lambda item: item[2] * item[3], reverse=True):
        if all(box_iou(box, existing) < 0.74 for existing in unique):
            unique.append(box)
    return sorted(unique)


def _baseline_groups(bars, frame_short_edge, rules=BarRules()):
    groups = []
    for index, seed in enumerate(bars):
        x, y, width, height = seed
        baseline = y + height
        tolerance = max(3, min(rules.baseline_cap, width * rules.baseline_ratio))
        group = [seed]
        right = x + width
        for bx, by, bw, bh in bars[index + 1:]:
            if bx < right - max(2, width * .24) or abs(by + bh - baseline) > tolerance:
                continue
            if not rules.min_width_ratio * width <= bw <= rules.max_width_ratio * width:
                continue
            if bx - right > 6 * width:
                break
            group.append((bx, by, bw, bh))
            right = bx + bw
        # 나란히 놓인 작은 정사각형(범례 등)만으로 그래프를 확정하지 않는다.
        tall = sum(h >= w * 1.22 for _, _, w, h in group)
        spread = right - x
        if (len(group) >= 2 and width >= .016 * frame_short_edge
                and spread >= max(1.75 * width, .105 * frame_short_edge)
                and max(h for _, _, _, h in group) >= .055 * frame_short_edge
                and (tall >= 2 or (tall and len(group) >= 3))):
            groups.append(group)
    return sorted(groups, key=lambda group: (len(group), sum(w * h for _, _, w, h in group)), reverse=True)


def _recover_bars(image, anchors):
    width = float(np.median([w for _, _, w, _ in anchors]))
    baseline = round(float(np.median([y + h for _, y, _, h in anchors])))
    height, frame_width = image.shape[:2]
    first = anchors[0][0]
    last = anchors[-1][0] + anchors[-1][2]
    reach = round(width * 6.6)
    left = max(0, first - reach)
    right = min(frame_width, last + reach)
    high = max(0, min(y for _, y, _, _ in anchors) - round(width * .27))
    low = min(height, baseline + max(3, round(width * .13)))
    focus = image[high:low, left:right]
    base = baseline - high
    bottom_band = focus[max(0, base - round(width * .84)):base]
    base_slice = slice(max(0, base - round(width * .22)), base)
    steps = _contrast(bottom_band[:, 1:], bottom_band[:, :-1])
    pairs = set()
    for row in steps:
        cuts = np.flatnonzero(row >= 10)
        if not cuts.size:
            continue
        boundaries = [int(chunk[np.argmax(row[chunk])]) + 1
                      for chunk in np.split(cuts, np.flatnonzero(np.diff(cuts) > 1) + 1)]
        for i, a in enumerate(boundaries):
            for b in boundaries[i + 1:]:
                if b - a > 2.38 * width:
                    break
                if b - a >= .67 * width:
                    pairs.add((a, b))

    additions = []
    unresolved = []
    for a, b in pairs:
        span = b - a
        x = left + a
        if any(min(x + span, bx + bw) - max(x, bx) > max(2, width * .12) for bx, _, bw, _ in anchors):
            continue
        middle = focus[:, a + span // 2]
        outside = max(2, min(5, span // 5))
        side_left = focus[:, max(0, a - outside)]
        side_right = focus[:, min(focus.shape[1] - 1, b + outside)]
        if np.count_nonzero(np.minimum(_contrast(middle, side_left), _contrast(middle, side_right))[base_slice] >= 15) < 1:
            continue
        cols = _sample_columns(a, span)
        inside = focus[:, cols]
        fill = np.median(inside, axis=1).astype(np.int16)
        # 기준선 한 줄이나 글자는 양쪽 대비와 면적을 동시에 만족하지 못한다.
        contrast = np.minimum(_contrast(fill, side_left), _contrast(fill, side_right))
        scatter = np.median(_contrast(inside, fill[:, None]), axis=1)
        support = (contrast >= 17) & (scatter <= 23)
        runs = np.flatnonzero(np.diff(support, prepend=False, append=False))
        for start, end in zip(runs[::2], runs[1::2]):
            if start == 0 or end == len(focus) or abs(high + end - baseline) > max(3, width * .12):
                continue
            minimum_height = max(1, round(width * .065))
            if end - start < minimum_height:
                continue
            top, cap = _cap(focus, cols, start, max(2, min(5, round(width * .08))))
            if cap < 14 or baseline - (high + top) < minimum_height:
                continue
            bottom_step = _contrast(fill[max(start, end - 2)], fill[min(len(fill) - 1, end + 1)])
            if bottom_step < 13:
                continue
            body = focus[start:end, a:b]
            changes = _contrast(body[:, 1:], body[:, :-1])
            if changes.shape[1] and (changes[:, span // 5:-(span // 5)] >= 25).mean(axis=0).max(initial=0) > .5:
                continue
            item = (float(np.median(contrast[start:end])), (x, high + top, span, baseline - high - top))
            (additions if span <= 1.42 * width else unresolved).append(item)
    bars = list(anchors)
    for _, bar in sorted(additions, key=lambda item: (item[0] - abs(item[1][2] - width), item[1][3]), reverse=True):
        x, _, w, _ = bar
        if all(min(x + w, bx + bw) - max(x, bx) <= max(2, width * .12) for bx, _, bw, _ in bars):
            bars.append(bar)
    extent = [box for _, box in unresolved
              if all(min(box[0] + box[2], x + w) - max(box[0], x) <= max(2, width * .15)
                     for x, _, w, _ in bars)]
    return sorted(bars), extent


def _sample_columns(left, width):
    return left + (np.linspace(.22, .78, 9) * width).astype(int)


def _align_bars(image, bars):
    common = round(float(np.median([y + h for _, y, _, h in bars])))
    width = float(np.median([w for _, _, w, _ in bars]))
    aligned = [(x, y, w, common - y if abs(y + h - common) <= max(3, width * .12) else h)
               for x, y, w, h in bars]
    for index in range(len(aligned) - 1):
        x, y, w, h = aligned[index]
        bx, by, bw, bh = aligned[index + 1]
        top, bottom = max(y, by), min(y + h, by + bh)
        if x + w <= bx or bottom <= top:
            continue
        cuts = np.arange(bx, x + w + 1)
        rows = np.linspace(top, bottom - 1, min(9, bottom - top)).astype(int)
        change = _contrast(image[rows[:, None], cuts], image[rows[:, None], cuts - 1])
        split = int(cuts[np.argmax(np.median(change, axis=0))])
        aligned[index] = (x, y, split - x, h)
        aligned[index + 1] = (split, by, bx + bw - split, bh)
    return aligned


def _chart_geometry(group, unresolved, scale_x, scale_y, width, height):
    regions = group + unresolved
    left = min(x for x, _, _, _ in regions)
    top = min(y for _, y, _, _ in regions)
    right = max(x + w for x, _, w, _ in regions)
    bottom = max(y + h for _, y, _, h in regions)
    bar_width = float(np.median([w for _, _, w, _ in group]))
    x1 = max(0, round((left - bar_width * .48) * scale_x))
    y1 = max(0, round((top - bar_width * 2.05) * scale_y))
    x2 = min(width, round((right + bar_width * .48) * scale_x))
    y2 = min(height, round((bottom + bar_width * .70) * scale_y))
    if (x1, y1, x2, y2) == (0, 0, width, height):
        x1, y1, x2, y2 = round(left * scale_x), round(top * scale_y), round(right * scale_x), round(bottom * scale_y)
        if (x1, y1, x2, y2) == (0, 0, width, height):
            return None
    original_bars = []
    for x, y, w, h in group:
        left = round(x * scale_x)
        top = round(y * scale_y)
        right = round((x + w) * scale_x)
        bottom = round((y + h) * scale_y)
        original_bars.append((left, top, right - left, bottom - top))
    return ChartGeometry((x1, y1, x2 - x1, y2 - y1), tuple(original_bars))


def analysis_bounds(frame, chart):
    x, y, w, h = chart.box
    if chart.full_chart:
        return max(0, x - 4), max(0, y - 4), min(frame.shape[1], x + w + 4), min(frame.shape[0], y + h + 4)
    left = max(0, x - max(110, round(w * 0.6)))
    top = max(0, y - max(88, round(h * 0.42)))
    right = min(frame.shape[1], x + w + max(35, round(w * 0.12)))
    bottom = min(frame.shape[0], y + h + max(45, round(h * 0.20)))
    return left, top, right, bottom


def analysis_crop(frame, chart):
    """축 왼쪽과 막대 위를 포함한 이미지 및 그 안의 막대 좌표를 반환한다."""
    left, top, right, bottom = analysis_bounds(frame, chart)
    crop = frame[top:bottom, left:right]
    bars = tuple((bx - left, by - top, bw, bh) for bx, by, bw, bh in chart.bars)
    return crop, bars


def box_iou(first, second):
    x, y, w, h = first
    bx, by, bw, bh = second
    overlap_w = max(0, min(x + w, bx + bw) - max(x, bx))
    overlap_h = max(0, min(y + h, by + bh) - max(y, by))
    overlap = overlap_w * overlap_h
    return overlap / (w * h + bw * bh - overlap) if overlap else 0.0
