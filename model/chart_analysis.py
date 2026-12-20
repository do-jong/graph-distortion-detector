import re
import unicodedata
from dataclasses import dataclass, replace
from math import isfinite
from statistics import median

import numpy as np

import settings


_UNIT = r"[%$€£₩]|[A-Za-z가-힣][A-Za-z가-힣0-9·/²]*"
_NUMBER = re.compile(
    rf"(?P<sign>[+-]?)\s*(?P<prefix>[$€£₩])?\s*"
    rf"(?P<number>(?:[0-9]{{1,3}}(?:,[0-9]{{3}})+(?:\.[0-9]+)?|[0-9]+(?:[.,][0-9]+)?|\.[0-9]+))"
    rf"\s*(?P<suffix>{_UNIT})?"
)
_UNIT_LABEL = re.compile(rf"(?:단위\s*[:：]?\s*|\()\s*(?P<unit>{_UNIT})\s*\)?$")
_DESCRIPTION = re.compile(r"\(([^()]*)\)")
_RATE = re.compile(r"[+-]?\s*[0-9]+(?:[.,][0-9]+)?\s*%?")
_MULTIPLIERS = {"천": 1_000, "만": 10_000, "억": 100_000_000}
_STANDALONE_UNITS = {"%", "$", "€", "£", "₩", "원", "명", "건", "개", "톤", "kg", "km"}


@dataclass(frozen=True)
class LabelAnnotation:
    kind: str
    text: str
    value: float | None = None


@dataclass(frozen=True)
class Number:
    value: float
    unit: str | None
    text: str
    x: float
    y: float
    right: float
    annotations: tuple[LabelAnnotation, ...] = ()


@dataclass(frozen=True)
class Verdict:
    state: str
    reason: str

    @property
    def label(self):
        return {"ok": "이상 없음", "flag": "가능성 있음", "hold": "판단 보류"}[self.state]


@dataclass(frozen=True)
class Report:
    ticks: tuple[Number, ...]
    labels: tuple[Number | None, ...]
    baseline: float | None
    estimates: tuple[float | None, ...]
    truncated: Verdict
    mismatch: Verdict
    unassigned: tuple[str, ...] = ()
    verdict: str = "보류"          # 최종 판정: 정상 / Y축절단 / 막대비례 / 불균등눈금 / 보류
    verdict_reason: str = ""

    @property
    def comparison(self):
        if all(label is not None and label.unit is not None for label in self.labels) and len({label.unit for label in self.labels}) == 1:
            return self.labels
        return ()


def format_value(value, unit=""):
    if abs(value) < 1e-9:
        value = 0.0
    unit = unit or ""
    separator = "" if not unit or unit == "%" else " "
    return f"{value:,.6g}{separator}{unit}" if abs(value) < 1e6 else f"{value:,.2f}{separator}{unit}"


def format_bar_label(label):
    value = format_value(label.value, label.unit)
    details = [
        f"상승률 {format_value(detail.value, '%')}" if detail.kind == "rate" else detail.text
        for detail in label.annotations
    ]
    return f"{value} ({', '.join(details)})" if details else value


def _annotation(body):
    body = body.strip()
    if not body or body.startswith("단위") or body == "%":
        return None
    if _RATE.fullmatch(body):
        return LabelAnnotation("rate", body, float(body.replace(" ", "").replace(",", ".").rstrip("%")))
    text = re.sub(r"(?<=[가-힣])목표$", " 목표", body)
    return LabelAnnotation("note", text)


def _numbers(tokens, bars):
    numbers = []
    units = set()
    attached = set()
    nearby_annotations = []
    top = min(y for _, y, _, _ in bars)
    texts = [
        (unicodedata.normalize("NFKC", token["text"]).strip().replace("−", "-"), token["box"])
        for token in tokens if token["score"] >= settings.OCR_MIN_CONFIDENCE
    ]
    for text, (left, y1, right, y2) in texts:
        x, y = (left + right) / 2, (y1 + y2) / 2
        parts = list(_DESCRIPTION.finditer(text))
        descriptions = tuple(annotation for part in parts if (annotation := _annotation(part[1])) is not None)
        base = _DESCRIPTION.sub("", text).strip() if parts else text
        if not base and descriptions:
            nearby_annotations.extend((x, y, detail) for detail in descriptions)
        match = _NUMBER.fullmatch(re.sub(r"([천만억])\s+원$", r"\1원", base))
        if not match or (match["prefix"] and match["suffix"]):
            continue
        digits = match["number"]
        if "," in digits:
            fractional_comma = "." not in digits and digits.count(",") == 1 and len(digits.split(",")[1]) != 3
            digits = digits.replace(",", "." if fractional_comma else "")
        value = float(match["sign"] + digits)
        if isfinite(value):
            unit = match["prefix"] or match["suffix"] or ""
            if not unit:
                nearby = [
                    (abs(l2 - right), index, name, r2)
                    for index, (name, (l2, top2, r2, bottom2)) in enumerate(texts)
                    if re.fullmatch(_UNIT, name) and -2 <= l2 - right <= max(7, (y2 - y1) * 0.55)
                    and abs((top2 + bottom2) / 2 - y) <= max(4, (y2 - y1) * 0.35)
                ]
                if nearby:
                    _, index, unit, right = min(nearby)
                    attached.add(index)
            if unit and unit[0] in _MULTIPLIERS and unit[1:] in ("", "원", "명", "건", "개"):
                value *= _MULTIPLIERS[unit[0]]
                unit = unit[1:]
            numbers.append(Number(value, unit, base, x, y, right, descriptions))
    for index, (text, (_, y1, _, y2)) in enumerate(texts):
        shared = _UNIT_LABEL.search(text)
        if index in attached or (y1 + y2) / 2 > top:
            continue
        if re.search(r"단위\s*:\s*[^,()]*원(?:\s*[,)]|$)", text):
            units.add("원")
            continue
        if shared and (text.lstrip("(").startswith("단위") or shared["unit"] in _STANDALONE_UNITS):
            units.add(shared["unit"])
        if text == "%":
            units.add(text)
    if units:
        unit = units.pop() if len(units) == 1 else None
        numbers = [number if number.unit else replace(number, unit=unit) for number in numbers]
    return numbers, nearby_annotations


def _assign_numbers(numbers, annotations, bars, baseline_y):
    first_x = bars[0][0]
    top = min(y for _, y, _, _ in bars)
    margin = max(12, median(w for _, _, w, _ in bars) * 0.25)
    left = [number for number in numbers if number.right <= first_x - 3
            and top - max(35, (baseline_y - top) * 0.35) <= number.y <= baseline_y + margin]
    # 눈금의 오른쪽 끝이 수직으로 정렬된 열을 고른다.
    ticks = max(
        ([number for number in left if abs(number.right - anchor.right) <= margin] for anchor in left),
        key=lambda column: (len(column), median(number.right for number in column)),
        default=[],
    )
    candidates = [[] for _ in bars]
    for number in numbers:
        above = [
            (abs(number.x - x - w / 2) / w, y - number.y, i)
            for i, (x, y, w, _) in enumerate(bars)
            if abs(number.x - x - w / 2) <= w * 0.62 and 1 <= y - number.y <= max(32, min(90, w * 1.15))
        ]
        if above:
            horizontal, vertical, index = min(above)
            candidates[index].append((vertical, horizontal, number))
    labels = [min(group, key=lambda item: item[:2])[2] if group else None for group in candidates]
    for ax, ay, detail in annotations:
        candidates = [
            (abs(ax - label.x) / w, ay - label.y, i)
            for i, ((_, y, w, _), label) in enumerate(zip(bars, labels))
            if label and abs(ax - label.x) <= w * .65 and label.y < ay <= y + max(3, w * .12)
            and ay - label.y <= w
        ]
        if candidates:
            index = min(candidates)[2]
            label = labels[index]
            if detail not in label.annotations:
                labels[index] = replace(label, annotations=label.annotations + (detail,))
    return tuple(sorted(ticks, key=lambda number: number.y)), tuple(labels)


def _fit_axis(ticks):
    if len(ticks) < settings.MIN_TICKS:
        return None, f"정렬된 Y축 숫자가 {len(ticks)}개여서 선형 눈금을 확인할 수 없습니다."
    units = {tick.unit for tick in ticks}
    if len(units) != 1 or None in units:
        return None, "Y축 눈금의 단위가 서로 다르거나 일부 단위가 불명확합니다."
    positions = np.array([tick.y for tick in ticks])
    values = np.array([tick.value for tick in ticks])
    if min(np.diff(positions)) < 6 or not np.all(np.diff(values) < 0):
        return None, "Y축 눈금의 위치나 숫자 순서가 일정하지 않습니다."
    slope, intercept = np.polyfit(positions, values, 1)
    spacing = float(median(np.diff(positions)))
    interval = abs(slope) * spacing
    if max(abs(values - (slope * positions + intercept))) > settings.MAX_AXIS_RESIDUAL_INTERVAL * interval:
        return None, "읽힌 숫자와 위치가 선형 Y축에 맞지 않습니다."
    return (slope, intercept, spacing, interval, ticks[0].unit), ""



# ---- v3 추가: 축이 없을 때 / 눈금이 고르지 않을 때 판정 -------------------------
RATIO_TOLERANCE = 0.06      # 막대 높이 비율과 표기값 비율의 허용 오차 (6%)
UNEVEN_PIXEL_CV = 0.15      # 눈금 간격(픽셀)이 이 정도 이하로 일정하고
UNEVEN_VALUE_CV = 0.25      # 눈금 숫자 간격이 이 이상 들쭉날쭉하면 불균등 눈금


def _uneven_ticks(ticks):
    """눈금이 화면에서는 같은 간격인데 숫자 간격은 다르면 불균등 눈금."""
    if len(ticks) < settings.MIN_TICKS:
        return None
    pos = np.array([t.y for t in ticks], float)
    val = np.array([t.value for t in ticks], float)
    dp, dv = np.diff(pos), -np.diff(val)          # 위에서 아래로 정렬: 값은 줄어들어야 함
    if np.any(dp <= 0) or np.any(dv <= 0):
        return None
    pcv = dp.std() / dp.mean()
    vcv = dv.std() / dv.mean()
    if pcv <= UNEVEN_PIXEL_CV and vcv >= UNEVEN_VALUE_CV:
        steps = ", ".join(format_value(x) for x in sorted(val))
        return f"눈금이 화면에서는 같은 간격인데 숫자 간격이 서로 다릅니다 ({steps})."
    return None


def _ratio_check(bars, labels, baseline_y):
    """축 없이 표기값만으로 판정: 막대 높이가 숫자에 비례하는지 확인 (Lie Factor)."""
    pairs = [(baseline_y - y, label.value) for (_, y, _, _), label in zip(bars, labels)
             if label is not None and label.value > 0 and baseline_y - y > 0]
    if len(pairs) < 2:
        return None, "표기값을 읽은 막대가 2개 미만입니다."
    h = np.array([p[0] for p in pairs], float)
    v = np.array([p[1] for p in pairs], float)
    k = h / v
    err = np.abs(k / np.median(k) - 1)
    if err.max() <= RATIO_TOLERANCE:
        return "정상", f"{len(pairs)}개 막대의 높이 비율이 표기값 비율과 {RATIO_TOLERANCE:.0%} 안에서 일치합니다."
    lie = (h.max() / h.min()) / (v.max() / v.min())
    if len(pairs) >= 3:
        a, b = np.polyfit(v, h, 1)
        resid = np.abs(h - (a * v + b)).max() / (h.max() - h.min() + 1e-9)
        zero = -b / a if a > 0 else None
        if a > 0 and b < 0 and resid <= RATIO_TOLERANCE and zero is not None and zero > 0.05 * v.min():
            return "Y축절단", (f"막대 높이가 숫자에 비례하지 않고, 약 {format_value(zero)}에서 시작한 것처럼 그려졌습니다 "
                               f"(Lie Factor {lie:.2f}).")
    worst = int(err.argmax())
    return "막대비례", f"막대 높이 비율이 표기값 비율과 최대 {err.max():.0%} 다릅니다 (Lie Factor {lie:.2f})."


def analyze_chart(bars, tokens):
    """OCR 위치와 막대 픽셀 좌표로 두 검사를 독립적으로 계산한다."""
    if not bars:
        read = tuple(
            token["text"] for token in tokens
            if token["score"] >= settings.OCR_MIN_CONFIDENCE
            and _NUMBER.fullmatch(unicodedata.normalize("NFKC", token["text"]).strip().replace("−", "-"))
        )
        hold = Verdict("hold", "막대 꼭대기와 공통 밑선의 위치를 확인할 수 없습니다.")
        return Report((), (), None, (), hold, hold, read)
    bars = tuple(sorted(bars))
    bottoms = [y + h for _, y, _, h in bars]
    baseline_y = median(bottoms)
    numbers, annotations = _numbers(tokens, bars)
    ticks, labels = _assign_numbers(numbers, annotations, bars, baseline_y)
    fitted, reason = _fit_axis(ticks)
    estimates = [None] * len(bars)
    if fitted is None:
        uneven = _uneven_ticks(ticks)
        if uneven:
            flag = Verdict("flag", uneven)
            return Report(ticks, labels, None, tuple(estimates), Verdict("hold", reason), flag, (), "불균등눈금", uneven)
        verdict, why = _ratio_check(bars, labels, baseline_y)
        hold = Verdict("hold", reason)
        if verdict is None:
            return Report(ticks, labels, None, tuple(estimates), hold, hold, (), "보류", why)
        state = "ok" if verdict == "정상" else "flag"
        trunc = Verdict(state if verdict in ("정상", "Y축절단") else "hold", why if verdict != "막대비례" else reason)
        mism = Verdict(state if verdict in ("정상", "막대비례") else "hold", why if verdict != "Y축절단" else reason)
        return Report(ticks, labels, None, tuple(estimates), trunc, mism, (), verdict, why)

    slope, intercept, spacing, interval, unit = fitted

    def within_ticks(y):
        extra = spacing * settings.MAX_EXTRAPOLATION_INTERVAL
        return ticks[0].y - extra <= y <= ticks[-1].y + extra

    baseline = None
    baseline_spread = max(settings.BASELINE_MAX_SPREAD_PIXELS, spacing * settings.BASELINE_MAX_SPREAD_INTERVAL)
    if max(bottoms) - min(bottoms) > baseline_spread or not within_ticks(baseline_y):
        truncated = Verdict("hold", "공통 막대 밑선 위치가 불분명하거나 읽힌 눈금에서 너무 멉니다.")
    else:
        baseline = float(slope * baseline_y + intercept)
        tolerance = max(abs(slope) * settings.EDGE_TOLERANCE_PIXELS,
                        interval * settings.BASELINE_TOLERANCE_INTERVAL)
        state = "flag" if abs(baseline) > tolerance else "ok"
        truncated = Verdict(
            state, f"막대 밑선의 환산값은 {format_value(baseline, unit)}이며 0 기준 허용 오차는 {format_value(tolerance, unit)}입니다."
        )

    mismatches = []
    skipped = []
    for i, ((_, y, _, _), label) in enumerate(zip(bars, labels), 1):
        if not within_ticks(y):
            skipped.append(f"{i}번 꼭대기가 눈금 범위를 벗어남")
            continue
        estimate = float(slope * y + intercept)
        estimates[i - 1] = estimate
        if label is None:
            skipped.append(f"{i}번 표기값 미인식")
            continue
        if label.unit != unit:
            skipped.append(f"{i}번과 Y축의 단위가 다르거나 불명확함")
            continue
        tolerance = max(interval * settings.HEIGHT_TOLERANCE_INTERVAL,
                        abs(slope) * settings.EDGE_TOLERANCE_PIXELS,
                        abs(label.value) * settings.HEIGHT_TOLERANCE_RELATIVE)
        if abs(label.value - estimate) > tolerance:
            mismatches.append(f"{i}번 표기값 {format_value(label.value, unit)} / 높이 환산값 {format_value(estimate, unit)}")
    if mismatches:
        detail = ", ".join(mismatches)
        if skipped:
            detail += " · 보류 " + ", ".join(skipped)
        mismatch = Verdict("flag", f"{detail}에서 비교 결과에 차이가 있습니다.")
    elif skipped:
        mismatch = Verdict("hold", ", ".join(skipped) + " 때문에 모든 막대를 비교할 수 없습니다.")
    else:
        mismatch = Verdict("ok", f"{len(bars)}개 막대의 표기값이 높이 환산값과 허용 오차 안에서 일치합니다.")
    if truncated.state == "flag":
        verdict, why = "Y축절단", truncated.reason
    elif mismatch.state == "flag":
        verdict, why = "막대비례", mismatch.reason
    elif "ok" in (truncated.state, mismatch.state):
        verdict, why = "정상", truncated.reason if truncated.state == "ok" else mismatch.reason
    else:
        verdict, why = _ratio_check(bars, labels, baseline_y)
        verdict = verdict or "보류"
    return Report(ticks, labels, baseline, tuple(estimates), truncated, mismatch, (), verdict, why)
