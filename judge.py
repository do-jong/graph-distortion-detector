# 막대그래프 왜곡 판정: YOLO11s(막대·눈금·숫자 위치) + OCR(숫자 읽기) + 판정 규칙
# 결과: 0 정상 / 1 Y축 절단 / 2 막대 비례 왜곡 / -1 판정 보류
import re, numpy as np
from PIL import Image

REL_TOL = 0.05      # 상대오차 5% (2차 발표 판정 기준)
AXIS_TOL = 0.01     # 기준선 값이 최대 눈금의 1%를 넘으면 0이 아닌 곳에서 시작한 것으로 봄
NAMES = {0: "정상", 1: "Y축 절단", 2: "막대 비례 왜곡", -1: "판정 보류"}

_num = re.compile(r"-?\d[\d,]*\.?\d*")
def to_num(s):
    m = _num.search(s.replace(" ", ""))
    if not m: return None
    try: return float(m.group().replace(",", ""))
    except ValueError: return None

class OCR:
    """PaddleOCR(PP-OCR) 모델을 ONNX로 돌리는 RapidOCR. 본인 PC에서는 PaddleOCR로 바꿔 써도 같은 역할"""
    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR
        import ocr2
        self.eng = RapidOCR(); self._read = ocr2.read
    def read(self, img, box, short=False):
        return self._read(self.eng, img, box, short=short)

def judge(img, dets, ocr):
    """dets: [(cls_name, (x0,y0,x1,y1))]  img: PIL 이미지"""
    bars = sorted([b for c, b in dets if c == "bar"], key=lambda b: b[0])
    ticks = [b for c, b in dets if c == "y_tick"]
    vlabs = [b for c, b in dets if c == "value_label"]
    info = {"bars": len(bars), "ticks": len(ticks), "value_labels": len(vlabs)}
    if len(bars) < 2:
        return -1, "막대를 2개 이상 찾지 못함", info
    base_px = float(np.median([b[3] for b in bars]))          # 막대 아래쪽 = 기준선
    heights = [base_px - b[1] for b in bars]
    # 1) 세로축 눈금 읽기 -> 픽셀과 값의 관계(직선) 구하기
    tv = []
    for b in ticks:
        v, _ = ocr.read(img, b)
        if v is not None: tv.append(((b[1] + b[3]) / 2, v))
    axis = None
    if len(tv) >= 2:
        ys = np.array([t[0] for t in tv]); vs = np.array([t[1] for t in tv])
        A = np.vstack([ys, np.ones_like(ys)]).T
        (a, c), res, *_ = np.linalg.lstsq(A, vs, rcond=None)
        pred = A @ np.array([a, c]); span = vs.max() - vs.min()
        if a < 0 and span > 0 and np.max(np.abs(pred - vs)) <= 0.02 * span + 1e-9:   # 눈금이 고르게 읽혔을 때만 사용
            axis = (a, c)
    info["axis_read"] = axis is not None
    # 2) 막대 위 숫자 읽기 -> 막대와 짝짓기
    vals = [None] * len(bars)
    for b in vlabs:
        cx = (b[0] + b[2]) / 2
        for i, bb in enumerate(bars):
            if bb[0] - 2 <= cx <= bb[2] + 2:
                v, _ = ocr.read(img, b); vals[i] = v; break
    info["values"] = vals
    # Class 1: 기준선 값이 0보다 큼
    if axis is not None:
        a, c = axis
        start = a * base_px + c
        top = max(t[1] for t in tv)
        info["axis_start"] = round(float(start), 4)
        if start > AXIS_TOL * top:
            return 1, f"세로축이 {start:.4g}부터 시작", info
    # Class 2: 표기 숫자와 막대 길이 비교
    pairs = [(h, v) for h, v in zip(heights, vals) if v is not None and v > 0]
    if axis is not None and pairs:
        a, c = axis
        errs = [abs((-a * h) - v) / v for h, v in pairs]   # 눈금으로 환산한 막대 값 vs 표기 값 (기준선 0)
        info["max_err"] = round(float(max(errs)), 3)
        if max(errs) > REL_TOL:
            return 2, f"표기 숫자와 막대 길이 오차 최대 {max(errs)*100:.0f}%", info
        return 0, "눈금·숫자·막대 길이 일치", info
    if len(pairs) >= 2:   # 눈금이 없으면 가장 긴 막대 기준 비례 비교
        ref_h, ref_v = max(pairs, key=lambda p: p[0])
        errs = [abs((h / ref_h) - (v / ref_v)) / (v / ref_v) for h, v in pairs]
        info["max_err"] = round(float(max(errs)), 3)
        if max(errs) <= REL_TOL:
            return 0, "막대 길이 비율이 숫자와 일치", info
        # 막대 길이 = k × (숫자 - a) 로 회귀: 모든 막대가 한 직선에 맞고 a > 0 이면 축을 a부터 자른 것
        if len(pairs) >= 3:
            hs = np.array([p[0] for p in pairs]); vs = np.array([p[1] for p in pairs])
            k, b = np.polyfit(vs, hs, 1)
            if k > 0:
                a = -b / k
                fit = np.max(np.abs(k * (vs - a) - hs)) / hs.max()
                info["a_start"] = round(float(a), 4); info["fit_err"] = round(float(fit), 3)
                if fit <= 0.03 and a > AXIS_TOL * vs.max():
                    return 1, f"막대 길이로 역산한 세로축 시작값 약 {a:.4g} (0이 아님)", info
        return 2, f"막대 길이 비율이 숫자 비율과 최대 {max(errs)*100:.0f}% 다름", info
    if axis is not None:
        return 0, "세로축이 0부터 시작 (막대 숫자 없음)", info
    return -1, "눈금과 막대 숫자를 충분히 읽지 못함", info
