# 5개 클래스 판정: 그래프 종류를 먼저 나누고(원/막대/꺾은선) 종류별 규칙 적용
# 0 정상 / 1 Y축 절단 / 2 막대 비례 왜곡 / 3 원그래프 비율 왜곡 / 4 불균등 눈금 / -1 판정 보류
import numpy as np
from judge import judge as judge_bar, OCR

NAMES = {0: "정상", 1: "Y축 절단", 2: "막대 비례 왜곡", 3: "원그래프 비율 왜곡", 4: "불균등 눈금", -1: "판정 보류"}
UNEVEN_RATIO = 1.3    # 눈금 한 칸이 나타내는 값이 칸마다 30% 넘게 다르면 불균등
PIE_REL, PIE_ABS = 0.10, 2.0   # 조각 각도 비율과 표기 %의 차이: 상대 10%, 절대 2%p를 둘 다 넘으면 왜곡
PIE_SUM_TOL = 1.5     # 표기 % 합이 100에서 1.5%p 넘게 벗어나면 왜곡

def read_ticks(img, dets, ocr):
    tv = []
    tb = [b for c, b in dets if c == "y_tick"]
    if tb:   # 세로축 눈금은 한 줄로 서 있으므로 그 줄에서 벗어난 것(그래프 안 숫자)은 버림
        xr = np.median([b[2] for b in tb]); wd = np.median([b[2] - b[0] for b in tb])
        tb = [b for b in tb if abs(b[2] - xr) <= max(8, wd)]
    for b in tb:
        v, _ = ocr.read(img, b, short=True)
        if v is not None: tv.append(((b[1] + b[3]) / 2, v))
    tv.sort(key=lambda t: -t[0])            # 아래(픽셀 큼) -> 위
    out = []
    for p, v in tv:                          # 같은 위치에서 두 번 읽힌 것 제거
        if out and abs(out[-1][0] - p) < 3: continue
        out.append((p, v))
    return out

def step_ratio(tv):
    """눈금 칸마다 (값 차이 / 픽셀 차이)의 최대/최소 비"""
    r = []
    for (p0, v0), (p1, v1) in zip(tv, tv[1:]):
        dp = p0 - p1; dv = v1 - v0
        if dp <= 0 or dv <= 0: return None   # 위로 갈수록 값이 커지지 않으면 읽기 오류로 봄
        r.append(dv / dp)
    return max(r) / min(r) if r else None

def uneven(tv):
    """눈금이 3개 이상 읽혔고, 하나를 빼도 고르게 되지 않으면 불균등 (OCR 한 개 오류에 흔들리지 않도록)"""
    if len(tv) < 4: return None       # 눈금 4개 이상 읽혀야 판단 (하나 잘못 읽어도 버틸 수 있게)
    q = step_ratio(tv)
    if q is None:
        if len(tv) < 4: return None
        for k in range(len(tv)):
            q2 = step_ratio(tv[:k] + tv[k + 1:])
            if q2 is not None and q2 <= UNEVEN_RATIO: return None
        return None
    if q <= UNEVEN_RATIO: return False
    if len(tv) >= 4:
        for k in range(len(tv)):
            q2 = step_ratio(tv[:k] + tv[k + 1:])
            if q2 is not None and q2 <= UNEVEN_RATIO: return False   # 눈금 하나만 튀면 OCR 오류로 보고 넘어감
    return True

def judge_pie(img, pie, vlabs, ocr):
    a = np.asarray(img.convert("RGB")).astype(int); H, W, _ = a.shape
    x0, y0, x1, y1 = pie; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; R = min(x1 - x0, y1 - y0) / 2
    # 테두리 근처 원을 한 바퀴 돌며 색이 바뀌는 곳 = 조각 경계
    N = 1440; th = np.arange(N) / N * 2 * np.pi
    rr = 0.9 * R
    xs = np.clip((cx + rr * np.cos(th)).astype(int), 0, W - 1); ys = np.clip((cy - rr * np.sin(th)).astype(int), 0, H - 1)
    col = a[ys, xs]
    bx, by = int(np.clip(x0 + 0.04 * R, 0, W - 1)), int(np.clip(y0 + 0.04 * R, 0, H - 1))
    bg = a[by, bx]                                            # 원을 감싼 네모의 모서리 = 배경색
    isbg = np.abs(col - bg).sum(1) < 40
    seg = np.full(N, -1); cols = []
    for i in range(N):            # 같은 색은 한 조각 (글자가 원을 가로질러 끊겨도 다시 이어 붙임)
        if isbg[i]: continue
        for k, c in enumerate(cols):
            if np.abs(col[i] - c).sum() < 60: seg[i] = k; break
        else:
            cols.append(col[i].copy()); seg[i] = len(cols) - 1
    ids, cnt = np.unique(seg[seg >= 0], return_counts=True)
    keep = ids[cnt >= N / 360 * 1.5]                          # 1.5도 미만은 경계선 흔적
    seg = np.where(np.isin(seg, keep), seg, -1)
    tot = (seg >= 0).sum()
    if len(keep) < 2 or tot == 0: return -1, "원그래프 조각을 나누지 못함", {}
    frac = {k: (seg == k).sum() / tot * 100 for k in keep}
    # 숫자 읽고 위치(각도)로 조각과 짝짓기
    labs = []
    for b in vlabs:
        v, _ = ocr.read(img, b)
        if v is None or v <= 0 or v > 100: continue
        bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        ang = np.arctan2(cy - by, bx - cx) % (2 * np.pi); i = int(ang / (2 * np.pi) * N) % N
        k = seg[i]
        if k < 0:                         # 글자가 경계 위에 있으면 바로 옆 조각 (3도 안쪽만)
            for d in range(1, 13):
                for j in (i + d, i - d):
                    if seg[j % N] >= 0: k = seg[j % N]; break
                if k >= 0: break
        if k >= 0 and frac[k] < 1.5 and v >= 3:   # 글자가 원 테두리에 걸려 생긴 가짜 조각이면 가까운 진짜 조각으로
            k = -1
            for d in range(1, 120):
                for j in (i + d, i - d):
                    kk = seg[j % N]
                    if kk >= 0 and frac[kk] >= 1.5: k = kk; break
                if k >= 0: break
        if v < 2: k = -1                  # 2% 미만 조각은 너무 가늘어 각도를 재지 않고 합계 확인에만 씀
        labs.append((v, k))
    info = {"slices": len(keep), "labels": len(labs)}
    if len(labs) < 2: return -1, "원그래프 숫자를 충분히 읽지 못함", info
    s = sum(v for v, _ in labs); info["sum"] = round(s, 1)
    if len(labs) >= len(keep) and abs(s - 100) > PIE_SUM_TOL:
        return 3, f"표기된 비율의 합이 {s:.1f}%", info
    worst = 0; wv = None
    for v, k in labs:
        if k < 0: continue
        f = frac[k]; e = abs(f - v)
        if e > PIE_ABS and e / v > PIE_REL and e > worst: worst = e; wv = (v, f)
    if wv:
        return 3, f"{wv[0]:g}%라고 적힌 조각이 실제로는 {wv[1]:.1f}% 크기", info
    return 0, "조각 크기가 표기 비율과 일치", info

def judge(img, dets, ocr):
    kinds = [c for c, _ in dets]
    pies = [b for c, b in dets if c == "pie"]
    nbar, npt = kinds.count("bar"), kinds.count("point")
    pie = max(pies, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if pies else None
    if pie is not None:   # 원 밖에 막대가 2개 이상 있으면 막대그래프 (바퀴 같은 둥근 그림을 원그래프로 착각하지 않게)
        out = [b for c, b in dets if c == "bar" and not (pie[0] <= (b[0] + b[2]) / 2 <= pie[2] and pie[1] <= (b[1] + b[3]) / 2 <= pie[3])]
        if len(out) >= 2: pie = None
    if pie is not None:
        return judge_pie(img, pie, [b for c, b in dets if c == "value_label"], ocr)
    tv = read_ticks(img, dets, ocr)
    u = uneven(tv)
    if u:
        return 4, "세로축 눈금 간격과 숫자 간격이 맞지 않음 (" + ", ".join(f"{v:g}" for _, v in tv) + ")", {"ticks": len(tv)}
    if nbar >= 2 and nbar >= npt:
        return judge_bar(img, dets, ocr)
    if npt >= 2:
        return 0, "꺾은선그래프: 눈금 간격 정상 (꺾은선은 Y축 절단 대상 아님)", {"ticks": len(tv)}
    return -1, "그래프 요소를 충분히 찾지 못함", {}
