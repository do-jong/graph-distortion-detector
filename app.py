# 뉴스·방송 그래프 왜곡 탐지 AI - 시연 웹페이지 (4조)
# 실행: streamlit run app.py
import os, glob, io
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

st.set_page_config(page_title="그래프 왜곡 탐지 AI", page_icon="📊", layout="wide")
# 오른쪽 위 수영·자전거 로딩 애니메이션 숨기기 (대신 '분석 중...' 표시가 나옴)
st.markdown('<style>[data-testid="stStatusWidget"]{visibility:hidden;height:0;}</style>',
            unsafe_allow_html=True)

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
EXAMPLES = os.path.join(HERE, "examples")

NAMES = {0: "정상", 1: "Y축 절단", 2: "막대·도형 비례 왜곡", 3: "원그래프 비율 왜곡", 4: "불균등 눈금", -1: "판정 보류"}
COLORS = {0: "#1E8E3E", 1: "#D93025", 2: "#D93025", 3: "#D93025", 4: "#D93025", -1: "#80868B"}
BOX = {"bar": (255, 0, 170), "y_tick": (255, 127, 14), "value_label": (44, 160, 44),
       "x_tick": (148, 103, 189), "pie": (214, 39, 40), "point": (23, 190, 207)}
BOX_KR = {"bar": "막대", "y_tick": "세로축 눈금", "value_label": "값 숫자", "x_tick": "가로축 이름", "pie": "원그래프", "point": "꺾은선 점"}


def join_parts():
    """깃허브 업로드 용량(25MB) 때문에 나눠 올린 모델 파일을 하나로 합친다"""
    for name in ["bar_model.onnx", "chart_model.onnx"]:
        out = os.path.join(MODELS, name)
        if os.path.exists(out):
            continue
        parts = sorted(glob.glob(out + ".part*"))
        with open(out + ".tmp", "wb") as f:
            for p in parts:
                f.write(open(p, "rb").read())
        os.replace(out + ".tmp", out)


@st.cache_resource(show_spinner="AI 모델을 불러오는 중입니다 (처음 한 번만 30초 정도 걸립니다)")
def load():
    join_parts()
    from detect_onnx import Detector
    from judge2 import OCR
    return Detector(os.path.join(MODELS, "bar_model.onnx"), os.path.join(MODELS, "chart_model.onnx")), OCR()


def analyze(img, det, ocr):
    from judge2 import judge
    dets = det(img)
    pred, why, info = judge(img, dets, ocr)
    rows = []
    for c, b in dets:
        if c in ("y_tick", "value_label"):
            v, txt = ocr.read(img, b, short=(c == "y_tick")) if c == "y_tick" else ocr.read(img, b)
            rows.append({"종류": BOX_KR[c], "읽은 글자": txt, "숫자": v, "x": round((b[0] + b[2]) / 2), "y": round((b[1] + b[3]) / 2)})
    return pred, why, dets, pd.DataFrame(rows)


def draw(img, dets):
    im = img.copy(); d = ImageDraw.Draw(im)
    w = max(2, round(min(im.size) / 250))
    for c, (x0, y0, x1, y1) in dets:
        d.rectangle([x0, y0, x1, y1], outline=BOX[c], width=w)
    return im


# ---------------- 화면 ----------------
st.title("📊 뉴스·방송 그래프 왜곡 탐지 AI")
st.caption("인공지능 4조 · 그래프 이미지를 올리면 AI가 막대·눈금·숫자를 찾아 읽고, 판정 기준에 따라 왜곡 여부를 알려줍니다.")

with st.expander("판정 기준 보기"):
    st.markdown(
        "- **정상**: 숫자와 그림 크기가 맞는 그래프\n"
        "- **Y축 절단**: 막대그래프의 세로축이 0이 아닌 값에서 시작 (꺾은선그래프는 대상 아님)\n"
        "- **막대·도형 비례 왜곡**: 막대 길이가 적힌 숫자 비율과 다름\n"
        "- **원그래프 비율 왜곡**: 조각 크기가 적힌 %와 다르거나, %를 다 더해도 100이 아님\n"
        "- **불균등 눈금**: 눈금 칸 간격은 같은데 숫자 간격이 다름\n"
        "- **판정 보류**: 글자가 작거나 그래프 요소를 충분히 찾지 못한 경우"
    )

left, right = st.columns([1, 1.25], gap="large")

with left:
    st.subheader("1. 그래프 올리기")
    up = st.file_uploader("PNG·JPG 이미지를 끌어다 놓거나 눌러서 선택하세요", type=["png", "jpg", "jpeg", "webp"])
    ex_files = sorted(glob.glob(os.path.join(EXAMPLES, "*.png")))
    ex_names = ["(예시 선택 안 함)"] + [os.path.splitext(os.path.basename(f))[0][3:].replace("_", " ") for f in ex_files]
    pick = st.selectbox("또는 예시 그래프로 해보기", ex_names)

    img = None
    if up is not None:
        img = Image.open(io.BytesIO(up.read())).convert("RGB")
    elif pick != ex_names[0]:
        img = Image.open(ex_files[ex_names.index(pick) - 1]).convert("RGB")
    if img is not None:
        st.image(img, caption="입력 그래프", width="stretch")

with right:
    st.subheader("2. 판정 결과")
    if img is None:
        st.info("왼쪽에서 그래프를 올리거나 예시를 고르면 여기에 결과가 나옵니다.")
    else:
        det, ocr = load()
        with st.spinner("분석 중..."):
            pred, why, dets, table = analyze(img, det, ocr)
        st.markdown(
            f"<div style='padding:18px 22px;border-radius:12px;background:{COLORS[pred]}14;border:2px solid {COLORS[pred]}'>"
            f"<div style='font-size:15px;color:#555'>판정</div>"
            f"<div style='font-size:34px;font-weight:800;color:{COLORS[pred]}'>{NAMES[pred]}</div>"
            f"<div style='font-size:17px;margin-top:6px'>{why}</div></div>",
            unsafe_allow_html=True,
        )
        st.write("")
        st.image(draw(img, dets), caption="AI가 찾은 위치", width="stretch")
        found = {k: sum(1 for c, _ in dets if c == k) for k in BOX}
        st.markdown(" · ".join(
            f"<span style='color:rgb{BOX[k]};font-weight:700'>■</span> {BOX_KR[k]} {n}개" for k, n in found.items() if n),
            unsafe_allow_html=True)
        with st.expander("AI가 읽은 숫자 보기"):
            if len(table):
                st.dataframe(table.sort_values(["종류", "y"]), hide_index=True, width="stretch")
            else:
                st.write("읽은 숫자가 없습니다.")

st.divider()
st.caption("학습 데이터: KOSIS 실제 통계로 만든 그래프 2,100장 · 탐지: YOLO11s · 글자 인식: RapidOCR · "
           "작은 글씨나 그림이 섞인 인포그래픽은 판정을 보류할 수 있습니다.")
