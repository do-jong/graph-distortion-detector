# 뉴스·방송 그래프 왜곡 탐지 AI - 시연 웹페이지 (4조)
# 판정 모델: 팀원 최종 모델 (Faster R-CNN 그래프 탐지 + PaddleOCR 숫자 인식 + OpenCV 판정)
# 모델 코드는 model/ 폴더에 원본 그대로 두고, 이 파일은 화면만 담당한다.
import glob
import os
import sys

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

st.set_page_config(page_title="그래프 왜곡 탐지 AI", page_icon="📊", layout="wide")
st.markdown('<style>[data-testid="stStatusWidget"]{visibility:hidden;height:0;}</style>',
            unsafe_allow_html=True)

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "model")
PARTS = os.path.join(HERE, "weights_parts")
EXAMPLES = os.path.join(HERE, "examples")
# 막대·원그래프 예시만 (팀원 모델 판정 범위)
EXAMPLE_FILES = ["01_뉴스예시_분기판매실적.png", "02_막대_정상.png", "03_막대_Y축절단.png", "04_막대_비례왜곡.png",
                 "05_원그래프_정상.png", "06_원그래프_비율왜곡.png", "09_정부보도자료_중소기업수출.png",
                 "10_정부보도자료_기초연구예산.png"]

FLAG, OK, HOLD = "가능성 있음", "이상 없음", "판단 보류"
VERDICT_KR = {"Y축절단": "Y축 절단", "막대비례": "막대·도형 비례 왜곡", "불균등눈금": "불균등 눈금"}
RED, GREEN, GRAY = "#D93025", "#1E8E3E", "#80868B"
KIND_KR = {"bar": "막대그래프", "pie": "원그래프"}


def join_weights():
    """GitHub 용량 제한 때문에 나눠 올린 가중치를 원래 파일로 합친다 (팀원 코드가 지문으로 검증)."""
    target = os.path.join(MODEL_DIR, "weights", "faster_rcnn_graph.pt")
    if os.path.isfile(target):
        return
    os.makedirs(os.path.dirname(target), exist_ok=True)
    tmp = target + ".tmp"
    with open(tmp, "wb") as out:
        for part in sorted(glob.glob(os.path.join(PARTS, "faster_rcnn_graph.pt.part*"))):
            with open(part, "rb") as f:
                out.write(f.read())
    os.replace(tmp, target)


@st.cache_resource(show_spinner="모델을 불러오는 중입니다... (처음 한 번은 1~2분 걸릴 수 있습니다)")
def load_model():
    join_weights()
    if MODEL_DIR not in sys.path:
        sys.path.insert(0, MODEL_DIR)
    from modeling.inference import GraphRecognizer
    return GraphRecognizer()


def summarize(result):
    """팀원 모델의 검사 결과를 발표용 5개 클래스 이름으로 정리한다."""
    graphs = result["graphs"]
    if not graphs:
        return "판정 대상 아님", GRAY, "막대그래프나 원그래프를 찾지 못했습니다. 이 모델은 막대·원그래프만 판정합니다."
    flags, holds, oks = [], [], []
    for item in result["distortion"]:
        if item["kind"] == "bar" and "verdict" in item:   # 막대그래프는 판정규칙(v3)의 최종 판정을 사용
            v, why = item["verdict"], item.get("verdict_reason", "")
            if v in VERDICT_KR:
                flags.append((VERDICT_KR[v], why))
            elif v == "정상":
                oks.append(why)
            else:
                holds.append(why)
            continue
        for name, label, reason in item["checks"]:
            if label == FLAG:
                if item["kind"] == "pie":
                    cls = "원그래프 비율 왜곡"
                elif name == "축 시작값":
                    cls = "Y축 절단"
                else:
                    cls = "막대·도형 비례 왜곡"
                flags.append((cls, reason))
            elif label == HOLD:
                holds.append(reason)
    if flags:
        names = list(dict.fromkeys(c for c, _ in flags))
        return " · ".join(names), RED, " / ".join(dict.fromkeys(r for _, r in flags))
    if holds:
        return "판정 보류", GRAY, " / ".join(dict.fromkeys(h for h in holds if h)) or "판정에 필요한 숫자를 충분히 읽지 못했습니다."
    return "정상", GREEN, " / ".join(dict.fromkeys(o for o in oks if o)) or "축 시작값, 높이 비율, 조각 크기에서 이상을 찾지 못했습니다."


def draw(img, result):
    out = img.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    w = max(2, round(max(out.size) / 300))
    for g in result["graphs"]:
        d.rectangle(g["box"], outline=(255, 0, 170), width=w)
    for n in result["numbers"]:
        d.rectangle([round(v) for v in n["box"]], outline=(44, 160, 44), width=max(1, w - 1))
    return out


def card(title, color, reason):
    st.markdown(
        f"""<div style="border:2px solid {color};border-radius:10px;padding:14px 18px;background:{color}11">
        <div style="font-size:13px;color:#555">판정</div>
        <div style="font-size:30px;font-weight:800;color:{color};margin:2px 0 6px">{title}</div>
        <div style="font-size:15px;color:#333">{reason}</div></div>""",
        unsafe_allow_html=True)


st.title("📊 뉴스·방송 그래프 왜곡 탐지 AI")
st.caption("인공지능 4조 · 그래프 사진을 올리면 AI가 그래프 위치와 숫자를 찾아 읽고, 판정 기준에 따라 왜곡 여부를 알려줍니다.")
with st.expander("판정 기준 보기"):
    st.markdown(
        "- **Y축 절단**: 막대그래프 세로축이 0이 아닌 값에서 시작\n"
        "- **막대·도형 비례 왜곡**: 막대 높이 비율이 적힌 숫자 비율과 다름\n"
        "- **원그래프 비율 왜곡**: 적힌 %의 합이 100이 아니거나, 조각 크기가 적힌 %와 다름\n"
        "- **불균등 눈금**: 눈금이 화면에서는 같은 간격인데 숫자 간격이 서로 다름\n"
        "- **판정 대상**: 막대그래프와 원그래프 (꺾은선 등 다른 그래프는 판정하지 않음)")

left, right = st.columns([1, 1.25], gap="large")
with left:
    st.subheader("1. 그래프 올리기")
    up = st.file_uploader("PNG·JPG 이미지를 끌어다 놓거나 눌러서 선택하세요", type=["png", "jpg", "jpeg", "webp"])
    files = [f for f in EXAMPLE_FILES if os.path.isfile(os.path.join(EXAMPLES, f))]
    pick = st.selectbox("또는 예시 그래프로 해보기", ["(예시 선택 안 함)"] + [os.path.splitext(f)[0][3:].replace("_", " ") for f in files])
    img = None
    if up is not None:
        img = Image.open(up)
    elif pick != "(예시 선택 안 함)":
        img = Image.open(os.path.join(EXAMPLES, files[[os.path.splitext(f)[0][3:].replace("_", " ") for f in files].index(pick)]))
    if img is not None:
        st.image(img, caption="입력 그래프", width="stretch")

with right:
    st.subheader("2. 판정 결과")
    if img is None:
        st.info("왼쪽에서 그래프를 올리거나 예시를 고르면 여기에 결과가 나옵니다.")
    else:
        model = load_model()
        with st.spinner("분석 중..."):
            rgb = np.asarray(img.convert("RGB"))
            result = model.predict_bgr(np.ascontiguousarray(rgb[:, :, ::-1]))
        card(*summarize(result))
        st.write("")
        st.image(draw(img, result), caption="AI가 찾은 위치 (분홍: 그래프, 초록: 읽은 숫자)", width="stretch")
        rows = []
        for item in result["distortion"]:
            for name, label, reason in item["checks"]:
                rows.append({"그래프": f"{item['graph']}번 {KIND_KR.get(item['kind'], item['kind'])}", "검사": name,
                             "결과": label, "근거": reason})
        if rows:
            st.markdown("**검사 항목별 결과**")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if result["numbers"]:
            with st.expander(f"읽은 숫자 {len(result['numbers'])}개 보기"):
                st.write(", ".join(n["text"] for n in result["numbers"]))

st.divider()
st.caption("모델: Faster R-CNN(ResNet50-FPN) 그래프 탐지 · PaddleOCR PP-OCRv5 숫자 인식 · OpenCV 막대·원 측정 판정 · CPU에서 실행되어 한 장에 수 초가 걸릴 수 있습니다.")
