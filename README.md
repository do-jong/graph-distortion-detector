# 뉴스·방송 그래프 왜곡 탐지 AI (인공지능 4조)

그래프 이미지를 올리면 막대그래프·원그래프를 찾아 숫자를 읽고 왜곡 여부를 판정하는 시연 웹페이지입니다.

- 그래프 탐지: Faster R-CNN (ResNet50-FPN), 팀 학습 가중치 `faster_rcnn_graph.pt`
- 숫자 인식: PaddleOCR PP-OCRv5 (mobile det + Korean rec)
- 판정: OpenCV로 막대 높이·원 조각 크기를 재서 축 시작값, 높이 불일치, 원 비율을 검사

구성
- `app.py`: Streamlit 화면
- `model/`: 팀원 모델 코드 (판정규칙 v3 추가: chart_analysis.py, modeling/v2.py)
- `weights_parts/`: GitHub 용량 제한 때문에 나눈 가중치. 실행 시 `model/weights/`에 합치고 지문(sha256)을 검사
- `examples/`: 예시 그래프

실행: `pip install -r requirements.txt` 후 `streamlit run app.py`
