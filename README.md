# 뉴스·방송 그래프 왜곡 탐지 AI (4조)

그래프 이미지를 올리면 AI(YOLO11s)가 막대·눈금·숫자·원그래프를 찾고, 글자 인식(RapidOCR)으로 숫자를 읽은 뒤
판정 기준에 따라 정상 / Y축 절단 / 막대·도형 비례 왜곡 / 원그래프 비율 왜곡 / 불균등 눈금 / 판정 보류를 알려줍니다.

- app.py : 웹페이지
- detect_onnx.py : YOLO 탐지 (onnxruntime)
- judge2.py, judge.py, ocr2.py : 판정 규칙과 글자 인식
- models/ : 모델 파일 (깃허브 용량 제한 때문에 나눠 올림, 실행할 때 자동으로 합쳐짐)
- examples/ : 예시 그래프

로컬 실행: pip install -r requirements.txt 후 streamlit run app.py
