"""PaddleOCR CPU inference and the child process entry point."""

import contextlib
import json
import os
from pathlib import Path
import struct
import sys
import traceback

import cv2
import numpy as np


def load_engine(progress):
    progress("importing")
    local_data = Path(os.environ.get("LOCALAPPDATA", Path.home()))
    cache = os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(local_data / "GraphScreenDetector" / "ocr-cache"))
    # Paddle CPU의 네이티브 파일 로더가 Windows의 비ASCII 모델 경로를 열지 못할 수 있다.
    if os.name == "nt" and not cache.isascii():
        raise ValueError("PADDLE_PDX_CACHE_HOME을 쓰기 가능한 영문 경로로 지정해 주세요.")
    os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "BOS")
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    from paddleocr import PaddleOCR

    progress("loading")
    return PaddleOCR(
        device="cpu",
        enable_mkldnn=False,
        cpu_threads=2,
        text_detection_model_name="PP-OCRv5_mobile_det",
        text_recognition_model_name="korean_PP-OCRv5_mobile_rec",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )


def recognize(engine, image):
    tokens = []
    height, width = image.shape[:2]
    scale = min(2.0, max(1.0, 1100 / max(height, width)))
    if scale > 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    for result in engine.predict(image, text_det_limit_side_len=1536, text_det_limit_type="max"):
        for text, score, polygon in zip(result["rec_texts"], result["rec_scores"], result["rec_polys"]):
            left, top = polygon.min(axis=0)
            right, bottom = polygon.max(axis=0)
            tokens.append({
                "text": text,
                "score": float(score),
                "box": [float(coord) / scale for coord in (left, top, right, bottom)],
            })
    return tokens


_PREFIX = b"GRAPH_OCR "


def _serve():
    output = sys.stdout.buffer
    source = sys.stdin.buffer

    def send(message):
        # The initial newline also separates any native library output on stdout.
        output.write(b"\n" + _PREFIX + json.dumps(message, ensure_ascii=True).encode("ascii") + b"\n")
        output.flush()

    with contextlib.redirect_stdout(sys.stderr):
        try:
            engine = load_engine(lambda phase: send({"phase": phase}))
        except Exception as error:
            send({"error": str(error) or type(error).__name__})
            traceback.print_exc()
            return 2
        send({"phase": "ready"})
        while header := source.read(4):
            if len(header) != 4:
                return 2
            size = struct.unpack("<I", header)[0]
            image = source.read(size)
            if len(image) != size:
                return 2
            try:
                frame = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
                send({"tokens": recognize(engine, frame)})
            except Exception as error:
                send({"error": str(error) or type(error).__name__})
                traceback.print_exc()
                return 2
    return 0


if __name__ == "__main__":
    sys.exit(_serve())
