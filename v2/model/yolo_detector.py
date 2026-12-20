import hashlib
import json
from math import ceil, floor
import os
from pathlib import Path
import sys

from detector import ChartGeometry, detect_geometry
from settings import YOLO_CONFIDENCE, YOLO_IMAGE_SIZE, YOLO_NMS_IOU


CLASS_NAME = "vertical_bar_chart"
DEPLOYED_WEIGHTS = Path(__file__).resolve().parent / "weights" / "vertical_bar_chart.pt"
PREDICTION_CONFIG = {"conf": YOLO_CONFIDENCE, "iou": YOLO_NMS_IOU, "imgsz": YOLO_IMAGE_SIZE}
V8_LAYERS = (
    "Conv", "Conv", "C2f", "Conv", "C2f", "Conv", "C2f", "Conv", "C2f", "SPPF",
    "Upsample", "Concat", "C2f", "Upsample", "Concat", "C2f", "Conv", "Concat", "C2f",
    "Conv", "Concat", "C2f", "Detect",
)


def file_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_yolo_model(model):
    if not os.environ.get("YOLO_CONFIG_DIR"):
        config = Path(sys.prefix) / "yolo-config"
        config.mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(config)
    from ultralytics import YOLO

    return YOLO(model)


class YoloDetector:
    def __init__(self, checkpoint, device="cpu"):
        path = Path(checkpoint).resolve()
        if path.suffix.lower() != ".pt" or not path.is_file():
            raise ValueError(f"로컬 .pt 가중치 파일을 찾을 수 없습니다. {path}")
        self.model = load_yolo_model(str(path))
        if self.model.task != "detect" or self.model.names != {0: CLASS_NAME}:
            raise ValueError(f"클래스가 {CLASS_NAME} 하나인 객체 탐지 가중치가 필요합니다.")
        layers = self.model.model.model
        if tuple(type(layer).__name__ for layer in layers) != V8_LAYERS or layers[0].conv.out_channels != 16:
            raise ValueError("YOLOv8n 탐지 모델의 구조와 일치하지 않습니다.")
        self.device = device

    def boxes(self, frame):
        result = self.model.predict(frame, device=self.device, verbose=False, **PREDICTION_CONFIG)[0]
        height, width = frame.shape[:2]
        found = []
        for row in result.boxes.data.cpu().tolist():
            x1, y1, x2, y2, score, class_id = row
            if class_id != 0:
                continue
            left, top = max(0, floor(x1)), max(0, floor(y1))
            right, bottom = min(width, ceil(x2)), min(height, ceil(y2))
            if right > left and bottom > top:
                found.append(((left, top, right - left, bottom - top), score))
        return sorted(found, key=lambda detection: detection[1], reverse=True)

    def __call__(self, frame):
        charts = []
        for (x, y, w, h), _ in self.boxes(frame):
            local = detect_geometry(frame[y:y + h, x:x + w])
            bars = tuple((x + bx, y + by, bw, bh) for bx, by, bw, bh in local.bars) if local else ()
            charts.append(ChartGeometry((x, y, w, h), bars, full_chart=True))
        return tuple(charts)


def load_deployed(path=DEPLOYED_WEIGHTS):
    metadata_path = path.with_suffix(".json")
    if not path.is_file() or not metadata_path.is_file():
        raise ValueError("평가를 거쳐 연결한 커스텀 가중치가 없습니다.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    evaluation = metadata.get("evaluation", {})
    digest = file_digest(path)
    if (metadata.get("class") != CLASS_NAME or metadata.get("model") != "yolov8n"
            or metadata.get("sha256") != digest or metadata.get("prediction") != PREDICTION_CONFIG
            or not evaluation.get("frames") or not evaluation.get("reference_boxes")):
        raise ValueError("가중치가 평가 기록과 일치하지 않습니다. 다시 평가해 연결하세요.")
    detector = YoloDetector(path)
    if file_digest(path) != digest:
        raise ValueError("가중치를 여는 동안 파일이 변경되었습니다. 인식을 다시 시작하세요.")
    return detector
