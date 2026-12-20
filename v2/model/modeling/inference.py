"""Reusable CPU inference for image files, uploads, and OpenCV frames."""
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from benchmark.detection import faster_model, faster_predictions, load_torch
from dataset import read_image
from yolo_detector import file_digest, load_yolo_model

from .final import load_json
from .ocr import Engine, find_numbers
from .v2 import MARGINS, RETRY_POLICY, clip, deduplicate, distortion, read_zone, reading_area, refine


DEFAULT_BUNDLE = Path(__file__).resolve().parent.parent


def _load_detector(name, metadata, bundle):
    path = bundle / metadata['file']
    if not path.is_file():
        raise FileNotFoundError(f'가중치 압축을 코드 폴더에 풀어 주세요. 누락된 파일 {path}')
    if file_digest(path) != metadata['sha256']:
        raise ValueError(f'실험 기록과 가중치가 다릅니다. {path.name}')
    if name == 'faster':
        torch, device = load_torch('cpu')
        model = faster_model(torch, metadata['size']).to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        model.roi_heads.nms_thresh = metadata['nms']
        model.eval()
        return lambda image: faster_predictions(torch, model, device, image)
    model = load_yolo_model(str(path))

    def predict(image):
        result = model.predict(image, device='cpu', imgsz=metadata['size'], iou=metadata['nms'],
                               conf=.001, max_det=25, verbose=False)[0]
        return [(model.names[int(cls)], box, value) for cls, box, value in
                zip(result.boxes.cls.tolist(), result.boxes.xyxy.tolist(), result.boxes.conf.tolist())]

    return predict


class GraphRecognizer:
    """Load the frozen detector and OCR once per inference process."""

    def __init__(self, bundle=DEFAULT_BUNDLE, arm=None):
        bundle = Path(bundle).resolve()
        settings = load_json(bundle / 'config.json')
        if {key: list(value) for key, value in MARGINS.items()} != settings['margins'] or RETRY_POLICY != settings['retry_policy']:
            raise ValueError('코드의 OCR 여백 또는 재인식 조건이 동결 설정과 다릅니다.')
        self.arm = arm or settings['selected']
        if self.arm not in settings['settings']:
            raise ValueError(f'이 묶음에서는 조합 {self.arm}을 실행할 수 없습니다.')
        self._option = settings['settings'][self.arm]
        self._ocr = settings['paddle_settings'][self._option['ocr']]
        metadata = settings['detectors'][self._option['det']]
        self._confidence = metadata['confidence']
        self._detector = _load_detector(self._option['det'], metadata, bundle)
        self._engine = Engine('paddle', bundle, bundle)
        self._lock = Lock()

    def predict_file(self, path):
        path = Path(path)
        frame = read_image(path)
        if frame is None:
            raise ValueError(f'이미지를 읽지 못했습니다. {path}')
        return dict(self.predict_bgr(frame), file=path.name)

    def predict_bytes(self, data):
        """Analyze the encoded data from an image upload, without writing a file."""
        if not data:
            raise ValueError('이미지 데이터가 비어 있습니다.')
        try:
            frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        except cv2.error as error:
            raise ValueError('이미지 데이터를 열 수 없습니다.') from error
        if frame is None:
            raise ValueError('이미지 데이터를 열 수 없습니다.')
        return self.predict_bgr(frame)

    def predict_bgr(self, frame):
        """Analyze an H×W×3 uint8 OpenCV frame. Coordinates refer to this frame."""
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3
                or frame.shape[2] != 3 or not frame.size):
            raise ValueError('입력은 비어 있지 않은 H×W×3 uint8 BGR 이미지여야 합니다.')
        with self._lock:
            if self._engine is None:
                raise RuntimeError('이미 닫힌 그래프 인식기입니다.')
            return self._predict(np.ascontiguousarray(frame))

    def _predict(self, frame):
        graphs, cache = [], {}
        for kind, box, score in self._detector(frame):
            if score < self._confidence:
                continue
            box = clip(box, frame)
            roi = reading_area(box, kind, self._option['margin'], frame)
            raw, _, error = read_zone(self._engine, self._ocr, frame, roi, cache)
            if self._option['retry']:
                numbers, retries, _ = refine(self._engine, self._ocr, frame, roi, raw, cache)
            else:
                numbers, retries = find_numbers(raw), []
            graph_id = len(graphs) + 1
            graphs.append(dict(graph=graph_id, kind=kind, box=box, roi=roi, score=score, raw=raw, retry=retries,
                               error=error, numbers=[dict(token, graph=graph_id) for token in numbers]))
        height, width = frame.shape[:2]
        return dict(arm=self.arm, settings=self._option.copy(), image_size=dict(width=width, height=height), graphs=graphs,
                    numbers=deduplicate([token for graph in graphs for token in graph['numbers']]),
                    distortion=distortion(frame, graphs))

    def close(self):
        with self._lock:
            if self._engine is not None:
                self._engine.close()
                self._engine = None
                self._detector = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
