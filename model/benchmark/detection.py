import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
from collections import defaultdict
from time import perf_counter

import cv2
import numpy as np

from dataset import read_image
from detector import box_iou, detect_opencv
from pie_analysis import detect_pies
from yolo_detector import load_yolo_model
from .prepare import CLASSES, digest, materialize, write_csv, write_json


MODELS = ("opencv_bar", "opencv_pie", "yolo", "faster")
YOLO_BASE = "yolov8n.pt"
FASTER_BASE = "fasterrcnn_resnet50_fpn_coco-258fb6c6.pth"


def iou(left, right):
    a, b, c, d = left
    e, f, g, h = right
    return box_iou((a, b, c-a, d-b), (e, f, g-e, h-f))


def assign(predictions, truth, threshold=.5):
    unmatched = set(range(len(truth)))
    flags = []
    for prediction in predictions:
        overlap, index = max(((iou(prediction, truth[i]), i) for i in unmatched), default=(0, None))
        found = index is not None and overlap >= threshold
        if found:
            unmatched.remove(index)
        flags.append(found)
    return flags


def statistics(result):
    time = sorted(result)
    return dict(p50_ms=float(np.median(time)), p95_ms=float(np.percentile(time, 95))) if time else {}


def score(observations, confidence, threshold=.5):
    positive = sum(len(truth) for truth, _ in observations)
    tp = fp = 0
    for truth, predictions in observations:
        accepted = [box for box, value in predictions if value is None or value >= confidence]
        correct = sum(assign(accepted, truth, threshold))
        tp += correct
        fp += len(accepted) - correct
    fn = positive - tp
    return dict(tp=tp, fp=fp, fn=fn, precision=tp/(tp+fp) if tp+fp else 0.0,
                recall=tp/positive if positive else None, f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)


def average_precision(observations, threshold):
    total = sum(len(t) for t, _ in observations)
    if not total:
        return None
    ranked = sorted(((confidence, idx, box) for idx, (_, preds) in enumerate(observations)
                     for box, confidence in preds), key=lambda item: item[0], reverse=True)
    matches = defaultdict(set)
    tp, fp = [], []
    for _, idx, box in ranked:
        candidates = observations[idx][0]
        overlap, match = max(((iou(box, truth), j) for j, truth in enumerate(candidates) if j not in matches[idx]),
                             default=(0, None))
        good = match is not None and overlap >= threshold
        if good:
            matches[idx].add(match)
        tp.append(int(good))
        fp.append(int(not good))
    cumulative = np.cumsum(tp)
    recall = cumulative / total
    precision = cumulative / np.maximum(1, cumulative + np.cumsum(fp))
    return float(np.mean([max(precision[recall >= q], default=0.) for q in np.linspace(0, 1, 101)]))


def rows_for(output, smoke=False):
    rows = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    rows = [r for r in rows if r["chart"] in CLASSES and r["boxes"]]
    if smoke:
        rows = [row for split in ("train", "val") for chart in CLASSES
                for row in sorted((r for r in rows if r["new_split"] == split and r["chart"] == chart),
                                  key=lambda r: digest(r["id"].encode()))[:4]]
    return rows


def manifest_id(rows):
    return digest(json.dumps(rows, sort_keys=True).encode())


def load_torch(device, use_gpu=False):
    if use_gpu and not "torch" in sys.modules and Path(".benchmark-gpu/torch").is_dir():
        sys.path.insert(0, str(Path(".benchmark-gpu").resolve()))
    import torch
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("이 실행 환경에서 CUDA를 사용할 수 없습니다.")
    return torch, device


def faster_model(torch, size, base=None):
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=91 if base else 3,
                                    min_size=size, max_size=size, box_score_thresh=.001, box_detections_per_img=25)
    if base:
        model.load_state_dict(torch.load(base, map_location="cpu", weights_only=True))
        incoming = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(incoming, 3)
    return model


def tensor_image(torch, frame, device):
    return torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).to(device).float().div_(255)


def faster_predictions(torch, model, device, image):
    with torch.inference_mode():
        result = model([tensor_image(torch, image, device)])[0]
    return [(CLASSES[label - 1], tuple(box), float(score)) for box, label, score in
            zip(result["boxes"].cpu().tolist(), result["labels"].cpu().tolist(), result["scores"].cpu().tolist())]


def build_predictor(name, directory, rows, *, nms=None):
    if name == "opencv_bar":
        def predict(image):
            return [("bar", (x, y, x+w, y+h), None) for x,y,w,h in (c.box for c in detect_opencv(image))]
        return predict, {}
    if name == "opencv_pie":
        def predict(image):
            return [("pie", (x-r, y-r, x+r, y+r), None) for x,y,r in (c.circle for c in detect_pies(image))]
        return predict, {}
    checkpoint = directory / name / "best.pt"
    record = json.loads(checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
    if record["manifest"] != manifest_id(rows) or record["checkpoint_sha256"] != digest(checkpoint.read_bytes()):
        raise ValueError("가중치의 분할 또는 해시가 평가 입력과 일치하지 않습니다.")
    if name == "yolo":
        model = load_yolo_model(str(checkpoint))
        expected = dict(enumerate(CLASSES))
        if model.names != expected:
            raise ValueError("학습 체크포인트의 클래스가 다릅니다.")
        def predict(image):
            options = {} if nms is None else {"iou": nms}
            boxes = model.predict(image, imgsz=record["size"], device="cpu", conf=.001, max_det=25, verbose=False, **options)[0].boxes
            return [(CLASSES[int(cls)], tuple(coords), float(conf))
                    for coords, conf, cls in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())]
    else:
        torch, device = load_torch("cpu")
        model = faster_model(torch, record["size"]).to(device)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        if nms is not None:
            model.roi_heads.nms_thresh = nms
        model.eval()
        def predict(image):
            return faster_predictions(torch, model, device, image)
    return predict, record


def train_detector(name, output, rows, size=320, epochs=1, device="auto", smoke=False, lr=None):
    directory = output / ("smoke" if smoke else "full")
    directory.mkdir(parents=True, exist_ok=True)
    model_dir = directory / name
    model_dir.mkdir(exist_ok=True)
    torch, device = load_torch(device, device != "cpu")
    torch.manual_seed(42)
    rng = random.Random(42)
    base = output / "pretrained" / (YOLO_BASE if name == "yolo" else FASTER_BASE)
    if not base.is_file():
        raise FileNotFoundError(f"공식 사전학습 가중치 없음 · {base}")
    train_rows = [r for r in rows if r["new_split"] == "train"]
    val_rows = [r for r in rows if r["new_split"] == "val"]
    checkpoint = model_dir / "best.pt"
    start = perf_counter()
    if name == "yolo":
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        os.environ.setdefault("YOLO_CONFIG_DIR", str((output / "yolo_config").resolve()))
        Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
        # Keep only one copy per manifest. No test image goes into training or validation.
        data = materialize(directory / manifest_id(rows)[:12], rows)
        model = load_yolo_model(str(base))
        yolo_device = (device.partition(":")[2] or "0") if device.startswith("cuda") else "cpu"
        learning = {} if lr is None else dict(optimizer="SGD", lr0=lr)
        model.train(data=str(data.resolve()), device=yolo_device,
                    imgsz=size, epochs=epochs, batch=8 if device.startswith("cuda") else 4,
                    workers=0, plots=False, amp=False, seed=42, project=str(model_dir.resolve()), name="fit",
                    exist_ok=True, verbose=False, **learning)
        shutil.copyfile(model.trainer.best, checkpoint)
        selection = "Ultralytics val fitness"
    else:
        model = faster_model(torch, size, base).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=.001 if lr is None else lr, momentum=.9, weight_decay=.0005)
        best = -1.
        batch_size = 4 if device.startswith("cuda") else 2
        for epoch in range(epochs):
            model.train()
            rng.shuffle(train_rows)
            for offset in range(0, len(train_rows), batch_size):
                items = train_rows[offset:offset+batch_size]
                images = [tensor_image(torch, read_image(Path(row["image"])), device) for row in items]
                targets = [{"boxes": torch.tensor(row["boxes"], dtype=torch.float32, device=device),
                            "labels": torch.tensor([CLASSES.index(row["chart"])+1]*len(row["boxes"]), device=device)}
                           for row in items]
                losses = model(images, targets)
                loss = sum(losses.values())
                if not torch.isfinite(loss):
                    raise ValueError("Faster R-CNN 학습 손실이 유한하지 않습니다.")
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if offset % (batch_size * 40) == 0:
                    print(f"faster epoch {epoch+1}/{epochs} {offset}/{len(train_rows)} loss={loss.item():.4f}", flush=True)
            model.eval()
            pairs = []
            for row in val_rows:
                predictions = faster_predictions(torch, model, device, read_image(Path(row["image"])))
                pairs.append((row["boxes"], [(box, s) for cls, box, s in predictions if cls == row["chart"]]))
            fitness = score(pairs, .25)["f1"]
            if fitness is not None and fitness > best:
                best = fitness
                torch.save(model.state_dict(), checkpoint)
        selection = "val IoU 0.5 F1 at confidence 0.25"
    write_json(checkpoint.with_suffix(".json"), dict(manifest=manifest_id(rows), model=name, size=size, epochs=epochs,
               device=device, hardware=torch.cuda.get_device_name() if device.startswith("cuda") else os.environ.get("PROCESSOR_IDENTIFIER", "CPU"),
               torch=torch.__version__, train_images=len(train_rows), val_images=len(val_rows), selection=selection, lr=lr,
               pretrained=base.name, pretrained_sha256=digest(base.read_bytes()), checkpoint_sha256=digest(checkpoint.read_bytes()),
               train_seconds=perf_counter()-start, smoke=smoke))
    print(f"{name} checkpoint {checkpoint}", flush=True)


def evaluate_detector(name, output, rows, smoke=False):
    directory = output / ("smoke" if smoke else "full")
    directory.mkdir(parents=True, exist_ok=True)
    predict, record = build_predictor(name, directory, rows)
    eval_split = "val" if smoke else "test"
    supported = CLASSES if name in {"yolo", "faster"} else ("bar" if name == "opencv_bar" else "pie",)
    # Warm every method outside timed work.
    first = next(iter(row for row in rows if row["new_split"] == "val"))
    warm = read_image(Path(first["image"]))
    predict(warm)
    thresholds = {chart: .25 for chart in supported}
    if record and not smoke:
        val = defaultdict(list)
        for row in [r for r in rows if r["new_split"] == "val"]:
            predictions = predict(read_image(Path(row["image"])))
            for chart in supported:
                val[chart].append((row["boxes"] if row["chart"] == chart else [],
                                   [(box, conf) for kind, box, conf in predictions if kind == chart]))
        for chart in supported:
            thresholds[chart] = max((.1,.25,.4,.55,.7), key=lambda t: score(val[chart], t)["f1"] or 0)
    observations = defaultdict(list)
    times = defaultdict(list)
    details, examples = [], []
    for row in [r for r in rows if r["new_split"] == eval_split]:
        frame = read_image(Path(row["image"]))
        start = perf_counter()
        predictions = predict(frame)
        duration = (perf_counter()-start)*1000
        if row["chart"] in supported:
            times[row["chart"]].append(duration)
        for chart in supported:
            truth = row["boxes"] if row["chart"] == chart else []
            predicted = [(box, conf) for kind, box, conf in predictions if kind == chart]
            observations[chart].append((truth, predicted))
            counts = score([(truth,predicted)], thresholds[chart])
            details.append(dict(id=row["id"], observed_chart=row["chart"], target=chart, group=row["group"],
                                truth=json.dumps(truth), predictions=json.dumps(predicted), elapsed_ms=duration, **counts))
            if (counts["fp"] or counts["fn"]) and len(examples) < 8:
                examples.append((row, chart, truth, predicted))
    output_images = directory / "examples" / name
    output_images.mkdir(parents=True, exist_ok=True)
    for row, chart, truth, predicted in examples:
        image = read_image(Path(row["image"]))
        for box, color in [(b, (40,190,40)) for b in truth] + [(b, (0,60,230)) for b,s in predicted if s is None or s>=thresholds[chart]]:
            a,b,c,d = map(round,box)
            cv2.rectangle(image,(a,b),(c,d),color,2)
        (output_images / f"{row['id']}_{chart}.png").write_bytes(cv2.imencode(".png",image)[1].tobytes())
    summary = []
    negative, negative_details = evaluate_negatives(predict, thresholds, output_images)
    details.extend(negative_details)
    for chart in supported:
        obs = observations[chart]
        result = dict(model=name, chart=chart, scope="generated_chart", images=len(obs),
                      groups=len({r["group"] for r in rows if r["new_split"]==eval_split and r["chart"]==chart}),
                      confidence=thresholds[chart] if record else None, **score(obs, thresholds[chart]), **statistics(times[chart]))
        if record:
            aps = [average_precision(obs, .5 + .05*i) for i in range(10)]
            result.update(ap50=aps[0], ap5095=float(np.mean(aps)) if all(v is not None for v in aps) else None)
        summary.append(result)
        summary.append(dict(model=name, chart=chart, scope="synthetic_negative", images=negative,
                            false_positive_images=sum(row["fp"] > 0 for row in negative_details if row["target"] == chart)))
    write_csv(directory / f"detection_{name}.csv", details,
              ("id","observed_chart","target","group","truth","predictions","elapsed_ms","tp","fp","fn"))
    write_json(directory / f"detection_{name}.json", summary)
    return summary


def evaluate_negatives(predict, thresholds, output_images):
    blank = np.full((400, 640, 3), 247, np.uint8)
    table = blank.copy()
    cv2.putText(table, "NEWS  TABLE  12:30", (65, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (25,25,25), 2)
    for i in range(4):
        cv2.line(table, (80, 80+30*i), (560, 80+30*i), (60,60,60), 2)
        cv2.line(table, (100+120*i, 80), (100+120*i, 170), (60,60,60), 2)
    cases = (("negative_0", blank), ("negative_1", table))
    details = []
    for image_id, image in cases:
        started = perf_counter()
        predictions = predict(image)
        elapsed = (perf_counter() - started) * 1000
        for chart, threshold in thresholds.items():
            predicted = [(box, confidence) for kind, box, confidence in predictions if kind == chart]
            accepted = [box for box, confidence in predicted if confidence is None or confidence >= threshold]
            details.append(dict(id=image_id, observed_chart="negative", target=chart, group="", truth="[]",
                                predictions=json.dumps(predicted), elapsed_ms=elapsed, tp=0, fp=len(accepted), fn=0))
            if accepted:
                rendered = image.copy()
                for box in accepted:
                    a,b,c,d = map(round,box)
                    cv2.rectangle(rendered,(a,b),(c,d),(0,60,230),2)
                (output_images / f"{image_id}_{chart}.png").write_bytes(cv2.imencode(".png",rendered)[1].tobytes())
    return len(cases), details
