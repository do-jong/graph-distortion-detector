import csv
import ctypes as ct
import io
import os
from collections import defaultdict
from pathlib import Path
import re
import shutil
from time import perf_counter
from tempfile import TemporaryDirectory
import unicodedata

import cv2
import numpy as np

from benchmark.detection import iou, statistics
from benchmark.recognition import get_engine, normalize_number
from dataset import read_image

from .data import DEFAULT_OUTPUT


OCR_SETTINGS = {
    "paddle": ({"base": True}, {"scale": 1.0, "det": .3, "expand": 1.5, "confidence": .0},
               {"scale": 1.5, "det": .22, "expand": 1.4, "confidence": .15},
               {"scale": 2.0, "det": .38, "expand": 1.8, "confidence": .45}),
    "easyocr": ({"scale": 1.0, "text": .7, "low": .4, "contrast": .1},
                {"scale": 1.5, "text": .55, "low": .3, "contrast": .15},
                {"scale": 2.0, "text": .65, "low": .35, "contrast": .2},
                {"scale": 1.5, "text": .78, "low": .45, "contrast": .1}),
    "tesseract": ({"scale": 1.0, "page": 11, "line": 7, "threshold": "none", "whitelist": False},
                  {"scale": 2.0, "page": 11, "line": 7, "threshold": "otsu", "whitelist": False},
                  {"scale": 1.5, "page": 6, "line": 13, "threshold": "gray", "whitelist": False},
                  {"scale": 2.0, "page": 12, "line": 7, "threshold": "adaptive", "whitelist": True}),
}

# Longest matches first. Keep markers that affect numeric semantics.
NUMBER = re.compile(r"\(?\s*[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:%|[만억천](?:\s*원)?|원|명|대)?\s*\)?")


class Tesseract:
    def __init__(self, vendor):
        binary = vendor / "runtime" / "x64"
        data = vendor / "tessdata"
        if any(not (data / (lang + ".traineddata")).is_file() for lang in ("kor", "eng")):
            raise FileNotFoundError("Tesseract eng/kor 언어 파일이 없습니다.")
        self.temp = TemporaryDirectory(prefix="modeling_tess_")
        data_dir = Path(self.temp.name)
        for lang in ("kor", "eng", "osd"):
            model = data / f"{lang}.traineddata"
            if model.is_file():
                shutil.copyfile(model, data_dir / model.name)
        with os.add_dll_directory(str(binary)):
            self.lib = ct.CDLL(str(binary / "tesseract50.dll"))
        specs = {
            "TessVersion": (ct.c_char_p,), "TessBaseAPICreate": (ct.c_void_p,),
            "TessBaseAPIInit3": (ct.c_int, ct.c_void_p, ct.c_char_p, ct.c_char_p),
            "TessBaseAPISetImage": (None, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_int),
            "TessBaseAPISetPageSegMode": (None, ct.c_void_p, ct.c_int),
            "TessBaseAPISetVariable": (ct.c_int, ct.c_void_p, ct.c_char_p, ct.c_char_p),
            "TessBaseAPIGetTsvText": (ct.c_void_p, ct.c_void_p, ct.c_int),
            "TessDeleteText": (None, ct.c_void_p), "TessBaseAPIDelete": (None, ct.c_void_p),
        }
        for name, (result, *args) in specs.items():
            function = getattr(self.lib, name)
            function.restype, function.argtypes = result, args
        self.handle = self.lib.TessBaseAPICreate()
        if self.lib.TessBaseAPIInit3(self.handle, str(data_dir).encode("utf-8"), b"kor+eng"):
            self.close()
            raise RuntimeError("Tesseract에서 한국어·영어 모델을 불러올 수 없습니다.")
        self.version = self.lib.TessVersion().decode()

    def close(self):
        if self.handle:
            self.lib.TessBaseAPIDelete(self.handle)
            self.handle = None
        self.temp.cleanup()

    def __call__(self, image, opt, crop=False):
        page_mode = opt["line"] if crop else opt["page"]
        if page_mode == 12 and not (Path(self.temp.name) / "osd.traineddata").is_file():
            raise FileNotFoundError("Tesseract PSM 12에는 osd.traineddata가 필요합니다.")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        method = opt["threshold"]
        if method == "otsu":
            _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        elif method == "adaptive":
            gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 8)
        if crop:
            gray = cv2.copyMakeBorder(gray, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
        gray = np.ascontiguousarray(gray)
        self.lib.TessBaseAPISetPageSegMode(self.handle, page_mode)
        allowed = "0123456789-+.,%()만억천원명대".encode() if opt["whitelist"] else b""
        if not self.lib.TessBaseAPISetVariable(self.handle, b"tessedit_char_whitelist", allowed):
            raise RuntimeError("Tesseract 문자 제한 옵션을 적용할 수 없습니다.")
        h,w = gray.shape
        self.lib.TessBaseAPISetImage(self.handle, gray.ctypes.data, w, h, 1, w)
        ptr = self.lib.TessBaseAPIGetTsvText(self.handle, 0)
        if not ptr:
            return []
        try:
            tsv = ct.string_at(ptr).decode("utf-8")
        finally:
            self.lib.TessDeleteText(ptr)
        if not tsv.startswith("level\t"):
            tsv = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n" + tsv
        result = []
        margin = 8 if crop else 0
        for row in csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE):
            if not row["text"] or float(row["conf"]) < 0:
                continue
            x,y,w,h = (int(row[key]) for key in ("left", "top", "width", "height"))
            result.append(dict(text=row["text"], score=float(row["conf"])/100,
                               box=(x-margin,y-margin,x+w-margin,y+h-margin)))
        return result


class Engine:
    def __init__(self, name, output, prior):
        self.name = name
        if name == "paddle":
            from ocr_backend import load_engine
            self.backend = load_engine(lambda state: print(f"PaddleOCR {state}", flush=True))
            self.version = "PP-OCRv5 mobile det + Korean rec"
        elif name == "easyocr":
            import sys
            vendor = Path(".benchmark-ocr").resolve()
            if vendor.is_dir():
                sys.path.append(str(vendor))
            import easyocr
            self.backend = easyocr.Reader(["ko", "en"], gpu=False, model_storage_directory=str(prior / "easyocr_models"),
                                          download_enabled=False, verbose=False)
            self.version = easyocr.__version__
        else:
            vendor = output / ".tesseract"
            if not vendor.is_dir():
                vendor = DEFAULT_OUTPUT / ".tesseract"
            if (vendor / "runtime" / "x64" / "tesseract50.dll").is_file():
                self.backend = Tesseract(vendor)
                self.version = self.backend.version
            else:
                self.full, self.crop, self.version = get_engine("tesseract", output)
                self.backend = None

    def close(self):
        if isinstance(self.backend, Tesseract):
            self.backend.close()

    def predict(self, image, opt, crop=False):
        if self.name == "paddle" and opt.get("base"):
            from ocr_backend import recognize
            return recognize(self.backend, image)
        scale = min(opt["scale"], 2200 / max(image.shape[:2]))
        enlarged = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1 else image
        if self.name == "paddle":
            result = self.backend.predict(enlarged, text_det_limit_side_len=1536, text_det_limit_type="max",
                                          text_det_thresh=opt["det"], text_det_unclip_ratio=opt["expand"],
                                          text_rec_score_thresh=opt["confidence"])
            tokens = [dict(text=text, score=float(score), box=polygon_box(polygon)) for item in result
                      for text,score,polygon in zip(item["rec_texts"],item["rec_scores"],item["rec_polys"])]
        elif self.name == "easyocr":
            if crop:
                predictions = self.backend.recognize(cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY), contrast_ths=opt["contrast"])
            else:
                predictions = self.backend.readtext(enlarged, text_threshold=opt["text"], low_text=opt["low"], contrast_ths=opt["contrast"])
            tokens = [dict(text=text,score=float(score),box=polygon_box(poly)) for poly,text,score in predictions]
        elif self.backend is not None:
            tokens = self.backend(enlarged, opt, crop)
        else:
            if opt != OCR_SETTINGS["tesseract"][0]:
                raise ValueError("Tesseract 튜닝은 프로젝트에 준비한 Windows 런타임이 필요합니다.")
            tokens = (self.crop if crop else self.full)(enlarged)
        return [dict(token, box=tuple(float(v)/scale for v in token["box"])) for token in tokens]


def polygon_box(polygon):
    points = np.array(polygon)
    return (*points.min(axis=0), *points.max(axis=0))


def parsed(text):
    normalized = unicodedata.normalize("NFKC", text).replace("−", "-").strip()
    match = NUMBER.fullmatch(normalized)
    if not match:
        return None, ""
    unit_match = re.search(r"[원명대]$", normalized)
    unit_name = unit_match[0] if unit_match else ""
    if unit_name:
        normalized = normalized[:-1]
    value, unit = normalize_number(normalized)
    return value, unit or unit_name


def find_numbers(tokens):
    result = []
    for token in tokens:
        text = unicodedata.normalize("NFKC", token["text"]).replace("−", "-")
        a,b,c,d = token["box"]
        for match in NUMBER.finditer(text):
            shown = match[0].strip()
            if parsed(shown)[0] is None:
                continue
            left = a + (c-a) * match.start() / len(text)
            right = a + (c-a) * match.end() / len(text)
            result.append(dict(text=shown,box=(left,b,right,d),score=token["score"]))
    return result


def same_number(prediction, truth):
    p, unit = parsed(prediction)
    t, target = parsed(truth["text"])
    return p is not None and p == t and unit == target


def match_numbers(prediction, truth, full_review):
    edges = []
    eligible = set(range(len(prediction))) if full_review else set()
    for i, actual in enumerate(truth):
        a,b,c,d = actual["box"]
        for j, guess in enumerate(prediction):
            strength = iou((a-3,b-3,c+3,d+3), guess["box"])
            px,py,qx,qy = guess["box"]
            inside = a-3 <= (px+qx)/2 <= c+3 and b-3 <= (py+qy)/2 <= d+3
            if inside or strength >= .15:
                eligible.add(j)
                edges.append((strength + (.10 if inside else 0), i, j))
    assigned, used = {}, set()
    for _, i, j in sorted(edges, reverse=True):
        if i not in assigned and j not in used:
            assigned[i] = j
            used.add(j)
    records = []
    for i, actual in enumerate(truth):
        guess = prediction[assigned[i]] if i in assigned else None
        state = "맞음" if guess and same_number(guess["text"], actual) else "오답" if guess else "누락"
        records.append(dict(truth=actual, guess=guess, state=state))
    records.extend(dict(truth=None,guess=prediction[j],state="추가") for j in sorted(eligible-used))
    return records, len(eligible)


def crop_roi(frame, row, override=None):
    bounds = override or row["roi"]
    a,b,c,d = bounds
    if override is None:
        boxes = [t["box"] for t in row["tokens"]]
        a,b = min([a,*[r[0] for r in boxes]]), min([b,*[r[1] for r in boxes]])
        c,d = max([c,*[r[2] for r in boxes]]), max([d,*[r[3] for r in boxes]])
    a,b,c,d = max(0,int(a)-4),max(0,int(b)-4),min(frame.shape[1],int(c)+4),min(frame.shape[0],int(d)+4)
    return frame[b:d,a:c], a,b


def run_ocr(engine, settings, frame, row, override=None):
    view,x,y = crop_roi(frame,row,override)
    if not view.size:
        return []
    return [dict(token, box=(a+x,b+y,c+x,d+y)) for token in find_numbers(engine.predict(view,settings))
            for a,b,c,d in [token["box"]]]


def evaluate(engine, settings, rows, crops=False):
    durations, details = [], []
    by_chart = defaultdict(list)
    tp = prediction_count = truth_count = exact = crop_count = 0
    for row in rows:
        frame = read_image(Path(row["image"]))
        start = perf_counter()
        guesses = run_ocr(engine, settings, frame, row)
        elapsed = (perf_counter()-start)*1000
        durations.append(elapsed)
        matched, eligible = match_numbers(guesses, row["tokens"], row["full_review"])
        correct = sum(r["state"] == "맞음" for r in matched)
        tp += correct
        prediction_count += eligible
        truth_count += len(row["tokens"])
        details.extend(dict(id=row["id"], mode="full", **r) for r in matched)
        before_exact, before_count = exact, crop_count
        if crops:
            for expected in row["tokens"]:
                x,y,c,d = expected["box"]
                patch = frame[max(0,y-2):d+2,max(0,x-2):c+2]
                guessed = " ".join(t["text"] for t in engine.predict(patch, settings, crop=True)).strip()
                exact += guessed == expected["text"]
                crop_count += 1
                details.append(dict(id=row["id"],mode="crop",truth=expected,guess={"text":guessed},
                                    state="맞음" if guessed==expected["text"] else "오답" if guessed else "누락"))
        by_chart[row["chart"]].append((correct,eligible,len(row["tokens"]),exact-before_exact,crop_count-before_count,elapsed))
    combined = summarize_ocr(tp,prediction_count,truth_count,exact,crop_count,durations)
    combined["by_chart"] = {}
    for kind, cases in by_chart.items():
        hit, pred, ref, ex, total, elapsed = zip(*cases)
        combined["by_chart"][kind] = summarize_ocr(sum(hit),sum(pred),sum(ref),sum(ex),sum(total),elapsed)
    return combined,details


def summarize_ocr(tp, prediction_count, truth_count, exact, crop_count, durations):
    return dict(images=len(durations), truth=truth_count, tp=tp, fp=prediction_count-tp, fn=truth_count-tp,
                precision=tp/prediction_count if prediction_count else None, recall=tp/truth_count if truth_count else None,
                f1=2*tp/(prediction_count+truth_count) if prediction_count+truth_count else None,
                crop_count=crop_count, crop_exact=exact/crop_count if crop_count else None, **statistics(durations))
