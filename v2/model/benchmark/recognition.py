import csv
from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import unicodedata

import cv2
import numpy as np

from chart_analysis import analyze_chart
from dataset import read_image
from detector import analysis_bounds, detect_opencv
from pie_analysis import analyze_pie, detect_pies, draw_pie
from .detection import iou, statistics
from .prepare import read_csv, write_csv, write_json


OCR_FIELDS = ("id","box","role","text","value","unit","source","verified")
_NUMERIC = re.compile(r"\(?[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?)(?:[%만억천])?\)?")


def _rows(output):
    return {row["id"]:row for row in json.loads((output / "manifest.json").read_text(encoding="utf-8"))}


def templates(output):
    results = []
    for row in _rows(output).values():
        if row["new_split"] != "test" or row["chart"] not in ("pie", "bar"):
            continue
        elements = row["elements"]
        values = row["values"].split("|")
        positions = elements.get("2", [])
        same_count = len(values) == len(positions)
        for i, box in enumerate(positions):
            value = values[i] if same_count else ""
            results.append(dict(id=row["id"], box=json.dumps(box), role="pie_percent" if row["chart"]=="pie" else "bar_value",
                                text=f"{value}%" if row["chart"]=="pie" and value else value, value=value,
                                unit="%" if row["chart"]=="pie" else row["unit"],
                                source="meta.csv values 후보 / YOLO class 2 위치", verified=""))
        for box in elements.get("1", []):
            results.append(dict(id=row["id"], box=json.dumps(box), role="axis_y", text="", value="",
                                unit=row["unit"], source="YOLO class 1 위치 / 문자열 검수 필요", verified=""))
    write_csv(output / "ocr_review_candidates.csv", results, OCR_FIELDS)


def normalize_number(text):
    source = unicodedata.normalize("NFKC", text).strip().replace(" ", "").replace("−", "-")
    multiplier = Decimal(1)
    unit = "%" if source.endswith("%") or (source.startswith("(") and source.endswith(")")) else ""
    source = source.strip("()%")
    if source and source[-1] in "만억천":
        multiplier = Decimal({"만":10000, "억":100000000, "천":1000}[source[-1]])
        source = source[:-1]
    try:
        value = Decimal(source.replace(",", "")) * multiplier
        return (value if value.is_finite() else None, unit)
    except InvalidOperation:
        return None, unit


def token_numbers(tokens):
    numbers = []
    for token in tokens:
        text = unicodedata.normalize("NFKC", token["text"])
        a,b,c,d = token["box"]
        for match in _NUMERIC.finditer(text.replace("−", "-")):
            value, unit = normalize_number(match[0])
            if value is not None:
                start = a + (c-a) * match.start()/max(1,len(text))
                end = a + (c-a) * match.end()/max(1,len(text))
                numbers.append(dict(text=match[0], value=value, unit=unit, box=(start,b,end,d)))
    return numbers


def get_engine(name, output):
    if name == "paddle":
        from ocr_backend import load_engine, recognize
        engine = load_engine(lambda status: print(f"PaddleOCR {status}", flush=True))
        def full(image):
            return recognize(engine, image)
        return full, full, "PP-OCRv5 mobile det + Korean rec · crop에서도 탐지"
    if name == "easyocr":
        vendor = Path(".benchmark-ocr").resolve()
        if vendor.is_dir():
            sys.path.append(str(vendor))
        import easyocr
        storage = output / "easyocr_models"
        storage.mkdir(exist_ok=True)
        engine = easyocr.Reader(["ko","en"], gpu=False, model_storage_directory=str(storage),
                                download_enabled=False, verbose=False)
        def convert(items):
            return [dict(text=text, score=float(conf),
                         box=[min(x for x,y in box), min(y for x,y in box), max(x for x,y in box), max(y for x,y in box)])
                    for box,text,conf in items]
        def full(image):
            return convert(engine.readtext(image))
        def crop(image):
            return convert(engine.recognize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)))
        return full, crop, "EasyOCR ko+en · crop recognizer"
    executable = os.environ.get("TESSERACT_CMD") or shutil.which("tesseract")
    default = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if not executable and default.is_file():
        executable = str(default)
    if not executable:
        raise FileNotFoundError("Tesseract 실행 파일 미발견 · Windows 설치 후 TESSERACT_CMD와 kor+eng 언어팩을 설정하세요.")
    langs = subprocess.check_output([executable, "--list-langs"], text=True, encoding="utf-8").split()
    if not {"kor","eng"}.issubset(langs):
        raise ValueError("Tesseract 언어팩 누락 · kor.traineddata와 eng.traineddata가 필요합니다.")
    def run(image, psm):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "ocr.png"
            path.write_bytes(cv2.imencode(".png",image)[1].tobytes())
            result = subprocess.run([executable,str(path),"stdout","-l","kor+eng","--psm",str(psm),"tsv"],
                                    check=True, capture_output=True, encoding="utf-8")
        tokens = []
        for row in csv.DictReader(result.stdout.splitlines(), delimiter="\t"):
            if row["text"].strip() and float(row["conf"]) >= 0:
                x,y,w,h = (int(row[k]) for k in ("left","top","width","height"))
                tokens.append(dict(text=row["text"],score=float(row["conf"])/100,box=[x,y,x+w,y+h]))
        return tokens
    return lambda image: run(image,11), lambda image: run(image,7), "Tesseract kor+eng · PSM 11 / crop PSM 7"


def edit_distance(left, right):
    last = list(range(len(right)+1))
    for i, a in enumerate(left,1):
        current = [i]
        for j, b in enumerate(right,1):
            current.append(min(current[-1]+1,last[j]+1,last[j-1]+(a!=b)))
        last = current
    return last[-1]


def association(predictions, truth):
    links = []
    taken = set()
    # Pair only by location; value agreement never chooses a matching partner.
    for index, expected in enumerate(truth):
        a,b,c,d = expected["box"]
        best = max(((iou((a-6,b-5,c+6,d+5), p["box"]), j)
                    for j,p in enumerate(predictions) if j not in taken), default=(0,None))
        if best[0] >= .13:
            links.append((index,best[1]))
            taken.add(best[1])
    return links


def compatible(prediction, expected):
    actual, unit = normalize_number(prediction)
    target = Decimal(expected["value"].replace(",",""))
    is_percent = expected["role"] in {"pie_percent","growth"}
    if expected["role"] == "growth":
        return actual == target and unit=="%"
    return actual == target and (not unit or expected["unit"]=="%" or is_percent) and (not is_percent or unit=="%")


def evaluate_ocr(name, output, smoke=False):
    directory = output / ("smoke" if smoke else "full")
    reviewed = output / "ocr_reviewed.csv"
    if not reviewed.is_file():
        raise ValueError("검수한 OCR 문자열 정답이 없습니다. ocr_review_candidates.csv에서 검수 후 ocr_reviewed.csv에 입력하세요.")
    rows = _rows(output)
    truth = {}
    for item in read_csv(reviewed):
        if item["verified"] != "1":
            continue
        row = rows.get(item["id"])
        if row is None or row["new_split"] != "test":
            raise ValueError(f"OCR 검수 ID가 공통 테스트 세트 밖에 있습니다. {item['id']}")
        item["box"] = tuple(json.loads(item["box"]))
        truth.setdefault(item["id"], []).append(item)
    if not truth:
        raise ValueError("검수 완료된 OCR 영역이 없습니다.")
    full, crop, method = get_engine(name, output)
    warm = np.full((160,270,3),255,np.uint8)
    cv2.putText(warm,"12.5%",(60,75),cv2.FONT_HERSHEY_SIMPLEX,1,(10,10,10),2)
    full(warm)
    crop(warm)
    times,times_crop,details = [],[],[]
    tp = predictions_total = full_total = exact = values = errors = chars = total = 0
    for id, labels in truth.items():
        row = rows[id]
        frame = read_image(Path(row["image"]))
        complete = len(labels) == len(row["elements"].get("1",[]))+len(row["elements"].get("2",[]))
        if complete:
            # Keep a common annotation-defined ROI and mask category fields outside numeric scope.
            boxes = [item["box"] for item in labels] + row["boxes"]
            left = max(0,int(min(b[0] for b in boxes))-6)
            top = max(0,int(min(b[1] for b in boxes))-6)
            right = int(max(b[2] for b in boxes))+7
            bottom = int(max(b[3] for b in boxes))+7
            chart_image = frame.copy()
            for a,b,c,d in row["elements"].get("3",[]):
                chart_image[int(b):math_ceil(d),int(a):math_ceil(c)] = 255
            start = perf_counter()
            tokens = full(chart_image[top:bottom,left:right])
            times.append((perf_counter()-start)*1000)
            for token in tokens:
                a,b,c,d = token["box"]
                token["box"] = (a+left,b+top,c+left,d+top)
            guesses = token_numbers(tokens)
            links = association(guesses,labels)
            tp += sum(compatible(guesses[j]["text"],labels[i]) for i,j in links)
            predictions_total += len(guesses)
            full_total += len(labels)
            details.append(dict(id=id, mode="full", role="all", reference=json.dumps([r["text"] for r in labels],ensure_ascii=False),
                                prediction=json.dumps([r["text"] for r in guesses],ensure_ascii=False)))
        for item in labels:
            a,b,c,d = item["box"]
            source = frame[max(0,int(b)-3):math_ceil(d)+3,max(0,int(a)-3):math_ceil(c)+3]
            start = perf_counter()
            tokens = crop(source)
            times_crop.append((perf_counter()-start)*1000)
            predicted = " ".join(t["text"] for t in tokens).strip()
            target = item["text"]
            exact += predicted == target
            values += compatible(predicted,item)
            errors += edit_distance(target,predicted)
            chars += len(target)
            total += 1
            details.append(dict(id=id,mode="crop",role=item["role"],reference=target,prediction=predicted))
    result = [dict(engine=name, method=method, mode="full", truth=full_total, predictions=predictions_total, tp=tp,
                   precision=tp/predictions_total if predictions_total else None, recall=tp/full_total if full_total else None,
                   f1=2*tp/(predictions_total+full_total) if predictions_total+full_total else None, **statistics(times)),
              dict(engine=name,method=method,mode="crop",truth=total, exact=exact/total, value=values/total, cer=errors/chars,
                   **statistics(times_crop))]
    if not smoke:
        extra, detail = external_wage(name, method, full, crop)
        result.extend(extra)
        details.extend(detail)
    write_csv(directory / f"ocr_{name}.csv",details,("id","mode","role","reference","prediction"))
    write_json(directory / f"ocr_{name}.json",result)
    return result


def external_wage(name, method, full, crop):
    # Hand-checked rectangles and text from the user-provided article crop.
    source = Path(__file__).resolve().parent.parent / "samples" / "minimum_wage.png"
    frame = read_image(source) if source.is_file() else None
    if frame is None or frame.shape[:2] != (426,456):
        return [], []
    labels = [
        ("5580","5580","bar_value","원",(61,178,117,205)), ("(7.1)","7.1","growth","%",(67,202,113,230)),
        ("6030","6030","bar_value","원",(142,166,195,195)), ("(8.1)","8.1","growth","%",(145,190,195,220)),
        ("6470","6470","bar_value","원",(219,151,275,179)), ("(7.3)","7.3","growth","%",(225,175,273,205)),
        ("7530","7530","bar_value","원",(299,123,357,151)), ("(16.4)","16.4","growth","%",(301,149,357,177)),
        ("1만","10000","bar_value","원",(387,51,430,81)),
    ]
    truth = [dict(text=text,value=value,role=role,unit=unit,box=box) for text,value,role,unit,box in labels]
    started=perf_counter()
    guesses=token_numbers(full(frame[:232]))
    duration=(perf_counter()-started)*1000
    links=association(guesses,truth)
    tp=sum(compatible(guesses[j]["text"],truth[i]) for i,j in links)
    records=[dict(id=source.stem,mode="external_full",role="all",reference=json.dumps([r["text"] for r in truth]),
                  prediction=json.dumps([r["text"] for r in guesses]))]
    exact=correct=errors=chars=0
    times=[]
    for item in truth:
        a,b,c,d=item["box"]
        started=perf_counter()
        value=" ".join(token["text"] for token in crop(frame[b:d,a:c])).strip()
        times.append((perf_counter()-started)*1000)
        exact+=value==item["text"]
        correct+=compatible(value,item)
        errors+=edit_distance(item["text"],value)
        chars+=len(item["text"])
        records.append(dict(id=source.stem,mode="external_crop",role=item["role"], reference=item["text"],prediction=value))
    n=len(truth)
    return [dict(engine=name,method=method,mode="external_full",truth=n,predictions=len(guesses),tp=tp,
                 precision=tp/len(guesses) if guesses else None,recall=tp/n,f1=2*tp/(n+len(guesses)),**statistics([duration])),
            dict(engine=name,method=method,mode="external_crop",truth=n,exact=exact/n,value=correct/n,cer=errors/chars,
                 **statistics(times))], records


def math_ceil(value):
    return int(np.ceil(value))


def evaluate_distortion(output, smoke=False, matched_only=False):
    directory = output / ("smoke" if smoke else "full")
    reviewed = output / "ocr_reviewed.csv"
    truth = {}
    if reviewed.is_file():
        for item in read_csv(reviewed):
            if item["verified"]=="1":
                truth.setdefault(item["id"], []).append(dict(text=item["text"], score=1, box=json.loads(item["box"])))
    rows = [row for row in _rows(output).values() if row["new_split"]=="test" and row["verdicts"]]
    if smoke:
        rows = sorted(rows,key=lambda r:r["id"])[:4] + [r for r in rows if r["chart"]=="pie"][:4]
        if (output / "ocr_reviewed.csv").is_file():
            # Smoke evaluation excludes final test annotations and is reported separately.
            truth = {}
            rows = [r for r in _rows(output).values() if r["new_split"]=="val" and r["verdicts"]]
            rows = [r for r in rows if r["chart"]=="bar"][:2] + [r for r in rows if r["chart"]=="pie"][:2]
    if not rows:
        raise ValueError("왜곡 평가용 정답이 없습니다.")
    predictions = {}
    if matched_only:
        rows = [row for row in rows if row["id"] in truth]
        if not rows:
            raise ValueError("숫자와 위치를 함께 검수한 이미지가 없습니다.")
        for name in ("yolo", "faster"):
            path = directory / f"detection_{name}"
            summary = path.with_suffix(".json")
            if not summary.is_file():
                continue
            thresholds = {row["chart"]: row["confidence"] for row in json.loads(summary.read_text(encoding="utf-8"))
                          if row["scope"] == "generated_chart"}
            predictions[name] = {entry["id"]: sorted(
                ((score, box) for box, score in json.loads(entry["predictions"])
                 if score >= thresholds[entry["target"]]), reverse=True)
                for entry in read_csv(path.with_suffix(".csv")) if entry["observed_chart"] == entry["target"]}
    engine,crop,method=get_engine("paddle",output)
    warm = np.full((160,250,3),255,np.uint8)
    engine(warm)
    results=[]
    overlays=directory / "pie_diagnostics"
    overlays.mkdir(exist_ok=True)
    for index, row in enumerate(rows, 1):
        if index == 1 or index % 20 == 0:
            print(f"왜곡 판정 평가 · {index}/{len(rows)}", flush=True)
        frame=read_image(Path(row["image"]))
        shape=row["chart"]
        actual = detect_pies(frame) if shape=="pie" else detect_opencv(frame)
        # Whole source chart for the oracle and OCR-only conditions; cropped for end-to-end.
        modes = ("truth_tokens", "truth_roi_ocr", "detected_roi_ocr", *predictions)
        for mode in modes:
            if mode=="truth_tokens" and row["id"] not in truth:
                continue
            started=perf_counter()
            reason=""
            selected=next(iter(actual),None)
            boxes=row["elements"].get("0",[])
            detected = mode == "detected_roi_ocr" or mode in predictions
            learned_box = None
            if mode in predictions:
                candidates = predictions[mode].get(row["id"], [])
                selected = None
                if candidates:
                    learned_box = candidates[0][1]
                    if shape == "bar":
                        a,b,c,d = map(round, learned_box)
                        localized = frame[max(0,b-4):d+4,max(0,a-4):c+4]
                        if localized.size:
                            selected = next(iter(detect_opencv(localized)), None)
            if detected and selected is None and learned_box is None:
                checks={}
                reason="그래프 탐지 실패"
            else:
                image=frame
                if learned_box is not None:
                    a,b,c,d = map(round, learned_box)
                    margin_x = round((c-a)*.25) if shape == "pie" else 4
                    margin_y = round((d-b)*.25) if shape == "pie" else 4
                    left,top = max(0,a-margin_x),max(0,b-margin_y)
                    image = frame[top:d+margin_y,left:c+margin_x]
                elif detected:
                    if matched_only:
                        left,top,right,bottom=analysis_bounds(frame,selected)
                    else:
                        left,top,w,h = selected.box
                        right,bottom = left+w,top+h
                    image=frame[top:bottom,left:right]
                else:
                    left,top=0,0
                tokens=truth[row["id"]] if mode=="truth_tokens" else engine(image)
                if shape=="pie":
                    if learned_box is not None:
                        a,b,c,d = learned_box
                        circle=((a+c)/2-left,(b+d)/2-top,(c-a+d-b)/4)
                        if min(c-a,d-b)/max(c-a,d-b)<.89:
                            reason="탐지한 원판이 타원형입니다."
                    elif detected:
                        x,y,r=selected.circle
                        circle=(x-left,y-top,r)
                        reason=selected.hold_reason
                    else:
                        a,b,c,d=row["elements"]["4"][0]
                        circle=((a+c)/2,(b+d)/2,(c-a+d-b)/4)
                        if min(c-a,d-b)/max(c-a,d-b)<.89:
                            reason="정답 원판도 타원형입니다."
                    report=analyze_pie(image,circle,tokens,reason)
                    checks=dict(pie_sum=report.sum_check,pie_size=report.size_check)
                    if len(list(overlays.glob("*.png")))<12 and mode=="truth_roi_ocr":
                        path=overlays / f"{row['id']}.png"
                        path.write_bytes(cv2.imencode(".png",draw_pie(image,report,tokens))[1].tobytes())
                else:
                    if learned_box is not None:
                        bars = selected.bars if selected is not None else ()
                    else:
                        bars = selected.bars if detected else [(a,b,c-a,d-b) for a,b,c,d in boxes]
                        bars = tuple((x-left,y-top,w,h) for x,y,w,h in bars)
                    report=analyze_chart(bars,tokens)
                    checks=dict(bar_axis=report.truncated,bar_height=report.mismatch)
            elapsed=(perf_counter()-started)*1000
            for key, target in row["verdicts"].items():
                value=checks.get(key)
                results.append(dict(id=row["id"],group=row["group"],mode=mode,check=key,truth=bool(target),
                                    prediction=value.state if value else "hold",reason=value.reason if value else reason,elapsed_ms=elapsed))
    summary=[]
    for mode,key in sorted({(r["mode"],r["check"]) for r in results}):
        selected=[r for r in results if r["mode"]==mode and r["check"]==key]
        tp=sum(r["prediction"]=="flag" and r["truth"] for r in selected)
        fp=sum(r["prediction"]=="flag" and not r["truth"] for r in selected)
        fn=sum(r["prediction"]!="flag" and r["truth"] for r in selected)
        hold=sum(r["prediction"]=="hold" for r in selected)
        summary.append(dict(mode=mode,check=key,total=len(selected),hold=hold,coverage=(len(selected)-hold)/len(selected),
                            tp=tp,fp=fp,fn_with_hold=fn,precision=tp/(tp+fp) if tp+fp else None,
                            recall=tp/(tp+fn) if tp+fn else None,f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else None,
                            **statistics([r["elapsed_ms"] for r in selected])))
    stem = "distortion_matched" if matched_only else "distortion"
    write_csv(directory / f"{stem}.csv",results,("id","group","mode","check","truth","prediction","reason","elapsed_ms"))
    write_json(directory / f"{stem}.json",summary)
