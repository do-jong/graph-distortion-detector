import json
from time import perf_counter

import cv2
import numpy as np

from benchmark.prepare import write_csv, write_json
from .annotations import val_annotations
from .data import ROOT, SEED, load_development
from .ocr import Engine, OCR_SETTINGS, evaluate
from .plan import OCR_MODELS


TRIAL_FIELDS = ("model", "phase", "arm", "settings", "seed", "images", "truth", "tp", "fp", "fn",
                "precision", "recall", "f1", "p50_ms", "p95_ms", "wall_seconds", "engine_version", "checkpoint", "status", "reason")


def best(records):
    candidates = [record for record in records if record["status"] == "ok" and record["f1"] is not None]
    if not candidates:
        raise ValueError("선정할 검증 성능이 없습니다.")
    return max(candidates, key=lambda record: (record["f1"], -record["p50_ms"]))


def save_trials(output, stem, records):
    write_json(output / f"{stem}.json", records)
    write_csv(output / f"{stem}.csv", [dict(row,settings=json.dumps(row["settings"],ensure_ascii=False,sort_keys=True))
                                      for row in records], TRIAL_FIELDS)


def adjusted(name, settings):
    if name == "paddle":
        current = settings if not settings.get("base") else dict(scale=1.85,det=.3,expand=1.5,confidence=0)
        return dict(current, confidence=.30, expand=round(current["expand"] * .94, 2))
    if name == "easyocr":
        return dict(settings, text=round(settings["text"]-.05,2), low=round(settings["low"]-.04,2))
    return dict(settings, whitelist=not settings["whitelist"])


def tune_ocr(data, output, smoke=False):
    target = output / "smoke" if smoke else output
    target.mkdir(parents=True, exist_ok=True)
    rows = val_annotations(load_development(data, output))
    if smoke:
        rows = [rows[0], next(row for row in rows if row["chart"] == "pie")]
    if not rows:
        raise ValueError("숫자 정답을 검수한 개발 이미지가 없습니다.")
    trials = []
    selected = {}
    for name in OCR_MODELS:
        try:
            engine = Engine(name, output, ROOT / "runs" / "benchmark")
        except (OSError, RuntimeError, ImportError, AttributeError) as error:
            trials.append(dict(model=name,phase="load",arm="base",settings=OCR_SETTINGS[name][0],seed=SEED,
                               status="unavailable",reason=str(error)))
            save_trials(target, "ocr_trials", trials)
            continue
        warm = np.full((90,210,3),255,np.uint8)
        cv2.putText(warm,"12.4%",(33,55),cv2.FONT_HERSHEY_SIMPLEX,.75,(0,0,0),2)
        options = list(OCR_SETTINGS[name][:1] if smoke else OCR_SETTINGS[name])
        arm_results = []
        try:
            for index in range(len(options) + (0 if smoke else 1)):
                opt = options[index] if index < len(options) else adjusted(name,best(arm_results)["settings"])
                arm = "base" if index == 0 else f"search_{index}"
                begin = perf_counter()
                status = dict(model=name,phase="validation",arm=arm,settings=opt,seed=SEED,engine_version=engine.version)
                try:
                    engine.predict(warm,opt)
                    score, _ = evaluate(engine,opt,rows,crops=smoke)
                    status.update(score,status="ok")
                except (RuntimeError, OSError, ValueError, KeyError, TypeError) as error:
                    status.update(status="error",reason=str(error))
                status["wall_seconds"] = perf_counter()-begin
                trials.append(status)
                arm_results.append(status)
                print(name, arm, status.get("f1"), status.get("reason", ""), flush=True)
                save_trials(target, "ocr_trials", trials)
        finally:
            engine.close()
        if any(row["status"] == "ok" for row in arm_results):
            selected[name] = dict(base=arm_results[0], final=best(arm_results))
    write_json(target / "ocr_selection.json", selected)
