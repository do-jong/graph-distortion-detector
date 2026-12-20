from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from benchmark.detection import assign, build_predictor, statistics
from benchmark.prepare import write_json
from dataset import read_image
from detector import BarRules, detect_opencv
from pie_analysis import detect_pies

from .data import SEED, load_development, validation_rows
from .plan import DETECTOR_MODELS, TRAINING
from .selection import best, save_trials


OPENCV_BASE = dict(bar=asdict(BarRules()), pie=dict(min_radius=.055, saturation=28, gray_threshold=220, min_aspect=.64))
OPENCV_SEARCH = (
    ({}, {}),
    ({"min_width":.008,"contrast":11}, {"min_radius":.04,"saturation":22,"gray_threshold":232}),
    ({"baseline_ratio":.24,"baseline_cap":13,"min_width_ratio":.63,"max_width_ratio":1.55}, {"min_aspect":.73}),
    ({"min_width":.016,"contrast":20}, {"saturation":37,"gray_threshold":205}),
    ({"contrast":11,"baseline_ratio":.20,"baseline_cap":12}, {"min_radius":.047,"saturation":25}),
)


def predictor(name, output, rows, options, smoke=False):
    if name == "opencv":
        rules = BarRules(**options["bar"])
        def predict(frame):
            bars = [("bar", (x,y,x+w,y+h), None) for x,y,w,h in (item.box for item in detect_opencv(frame,rules))]
            pies = [("pie", (x-r,y-r,x+r,y+r), None) for x,y,r in (item.circle for item in detect_pies(frame,**options["pie"]))]
            return bars + pies
        return predict
    directory = output / "weights" / options["training"] / ("smoke" if smoke else "full")
    predict, _ = build_predictor(name,directory,rows,nms=options["nms"])
    return predict


def clip(box, frame):
    a,b,c,d = box
    h,w = frame.shape[:2]
    return (min(w,max(0,a)), min(h,max(0,b)), min(w,max(0,c)), min(h,max(0,d)))


def timed_predictions(predict, cases):
    predict(cases[0][1])
    out = []
    for row, frame in cases:
        started = perf_counter()
        raw = predict(frame)
        elapsed = (perf_counter()-started)*1000
        out.append((row,[(kind,clip(box,frame),value) for kind,box,value in raw],elapsed))
    return out


def summarize(raw, confidence):
    totals = {kind: [0,0,0] for kind in ("combined","bar","pie")}
    detail = []
    for row, predictions, elapsed in raw:
        for kind in ("bar","pie"):
            truth = row["boxes"] if row["chart"]==kind else []
            accepted = [(box,s) for kind_guess,box,s in predictions if kind_guess==kind and (s is None or s>=confidence)]
            # Match in model ranking order; rules use their detection order.
            hits = assign([box for box,_ in accepted],truth)
            tp = sum(hits)
            fp = len(accepted)-tp
            fn = len(truth)-tp
            for target in (kind,"combined"):
                totals[target][0] += tp
                totals[target][1] += fp
                totals[target][2] += fn
            detail.append(dict(id=row["id"], chart=kind, observed=row["chart"], truth=truth, predictions=accepted,
                               tp=tp,fp=fp,fn=fn,elapsed_ms=elapsed))
    metrics = {}
    for kind,(tp,fp,fn) in totals.items():
        metrics[kind] = dict(images=len(raw),truth=tp+fn,tp=tp,fp=fp,fn=fn,
                             precision=tp/(tp+fp) if tp+fp else (0.0 if tp+fn else None),
                             recall=tp/(tp+fn) if tp+fn else None,
                             f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                             **statistics([item[2] for item in raw]))
    return metrics, detail


def tune_detection(data, output, smoke=False):
    target = output / "smoke" if smoke else output
    target.mkdir(parents=True, exist_ok=True)
    rows = load_development(data, output, smoke)
    validation = validation_rows(rows)
    cases = [(r,read_image(Path(r["image"]))) for r in validation]
    write_json(target / "detection_validation_ids.json", [row["id"] for row in validation])
    trials, selected = [], {}

    def run(model, phase, arm, settings, reuse=None):
        started = perf_counter()
        checkpoint = str(output / "weights" / settings["training"] / ("smoke" if smoke else "full") / model / "best.pt") if model!="opencv" else ""
        record = dict(model=model,phase=phase,arm=arm,settings=settings,seed=SEED,checkpoint=checkpoint)
        raw = reuse
        try:
            if raw is None:
                raw = timed_predictions(predictor(model,output,rows,settings,smoke),cases)
            metrics, _ = summarize(raw,settings.get("confidence",0))
            record.update(metrics["combined"], status="ok", by_class=metrics)
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            record.update(status="error",reason=str(error))
        record["wall_seconds"] = perf_counter()-started
        trials.append(record)
        save_trials(target,"detection_trials",trials)
        print(model,phase,arm,record.get("f1"),record.get("reason",""),flush=True)
        return record,raw

    for name in DETECTOR_MODELS:
        arms = []
        if name == "opencv":
            for index,(bar,pie) in enumerate(OPENCV_SEARCH[:1] if smoke else OPENCV_SEARCH):
                opt = dict(bar=dict(OPENCV_BASE["bar"],**bar),pie=dict(OPENCV_BASE["pie"],**pie))
                record,_ = run(name,"rules","base" if index==0 else f"wide_{index}",opt)
                arms.append(record)
            if not smoke:
                winner = best(arms)["settings"]
                for i, delta in enumerate((-2,2),1):
                    opt = dict(bar=dict(winner["bar"],contrast=winner["bar"]["contrast"]+delta),pie=winner["pie"])
                    arms.append(run(name,"rules",f"narrow_{i}",opt)[0])
        else:
            base_nms = .7 if name=="yolo" else .5
            caches = {}
            for arm in ("base",) if smoke else TRAINING[name]:
                size,lr = TRAINING[name][arm]
                opt = dict(training=arm,size=size,lr=lr,confidence=.25,nms=base_nms)
                record,raw = run(name,"training",arm,opt)
                arms.append(record)
                if raw is not None:
                    caches[arm] = raw
            if not smoke and caches:
                checkpoint = best(arms)["settings"]
                post = []
                for conf in (.10,.40,.55):
                    opt = dict(checkpoint,confidence=conf)
                    record,_ = run(name,"confidence",f"score_{conf}",opt,caches[checkpoint["training"]])
                    post.append(record)
                top = best([best(arms),*post])["settings"]
                arms = [arms[0],best(arms),*post]
                for nms in ((.45,.55) if name=="yolo" else (.35,.65)):
                    opt = dict(top,nms=nms)
                    arms.append(run(name,"nms",f"iou_{nms}",opt)[0])
        if any(row["status"]=="ok" for row in arms):
            selected[name] = dict(base=arms[0],final=best(arms))
    write_json(target / "detection_selection.json", selected)
