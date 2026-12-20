import json
from pathlib import Path
from time import perf_counter

from benchmark.prepare import digest, read_csv, write_csv, write_json
from chart_analysis import analyze_chart
from dataset import read_image
from detector import detect_opencv
from pie_analysis import analyze_pie, detect_pies

from .annotations import real_annotations, val_annotations
from .data import ROOT, load_development
from .detection import predictor, summarize, timed_predictions
from .ocr import Engine, evaluate, match_numbers, run_ocr
from .plan import DETECTION_MEASURE, OCR_MEASURE, TRAIN_EPOCHS
from .selection import best


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def freeze(data, output, smoke=False):
    target = output / "smoke" if smoke else output
    load_development(data, output, smoke)
    detector = load_json(target / "detection_selection.json")
    recognition = load_json(target / "ocr_selection.json")
    recommended = {name: best([value["final"] for value in entries.values()])["model"]
                   for name, entries in (("detector",detector),("ocr",recognition))}
    frozen = dict(detectors=detector,ocr=recognition, recommended=recommended,
                  objectives=dict(detection=DETECTION_MEASURE,ocr=OCR_MEASURE),epochs=1 if smoke else TRAIN_EPOCHS,
                  manifest_sha256=digest((output / "development.json").read_bytes()),
                  smoke=smoke, checkpoint_hashes={p:digest(Path(p).read_bytes()) for item in detector.values()
                                                 for r in item.values() if (p:=r["checkpoint"])})
    path = target / "selected_settings.json"
    if path.exists() and load_json(path) != frozen:
        raise ValueError(f"이미 동결한 구성이 달라졌습니다. 새 실험 출력 경로를 지정해 주세요. {path}")
    write_json(path, frozen)
    print(f"검증 선정 완료 · {recommended}", flush=True)
    return frozen


def portable_score(category, model, arm, kind, data, status="ok", reason=""):
    return dict(category=category,model=model,arm=arm,kind=kind,status=status,reason=reason, **data)


def get_examples(dmodel, dconfig, omodel, oconfig, detector_rows, graph_rows, output, frozen, auxiliary_truth):
    detect = predictor(dmodel,output,detector_rows,dconfig)
    ocr = Engine(omodel,output,ROOT / "runs" / "benchmark")
    priority = ("namu04_sbs_export","kr_parental_pie","namu16_ytn2022","kr_sme_export","namu05_3d_pie")
    ordered = [next((row for row in graph_rows if row["id"] == name),None) for name in priority]
    ordered.extend(row for row in graph_rows if row["id"] not in priority and row["chart"] in ("bar","pie"))
    examples, auxiliary = {}, []
    try:
        for row in (r for r in ordered if r is not None and r["tokens"]):
            kind = row["chart"]
            if kind in examples and examples[kind]["counts"]["맞음"] and "error" in examples:
                continue
            frame = read_image(Path(row["image"]))
            start = perf_counter()
            proposals = [(guess,box,score) for guess,box,score in detect(frame)
                         if score is None or score >= dconfig.get("confidence",0)]
            det_ms = (perf_counter()-start)*1000
            proposal = max(proposals,key=lambda p: (p[2] if p[2] is not None else 0,(p[1][2]-p[1][0])*(p[1][3]-p[1][1])),default=None)
            digits = []
            if proposal:
                a,b,c,d = proposal[1]
                margin_x = .23 * (c-a)
                margin_y = .16 * (d-b)
                detection_roi = a-margin_x,b-margin_y,c+margin_x,d+margin_y
                digits = run_ocr(ocr,oconfig,frame,row,detection_roi)
            total_ms = (perf_counter()-start)*1000
            matched,_ = match_numbers(digits,row["tokens"],row["full_review"])
            counts = {key:sum(item["state"] == key for item in matched) for key in ("맞음","오답","누락","추가")}
            evidence = dict(id=row["id"],image=row["image"],chart=kind,proposals=proposals,numbers=digits,
                            rows=matched,counts=counts,det_ms=det_ms,total_ms=total_ms,
                            detector=dmodel,ocr=omodel)
            if kind not in examples:
                examples[kind] = evidence
            elif not examples[kind]["counts"]["맞음"] and counts["맞음"]:
                examples[kind] = evidence
            if "error" not in examples and counts["오답"] + counts["누락"] and (counts["맞음"] or proposal):
                examples["error"] = evidence
            if proposal and row["id"] in priority[:3]:
                original = auxiliary_truth.get(row["id"], {})
                base_opt = frozen["ocr"][omodel]["base"]["settings"]
                for arm,tokens in (("base",run_ocr(ocr,base_opt,frame,row,detection_roi)),("final",digits)):
                    if kind == "pie":
                        pie = next(iter(detect_pies(frame)),None)
                        if not pie:
                            continue
                        report = analyze_pie(frame,pie.circle,tokens,pie.hold_reason)
                        checks = dict(pie_sum=report.sum_check.label,pie_size=report.size_check.label)
                    else:
                        chart = next(iter(detect_opencv(frame)), None)
                        report = analyze_chart(chart.bars if chart else (),tokens)
                        checks = dict(bar_axis=report.truncated.label,bar_height=report.mismatch.label)
                    auxiliary.append(dict(id=row["id"],arm=arm,source_label=original.get("정답",""),checks=checks))
    finally:
        ocr.close()
    write_json(output / "end_to_end.json",examples)
    write_json(output / "distortion_examples.json",auxiliary)


def final_evaluation(data, output, smoke=False):
    target = output / "smoke" if smoke else output
    frozen = load_json(target / "selected_settings.json")
    if smoke != frozen["smoke"] or frozen["manifest_sha256"] != digest((output / "development.json").read_bytes()):
        raise ValueError("동결한 모델과 개발 데이터 manifest가 일치하지 않습니다.")
    for path, expected in frozen["checkpoint_hashes"].items():
        if digest(Path(path).read_bytes()) != expected:
            raise ValueError(f"동결한 가중치가 변경되었습니다. {path}")
    model_rows = load_development(data,output,smoke)
    if smoke:
        source = val_annotations(load_development(data,output))
        annotated = [source[0],next(row for row in source if row["chart"]=="pie")]
    else:
        annotated = real_annotations(data)
    det_rows = [r for r in annotated if r["chart"]!="skip"]
    ocr_rows = [r for r in annotated if r["tokens"]]
    cases = [(r,read_image(Path(r["image"]))) for r in det_rows]
    write_json(target / "evaluation_truth.json",annotated)
    truth_fields=("id","chart","scope","text","role","box")
    write_csv(target / "verified_numbers.csv",[dict(id=r["id"],chart=r["chart"],scope="whole" if r["full_review"] else "partial",**token)
                                                for r in ocr_rows for token in r["tokens"]],truth_fields)
    write_csv(target / "review_needed.csv",[dict(id=r["id"],chart=r["chart"],scope="검수 범위 확대" if r["tokens"] else "숫자 영역 필요")
                                              for r in annotated if not r["full_review"]],truth_fields)
    results, det_detail, ocr_detail = [], [], []
    metric_fields = ("category","model","arm","kind","status","reason","images","truth","tp","fp","fn",
                     "precision","recall","f1","p50_ms","p95_ms","crop_count","crop_exact")

    def save_results():
        write_csv(target / "final_metrics.csv",results,metric_fields)
        write_csv(target / "detection_per_image.csv",det_detail,("model","arm","id","chart","observed","truth","predictions","tp","fp","fn","elapsed_ms"))
        serialized = [dict(row,truth=json.dumps(row["truth"],ensure_ascii=False),guess=json.dumps(row["guess"],ensure_ascii=False))
                      for row in ocr_detail]
        write_csv(target / "ocr_per_number.csv",serialized,("model","arm","id","mode","truth","guess","state"))

    for model, arms in frozen["detectors"].items():
        cached = {}
        for arm, selection in arms.items():
            opt = selection["settings"]
            key = json.dumps(opt,sort_keys=True)
            if key not in cached:
                runner = predictor(model,output,model_rows,opt,smoke)
                cached[key] = summarize(timed_predictions(runner,cases),opt.get("confidence",0))
            metrics, detail = cached[key]
            results.extend(portable_score("detection",model,arm,kind,score) for kind,score in metrics.items())
            det_detail.extend(dict(model=model,arm=arm,**r) for r in detail)
            print("최종 탐지",model,arm,metrics["combined"]["f1"],flush=True)
        save_results()
    for model,arms in frozen["ocr"].items():
        engine = Engine(model,output,ROOT / "runs" / "benchmark")
        cached = {}
        try:
            for arm, selection in arms.items():
                opt = selection["settings"]
                key = json.dumps(opt,sort_keys=True)
                if key not in cached:
                    frame = cases[0][1]
                    engine.predict(frame,opt)
                    cached[key] = evaluate(engine,opt,ocr_rows,crops=True)
                score, detail = cached[key]
                results.append(portable_score("ocr",model,arm,"combined",score))
                results.extend(portable_score("ocr",model,arm,kind,metrics) for kind,metrics in score["by_chart"].items())
                ocr_detail.extend(dict(model=model,arm=arm,**r) for r in detail)
                print("최종 OCR",model,arm,score["f1"],flush=True)
        finally:
            engine.close()
        save_results()
    if not smoke:
        dmodel, omodel = (frozen["recommended"][key] for key in ("detector","ocr"))
        qualitative = {Path(row["파일"]).stem:row for row in read_csv(data / "실제그래프" / "정답_및_근거.csv")}
        get_examples(dmodel,frozen["detectors"][dmodel]["final"]["settings"],omodel,
                     frozen["ocr"][omodel]["final"]["settings"],model_rows,annotated,output,frozen,qualitative)
