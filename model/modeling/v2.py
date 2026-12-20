"""Stored-image comparison with separately frozen development and real stages."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from benchmark.detection import build_predictor, iou, statistics, train_detector
from benchmark.prepare import digest, read_csv, write_csv, write_json
from chart_analysis import analyze_chart
from dataset import read_image
from detector import detect_opencv
from pie_analysis import analyze_pie, detect_pies
from .annotations import val_annotations
from .data import DATA, DEFAULT_OUTPUT as V1, ROOT, load_development
from .detection import predictor
from .final import load_json
from .ocr import Engine, find_numbers, parsed


OUT = ROOT / 'results' / 'modeling_v2'
FORMATS = {'.png','.jpg','.jpeg','.bmp','.webp','.tif','.tiff','.gif','.avif','.heic','.heif','.ico','.jxl','.jp2','.svg'}
ARMS = {key:dict(det=det,ocr=opt,margin='legacy',retry=False) for key,det,opt in
        [('A','yolo','final'),('B','faster','final'),('C','yolo','base'),('D','faster','base')]}
STATES = ('맞음','오독','누락','추가','미검수')
ROLES = {'bar_value':'막대 표기','pie_percent':'조각 비율','growth':'증감률','tick':'축 눈금','count':'인원수'}
UNIT_FRAGMENTS = {'명','만','만원','원','%','억','대','천'}
MARGINS = {'legacy':(.23,.16,.23,.16),'pie':(.70,.25,.70,.25),'bar':(.35,.32,.23,.20)}
RETRY_POLICY = dict(confidence=.86,small_confidence=.95,small_height=12,edge_px=3,max_per_graph=2,
                    expansion=2.7,separate_unit_gap_height=1.3)


def real_inventory(data, prior, output):
    folder = data / '실제그래프'
    truth = {Path(r['image']).resolve():r for r in load_json(prior/'evaluation_truth.json')}
    notes = {r['파일']:r for r in read_csv(folder/'정답_및_근거.csv')}
    det_ids = {r['id'] for r in read_csv(prior/'detection_per_image.csv')}
    ocr_ids = {r['id'] for r in read_csv(prior/'ocr_per_number.csv')}
    exclusions = {'kr_parcel':'막대·선 혼합 및 복수 축', 'kr_sme_mid_export':'막대·선 혼합 및 복수 축',
                  'namu09_sbs_orig':'왼쪽이 잘린 비교 그래프가 함께 있는 합성 이미지'}
    rows = []
    for path in sorted((p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in FORMATS),
                       key=lambda p:p.relative_to(folder).as_posix().casefold()):
        rel = path.relative_to(folder).as_posix()
        annotation = truth.get(path.resolve(),{})
        status = annotation.get('chart','unreviewed')
        source = notes.get(rel, notes.get(path.name,{}) if '/' not in rel else {})
        img_id = hashlib.sha256(rel.encode('utf-8')).hexdigest()[:16]
        tokens = annotation.get('tokens',[])
        if status == 'pie':
            tokens = [dict(t,role='count') if t['text'].endswith('명') else t for t in tokens]
        rows.append(dict(id=img_id,relative=rel,image=str(path),chart=status,boxes=annotation.get('boxes',[]),
                         roi=annotation.get('roi'),tokens=tokens,full_review=annotation.get('full_review',False),
                         det_truth=status in ('bar','pie','negative'),sha256=digest(path.read_bytes()),
                         prior_detection=annotation.get('id') in det_ids,prior_ocr=annotation.get('id') in ocr_ids,
                         detection_reason=('세로 막대·원그래프 위치 정답' if status in ('bar','pie') else
                                           '선그래프 · 지원 두 클래스의 음성' if status=='negative' else
                                           exclusions.get(path.stem,'지원 클래스 위치 미검수')),
                         ocr_reason=('검수 숫자 있음' if tokens else '표시 숫자 위치·문자열 미검수'),
                         source_verdict=source.get('정답',''),source_reason=source.get('근거','')))
    if not rows or len({r['id'] for r in rows})!=len(rows):
        raise ValueError('평가 파일이 없거나 이미지 ID가 중복됩니다.')
    write_json(output/'inventory.json',rows)
    write_csv(output/'입력_평가범위.csv',[dict(r,boxes=len(r['boxes']),numbers=len(r['tokens'])) for r in rows],
              ('id','relative','chart','prior_detection','prior_ocr','detection_reason','ocr_reason','boxes','numbers','sha256'))
    return rows


def development(prior, data, output, smoke):
    official = load_development(data,prior)
    annotated = {r['id']:r for r in val_annotations(official)}
    # Fixed before inference, distinct groups with a mixture of charts/number styles.
    ids = ('bar_00042','bar_00052','bar_00129','bar_00169','pie_01610','pie_01643','pie_01656','pie_01685')
    rows=[]
    seen=set()
    for key in (ids[0],ids[4]) if smoke else ids:
        row = annotated[key]
        if row['group'] in seen or row['new_split']!='val':
            raise ValueError('개발 검증 그룹 중복 또는 분할 오류')
        seen.add(row['group'])
        rows.append(dict(row,relative=Path(row['image']).name,det_truth=True))
    augmented=[]
    folder=output/'development_challenge'; folder.mkdir(parents=True,exist_ok=True)
    for index,row in enumerate(rows):
        frame=read_image(Path(row['image']))
        ratio=(.49,.69,.61,.56)[index%4]
        h,w=frame.shape[:2]
        small=cv2.resize(frame,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA)
        sh,sw=small.shape[:2]; sx,sy=sw/w,sh/h
        x=247 if index%2 else 35
        y=55+index%3*13
        screen=np.empty((458,790,3),np.uint8)
        for line in range(screen.shape[0]):
            screen[line]=(42+line//15,31+line//19,24+line//23)
        cv2.rectangle(screen,(0,402),(790,458),(105,34,29),-1)
        cv2.putText(screen,'NEWS  20:45   LIVE COVERAGE',(27,435),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2)
        # A low-contrast silhouette supplies occlusion/context without a real news image.
        other=650 if x<100 else 115
        cv2.circle(screen,(other,130),34,(115,105,99),-1)
        cv2.ellipse(screen,(other,276),(80,118),0,180,360,(113,90,76),-1)
        screen[y:y+sh,x:x+sw]=small
        def shifted(box):
            a,b,c,d=box
            return (round(a*sx+x),round(b*sy+y),round(c*sx+x),round(d*sy+y))
        boxes=[shifted(b) for b in row['boxes']]
        tokens=[dict(t,box=shifted(t['box'])) for t in row['tokens']]
        roi=[x,y,x+sw,y+sh]
        if row['chart']=='pie':
            a,b,c,d=boxes[0]
            # Synthetic external counts are independently labeled at render time.
            for j,(value,ly) in enumerate((('76,420',int(b+(d-b)*.35)),('102,315',int(b+(d-b)*.68)))):
                lx=int(c)+78
                cv2.line(screen,(round(c),ly),(lx-5,ly),(215,221,230),1)
                cv2.rectangle(screen,(lx-4,ly-15),(lx+70,ly+8),(65,48,44),-1)
                cv2.putText(screen,value,(lx,ly+2),cv2.FONT_HERSHEY_SIMPLEX,.39,(254,254,254),1,cv2.LINE_AA)
                tokens.append(dict(text=value,box=(lx-2,ly-13,lx+68,ly+6),role='count',unit=''))
                roi[2]=max(roi[2],lx+74)
        image, encoded = cv2.imencode('.jpg',screen,[cv2.IMWRITE_JPEG_QUALITY,55+index%3*8])
        path=folder/f'{row["id"]}.jpg'; path.write_bytes(encoded.tobytes())
        augmented.append(dict(row,id=row['id']+'__challenge',image=str(path),relative=path.name,
                              boxes=boxes,tokens=tokens,roi=roi,full_review=False))
    return official,rows,augmented


def clip(box, frame, pad=0):
    a,b,c,d=box; h,w=frame.shape[:2]
    return (max(0,min(w,int(np.floor(a))-pad)),max(0,min(h,int(np.floor(b))-pad)),
            max(0,min(w,int(np.ceil(c))+pad)),max(0,min(h,int(np.ceil(d))+pad)))


def reading_area(box, kind, margin, frame):
    a,b,c,d=box; w,h=c-a,d-b
    left,top,right,bottom=MARGINS['legacy' if margin=='legacy' else kind]
    return clip((a-left*w,b-top*h,c+right*w,d+bottom*h),frame,4)


def center(box):
    a,b,c,d=box
    return ((a+c)/2,(b+d)/2)


def intersects(a,b):
    return min(a[2],b[2])>max(a[0],b[0]) and min(a[3],b[3])>max(a[1],b[1])


def normalized_digits(tokens):
    ordered=sorted(tokens,key=lambda t:t['box'][0])
    joined=[]
    for token in ordered:
        merged=False
        if token['text'].strip() in UNIT_FRAGMENTS and joined:
            prev=joined[-1]; a,b,c,d=prev['box']; x,y,u,v=token['box']
            same_line=abs((b+d-y-v)/2) <= .45*max(d-b,v-y)
            if same_line and -2 <= x-c <= max(4,.55*(d-b)) and find_numbers([prev]):
                candidate=prev['text'].strip()+token['text'].strip()
                if parsed(candidate)[0] is not None:
                    joined[-1]=dict(text=candidate,box=(a,min(b,y),u,max(d,v)),score=min(prev['score'],token['score']))
                    merged=True
        if not merged:
            joined.append(token)
    return find_numbers(joined)


def read_zone(engine,opt,frame,roi,cache):
    key=(json.dumps(opt,sort_keys=True),tuple(roi))
    if key not in cache:
        a,b,c,d=roi
        start=perf_counter()
        view=frame[b:d,a:c]
        issue=''
        try:
            raw=engine.predict(view,opt) if view.size else []
        except (RuntimeError, ValueError, cv2.error) as err:
            raw=[]; issue=str(err)
        cache[key]=([dict(t,box=(x+a,y+b,u+a,v+b)) for t in raw for x,y,u,v in [t['box']]],
                    (perf_counter()-start)*1000,issue)
    return cache[key]


def refine(engine,opt,frame,roi,raw,cache):
    numbers=normalized_digits(raw)
    a,b,c,d=roi
    candidates=[]
    for t in numbers:
        x,y,u,v=t['box']; height=max(1,v-y)
        cut=min(x-a,c-u)<RETRY_POLICY['edge_px']
        separate_unit=any(fragment['text'].strip() in UNIT_FRAGMENTS and
                          0 <= fragment['box'][0]-u <= RETRY_POLICY['separate_unit_gap_height']*height and
                          abs(center(fragment['box'])[1]-(y+v)/2)<=.5*height for fragment in raw)
        if cut or separate_unit or t['score']<RETRY_POLICY['confidence'] or (
                height<RETRY_POLICY['small_height'] and t['score']<RETRY_POLICY['small_confidence']):
            candidates.append((not cut,t['score'],t,height))
    records=[]; elapsed=0
    for _,_,seed,h in sorted(candidates,key=lambda item:item[:2])[:RETRY_POLICY['max_per_graph']]:
        if seed not in numbers:
            continue
        x,y,u,v=seed['box']; pad=max(9,1.7*h)
        patch=clip((x-pad,y-.40*h,u+pad,v+.40*h),frame)
        big=dict(opt) if not opt.get('base') else dict(scale=2.0,det=.30,expand=1.5,confidence=0)
        big['scale']=RETRY_POLICY['expansion']
        result,ms,issue=read_zone(engine,big,frame,patch,cache); elapsed+=ms
        possible=[t for t in normalized_digits(result) if intersects(seed['box'],t['box'])]
        choice=max(possible,key=lambda t:(iou(t['box'],seed['box']),t['score']),default=None)
        accepted=bool(choice and choice['score']>=max(.76,seed['score']-.07) and
                      (choice['score']>seed['score']+.04 or len(choice['text'])>len(seed['text'])))
        if accepted:
            others=[t for t in numbers if t is not seed and iou(t['box'],choice['box'])>=.38]
            numbers=[t for t in numbers if t is not seed and t not in others]+[choice]
        records.append(dict(seed=seed,patch=patch,raw=result,accepted=accepted,error=issue))
    return numbers,records,elapsed


def deduplicate(numbers):
    retained=[]
    for token in sorted(numbers,key=lambda t:(-t['score'],t['box'][1],t['box'][0])):
        if not any(iou(token['box'],other['box'])>.55 for other in retained):
            retained.append(token)
    return sorted(retained,key=lambda t:(t['graph'],t['box'][1],t['box'][0]))


def match_numbers(numbers, truth, whole):
    edges=[]
    eligible=set(range(len(numbers))) if whole else set()
    for i,ref in enumerate(truth):
        a,b,c,d=ref['box']; scope=(a-3,b-3,c+3,d+3)
        for j,guess in enumerate(numbers):
            x,y=center(guess['box']); overlap=iou(scope,guess['box'])
            inside=scope[0]<=x<=scope[2] and scope[1]<=y<=scope[3]
            if inside or overlap>=.15:
                compatible_unit=parsed(guess['text'])[1]==parsed(ref['text'])[1]
                edges.append((overlap+.10*inside+.025*compatible_unit,i,j)); eligible.add(j)
    assigned={}; used=set()
    for _,i,j in sorted(edges,reverse=True):
        if i not in assigned and j not in used:
            assigned[i]=j; used.add(j)
    results=[]
    for i,t in enumerate(truth):
        guess=numbers[assigned[i]] if i in assigned else None
        status='누락' if guess is None else '맞음' if parsed(guess['text'])==parsed(t['text']) else '오독'
        results.append(dict(truth=t,guess=guess,state=status))
    results.extend(dict(truth=None,guess=guess,state='추가' if j in eligible else '미검수')
                   for j,guess in enumerate(numbers) if j not in used)
    return results


def detection_counts(proposals,row):
    if not row['det_truth']:
        return None
    free=set(range(len(row['boxes']))); matched=[]; candidates=[]
    best=[]
    for j,p in enumerate(proposals):
        overlaps=[(iou(p['box'],box),i) for i,box in enumerate(row['boxes']) if p['kind']==row['chart']]
        best.extend(v for v,_ in overlaps)
        candidates.extend((v,j,i) for v,i in overlaps if v>=.5)
    used=set()
    for v,j,i in sorted(candidates,reverse=True):
        if j not in used and i in free:
            used.add(j); free.remove(i); matched.append(v)
    return dict(tp=len(matched),fp=len(proposals)-len(matched),fn=len(free),ious=matched,best=max(best,default=None))


def distortion(frame,graphs):
    out=[]
    for graph in graphs:
        kind=graph['kind']; x,y,u,v=graph['box']
        digits=graph['numbers']
        if kind=='bar':
            pick=max(detect_opencv(frame[y:v,x:u]),key=lambda item:len(item.bars),default=None)
            bars=[(a+x,b+y,w,h) for a,b,w,h in pick.bars] if pick else ()
            r=analyze_chart(bars,digits)
            out.append(dict(graph=graph['graph'],kind=kind,baseline=r.baseline,verdict=r.verdict,verdict_reason=r.verdict_reason,
                            checks=[('축 시작값',r.truncated.label,r.truncated.reason),
                                    ('높이 불일치',r.mismatch.label,r.mismatch.reason)],detail=[]))
        else:
            pad=round(.18*max(u-x,v-y))
            left,top,right,bottom=clip((x,y,u,v),frame,pad)
            local=detect_pies(frame[top:bottom,left:right])
            def disk_overlap(item):
                a,b,radius=item.circle
                return iou((a+left-radius,b+top-radius,a+left+radius,b+top+radius),graph['box'])
            pick=max((item for item in local if disk_overlap(item)>=.30),key=disk_overlap,default=None)
            if pick:
                a,b,radius=pick.circle
                r=analyze_pie(frame,(a+left,b+top,radius),digits,pick.hold_reason)
                out.append(dict(graph=graph['graph'],kind=kind,checks=[('표기 비율 합계',r.sum_check.label,r.sum_check.reason),
                                                                      ('조각 크기',r.size_check.label,r.size_check.reason)],
                                detail=[dict(text=t.text,measured=t.measured,delta=t.difference) for t in r.rows]))
            else:
                out.append(dict(graph=graph['graph'],kind=kind,checks=[('조각 크기','판단 보류','원판 경계를 복원하지 못했습니다.')],detail=[]))
    return out


def prf(tp,fp,fn):
    return dict(precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,tp=tp,fp=fp,fn=fn)


def aggregate(cases, settings):
    results={}
    for key,arm in settings.items():
        rated=[c['arms'][key] for c in cases if c['arms'][key]['detection'] is not None]
        det=prf(*(sum(c['detection'][k] for c in rated) for k in ('tp','fp','fn')))
        matched=[v for c in rated for v in c['detection']['ious']]
        det.update(images=len(rated),truth=det['tp']+det['fn'],matched_iou=float(np.mean(matched)) if matched else None)
        numeric=[c['arms'][key] for c in cases if c['tokens'] or c['full_review']]
        counts=Counter(r['state'] for c in numeric for r in c['numbers'])
        num=prf(counts['맞음'],counts['오독']+counts['추가'],counts['오독']+counts['누락'])
        num.update(images=len(numeric),truth=num['tp']+num['fn'],states=dict(counts))
        exact=[c['oracle'][arm['ocr']] for c in cases if arm['ocr'] in c['oracle']]
        check=Counter(r['state'] for c in exact for r in c)
        oracle=prf(check['맞음'],check['오독']+check['추가'],check['오독']+check['누락'])
        oracle.update(images=len(exact),truth=oracle['tp']+oracle['fn'])
        results[key]=dict(config=arm,detection=det,e2e=num,ocr=oracle,
                          **statistics([c['arms'][key]['ms'] for c in cases if not c['read_error']]))
    return results


class Pipeline:
    def __init__(self,prior,development_rows,extra=None):
        self.frozen=load_json(prior/'selected_settings.json')
        for path, expected in self.frozen['checkpoint_hashes'].items():
            if digest(Path(path).read_bytes())!=expected:
                raise ValueError('1차 체크포인트 무결성 검사 실패')
        self.predictors={k:predictor(k,prior,development_rows,self.frozen['detectors'][k]['final']['settings'])
                         for k in ('yolo','faster')}
        self.thresholds={k:self.frozen['detectors'][k]['final']['settings']['confidence'] for k in self.predictors}
        self.hashes=dict(self.frozen['checkpoint_hashes'])
        if extra is not None:
            path=extra/'full'
            self.predictors['yolos'], record=build_predictor('yolo',path,development_rows,nms=.45)
            self.thresholds['yolos']=.25
            self.hashes[str(path/'yolo'/'best.pt')]=record['checkpoint_sha256']
        self.engine=Engine('paddle',prior,ROOT/'runs'/'benchmark')
        self.options={k:v['settings'] for k,v in self.frozen['ocr']['paddle'].items()}
        warm=np.full((180,250,3),248,np.uint8)
        cv2.putText(warm,'12.3%',(50,100),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,0),2)
        for predict in self.predictors.values(): predict(warm)
        for opt in self.options.values(): self.engine.predict(warm,opt)

    def case(self,row,settings,prior_case=None,oracle=False,analysis_keys=()):
        frame=read_image(Path(row['image'])); cache={}; candidates={}
        arms={} if prior_case is None else dict(prior_case['arms'])
        record=dict(row,arms=arms,read_error=frame is None,oracle={} if prior_case is None else prior_case['oracle'])
        for key,arm in settings.items():
            if key in arms:
                retained=deduplicate([token for g in arms[key]['graphs'] for token in g['numbers']])
                arms[key]['numbers']=match_numbers(retained,row['tokens'],row['full_review'])
                continue
            start=perf_counter(); proposals=[]; det_ms=0; graphs=[]; digits=[]; ocr_ms=0
            if frame is not None:
                name=arm['det']; opt=self.options[arm['ocr']]
                if key=='F' and 'E' in arms:
                    prev=arms['E']; stored=prev['graphs']
                    for g in stored:
                        cache.setdefault((json.dumps(opt,sort_keys=True),tuple(g['roi'])),
                                         (g['raw'],g.get('ocr_ms',prev['ocr_ms']/max(1,len(stored))),g['error']))
                if name not in candidates:
                    raw=self.predictors[name](frame)
                    threshold=self.thresholds[name]
                    candidates[name]=([(kind,clip(box,frame),score) for kind,box,score in raw if score>=threshold],
                                      (perf_counter()-start)*1000)
                proposals,det_ms=candidates[name]
                for i,(kind,box,score) in enumerate(proposals,1):
                    roi=reading_area(box,kind,arm['margin'],frame)
                    raw,ms,error=read_zone(self.engine,opt,frame,roi,cache)
                    if arm['retry']:
                        nums, retry,extra=refine(self.engine,opt,frame,roi,raw,cache); ms+=extra
                    else:
                        nums=find_numbers(raw); retry=[]
                    nums=[dict(t,graph=i) for t in nums]
                    graphs.append(dict(graph=i,kind=kind,box=box,score=score,roi=roi,raw=raw,numbers=nums,retry=retry,error=error,ocr_ms=ms))
                    digits.extend(nums); ocr_ms+=ms
            scored=match_numbers(deduplicate(digits),row['tokens'],row['full_review'])
            arms[key]=dict(graphs=graphs,numbers=scored,detection=detection_counts(graphs,row),
                           det_ms=det_ms,ocr_ms=ocr_ms,ms=det_ms+ocr_ms)
            if key=='F':
                arms[key]['retry_policy_v2']=True
        if oracle and not record['oracle'] and row['roi'] and row['tokens'] and frame is not None:
            a,b,c,d=row['roi']; boxes=[r['box'] for r in row['tokens']]
            bounds=clip((min(a,*[t[0] for t in boxes]),min(b,*[t[1] for t in boxes]),
                         max(c,*[t[2] for t in boxes]),max(d,*[t[3] for t in boxes])),frame,4)
            for name,opt in self.options.items():
                raw,_,_=read_zone(self.engine,opt,frame,bounds,cache)
                record['oracle'][name]=match_numbers(find_numbers(raw),row['tokens'],row['full_review'])
        for key in analysis_keys:
            arms[key]['distortion']=distortion(frame,arms[key]['graphs']) if frame is not None else []
        return record


def run_rows(pipeline,rows,settings,path,oracle=False,analysis_keys=(),previous=None):
    result=[]; old={r['id']:r for r in previous or []}
    for i,row in enumerate(rows,1):
        result.append(pipeline.case(row,settings,old.get(row['id']),oracle,analysis_keys))
        pending=path.with_suffix('.pending')
        write_json(pending,result)
        pending.replace(path)
        print(f'{path.stem} {i}/{len(rows)} {row["relative"]}',flush=True)
    return result


def rank(metrics):
    return (metrics['e2e']['f1'] or 0,-metrics['p50_ms'])


def overlap_decision(rows,metrics,selected):
    base=metrics[selected]
    failures=Counter()
    for row in rows:
        option=row['arms'][selected]
        trusted=row['oracle'].get(base['config']['ocr'],[])
        for i,item in enumerate(option['numbers'][:len(row['tokens'])]):
            if item['state']=='맞음': continue
            x,y=center(item['truth']['box'])
            covered=any(g['roi'][0]<=x<=g['roi'][2] and g['roi'][1]<=y<=g['roi'][3] for g in option['graphs'])
            if not covered:
                failures['검출 또는 OCR 영역 밖']+=1
            elif i<len(trusted) and trusted[i]['state']=='맞음':
                failures['정답 영역 OCR은 성공 · 예측 영역 OCR 오독 또는 누락']+=1
            else:
                failures['영역 안 OCR 또는 숫자 대응 오류']+=1
    return dict(anchor=selected,development_detection=base['detection'],development_e2e=base['e2e'],failures=dict(failures))


def resume_development(path):
    rows=load_json(path) if path.is_file() else None
    for row in rows or ():
        # Re-run the narrow retry arm when a prior session used the initial trigger set.
        if 'F' in row['arms'] and not row['arms']['F'].get('retry_policy_v2'):
            row['arms'].pop('F')
    return rows


def train_extra(data,prior,output):
    import benchmark.detection as detector_training
    rows=load_development(data,prior)
    # Override only this training process's initialization asset, using the same
    # v1 train/val manifest, input resolution, seed and 2-epoch budget.
    detector_training.YOLO_BASE='yolov8s.pt'
    train_detector('yolo',output/'extra_detector',rows,size=320,epochs=2,device='auto')


def experiment(data,prior,output,smoke,include_extra=False,resume=False):
    output.mkdir(parents=True,exist_ok=True)
    if not smoke and (output/'selected_settings.json').is_file():
        raise ValueError('동결 설정이 이미 있습니다. 평가 재개는 evaluate를 사용하세요.')
    real=real_inventory(data,prior,output)
    official,clean,hard=development(prior,data,output,smoke)
    real_hashes={r['sha256'] for r in real}
    if any(digest(Path(row['image']).read_bytes()) in real_hashes for row in official):
        raise ValueError('실제 이미지의 파일 복사본이 개발 데이터에서 검출되었습니다.')
    pipeline=Pipeline(prior,official,output/'extra_detector' if include_extra else None)
    plan=dict(base=ARMS,ids=[r['id'] for r in clean],selection='난도 변형 개발 E2E 숫자 F1, 동률이면 CPU 중앙값',
              single_changes=['영역 확장','영역 확장 유지 및 선별 재인식'],smoke=smoke)
    write_json(output/'experiment_plan.json',plan)
    hard_path=output/'dev_challenge_raw.json'
    previous=resume_development(hard_path) if resume else None
    base_hard=run_rows(pipeline,hard,ARMS,hard_path,oracle=True,previous=previous)
    first=aggregate(base_hard,ARMS)
    winner=max(ARMS,key=lambda name:rank(first[name]))
    wide=dict(ARMS[winner],margin='expanded'); retry=dict(wide,retry=True)
    options=dict(ARMS,E=wide,F=retry)
    decision=overlap_decision(base_hard,first,winner)
    decision['decision']=('위치 오류가 남아 YOLOv8s를 같은 개발 분할로 미세조정했고, 기준 조합에서 탐지기만 바꾼 G를 비교했다.'
                          if include_extra else '추가 모델을 포함하지 않은 실행이다.')
    write_json(output/'detector_decision.json',decision)
    if include_extra:
        options['G']=dict(ARMS[winner],det='yolos')
    hard_result=run_rows(pipeline,hard,options,output/'dev_challenge_raw.json',previous=base_hard)
    hard_scores=aggregate(hard_result,options)
    selected=max(options,key=lambda name:rank(hard_scores[name]))
    clean_path=output/'dev_clean_raw.json'
    previous_clean=resume_development(clean_path) if resume else None
    clean_result=run_rows(pipeline,clean,options,clean_path,oracle=True,previous=previous_clean)
    write_json(output/'development_metrics.json',dict(clean=aggregate(clean_result,options),challenge=hard_scores))
    freeze=dict(selected=selected,anchor=winner,settings=options,hashes=pipeline.hashes,
                margins=MARGINS,retry_policy=RETRY_POLICY,paddle_settings=pipeline.options,
                plan=plan,real_fingerprints=[(row['id'],row['sha256']) for row in real])
    write_json(output/'selected_settings.json',freeze)
    if smoke:
        examples=run_rows(pipeline,clean[:1],options,output/'real_raw.json',oracle=True,analysis_keys=('A',selected))
        write_json(output/'inventory.json',clean[:1])
        write_json(output/'real_metrics.json',aggregate(examples,options))
        return
    evaluate_real(pipeline,real,output,freeze)


def evaluate_real(pipeline,real,output,freeze,resume=False):
    if [[r['id'],digest(Path(r['image']).read_bytes())] for r in real] != [list(v) for v in freeze['real_fingerprints']]:
        raise ValueError('실제 평가 입력이 선정 이후 변경되었습니다.')
    if pipeline.hashes!=freeze['hashes'] or pipeline.options!=freeze['paddle_settings']:
        raise ValueError('동결 이후 체크포인트 또는 OCR 파라미터가 변경되었습니다.')
    path=output/'real_raw.json'; options=freeze['settings']; selected=freeze['selected']
    previous=load_json(path) if resume and path.is_file() else None
    cases=run_rows(pipeline,real,options,path,oracle=True,analysis_keys=tuple(dict.fromkeys(('A',selected))),previous=previous)
    write_json(output/'real_metrics.json',aggregate(cases,options))


def evaluate_shard(pipeline,real,output,freeze,index,total):
    if [[r['id'],digest(Path(r['image']).read_bytes())] for r in real]!=freeze['real_fingerprints']:
        raise ValueError('실제 평가 입력이 선정 이후 변경되었습니다.')
    if pipeline.hashes!=freeze['hashes'] or pipeline.options!=freeze['paddle_settings']:
        raise ValueError('동결 이후 체크포인트 또는 OCR 파라미터가 변경되었습니다.')
    origin=output/'real_raw.json'; target=output/f'real_shard_{index:02d}.json'
    previous=load_json(target) if target.is_file() else (load_json(origin) if origin.is_file() else [])
    run_rows(pipeline,real[index::total],freeze['settings'],target,oracle=True,
             analysis_keys=tuple(dict.fromkeys(('A',freeze['selected']))),previous=previous)


def combine_shards(output,total):
    frozen=load_json(output/'selected_settings.json')
    inventory=load_json(output/'inventory.json')
    rows=[]
    for index in range(total):
        part=load_json(output/f'real_shard_{index:02d}.json')
        if [r['id'] for r in part]!=[r['id'] for r in inventory[index::total]]:
            raise ValueError(f'실제 이미지 분할 {index} 실행 결과가 불완전합니다.')
        rows.extend(part)
    by_id={r['id']:r for r in rows}
    cases=[by_id[r['id']] for r in inventory]
    write_json(output/'real_raw.json',cases)
    write_json(output/'real_metrics.json',aggregate(cases,frozen['settings']))
    write_json(output/'runtime.json',dict(real_workers=total,selection_workers=1,
               timing_note='실제 이미지별 CPU 시간은 다른 평가 이미지의 처리와 겹칠 수 있다. 개발 선정은 단일 프로세스에서 진행했다.'))


def main():
    parser=argparse.ArgumentParser(description='저장 그래프 2차 모델링')
    parser.add_argument('stage',choices=('run','evaluate','combine','render','verify','train-extra'))
    parser.add_argument('--data',type=Path,default=DATA)
    parser.add_argument('--prior',type=Path,default=V1)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--include-extra',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--shard',type=int)
    parser.add_argument('--shards',type=int,default=1)
    args=parser.parse_args()
    output=args.output.resolve()/ 'smoke' if args.smoke else args.output.resolve()
    if args.stage=='run':
        experiment(args.data.resolve(),args.prior.resolve(),output,args.smoke,args.include_extra,args.resume)
    elif args.stage=='train-extra':
        train_extra(args.data.resolve(),args.prior.resolve(),output)
    elif args.stage=='evaluate':
        frozen=load_json(output/'selected_settings.json')
        inputs=(load_json(output/'inventory.json') if args.shard is not None else
                real_inventory(args.data.resolve(),args.prior.resolve(),output))
        rows=load_development(args.data.resolve(),args.prior.resolve())
        pipeline=Pipeline(args.prior.resolve(),rows,output/'extra_detector' if 'G' in frozen['settings'] else None)
        if args.shard is None:
            evaluate_real(pipeline,inputs,output,frozen,args.resume)
        else:
            if not 0<=args.shard<args.shards:
                parser.error('분할 번호는 0 이상, 분할 수 미만이어야 합니다.')
            evaluate_shard(pipeline,inputs,output,frozen,args.shard,args.shards)
    elif args.stage=='combine':
        combine_shards(output,args.shards)
    elif args.stage=='verify':
        from .v2_report import verify
        verify(output)
    else:
        from .v2_report import report
        report(output,args.prior.resolve())


if __name__=='__main__':
    main()
