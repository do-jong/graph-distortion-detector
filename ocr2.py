import numpy as np, re
from PIL import Image, ImageOps
def num(t):
    t=t.replace(' ','').replace('°','')
    m=re.fullmatch(r'(\d{1,3})[.,](\d{3})',t)
    if m and m.group(1)!='0': return float(m.group(1)+m.group(2))
    m=re.search(r'\d[\d,]*\.?\d*',t)
    if not m: return None
    s=m.group().replace(',','').rstrip('.')
    try: return float(s)
    except: return None
def prep(img,box,s=3,p=4,margin=30):
    x0,y0,x1,y1=box
    c=img.crop((max(0,x0-p),max(0,y0-p),x1+p,y1+p)).convert('L')
    if np.asarray(c).mean()<128: c=ImageOps.invert(c)
    c=c.resize((c.width*s,c.height*s),Image.BICUBIC).convert('RGB')
    cv=Image.new('RGB',(c.width+2*margin,c.height+2*margin),'white'); cv.paste(c,(margin,margin)); return cv
def read(eng,img,box,s=2,short=False):
    res,_=eng(np.asarray(prep(img,box,s)))
    if not res:   # 글자가 짧아 검출이 안 되면 인식만 수행
        if short:     # 눈금용: 한 자리 숫자는 인식 점수가 0.5 밑이라 버려지므로 인식기를 직접 부른다
            import unicodedata
            r=eng.text_recognizer([np.asarray(prep(img,box,3,3,10))])[0][0]
            txt=unicodedata.normalize('NFKC',r[0]).replace('o','0').replace('O','0').replace('。','0').strip()
            if not re.fullmatch(r'\d{1,2}',txt) or float(r[1])<0.3: return None,txt
            return num(txt),txt
        r2,_=eng(np.asarray(prep(img,box,s,margin=6)),use_det=False,use_cls=False,use_rec=True)
        txt=''.join(x[1] for x in r2) if r2 else ''
        return num(txt),txt
    res=sorted(res,key=lambda x:x[0][0][0]); keep=[]
    for r in res:
        x0=r[0][0][0]; x1=r[0][1][0]
        if keep:
            px0,px1=keep[-1][0][0][0],keep[-1][0][1][0]
            ov=min(x1,px1)-max(x0,px0)
            if ov>0.3*min(x1-x0,px1-px0):
                if float(r[2])>float(keep[-1][2]): keep[-1]=r
                continue
        keep.append(r)
    txt=''.join(r[1] for r in keep)
    return num(txt),txt
