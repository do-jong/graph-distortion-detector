# YOLO11 ONNX 탐지 (ultralytics 없이 onnxruntime만으로 실행)
# 막대 모델: 막대·눈금·숫자 / 5클래스 모델: 원그래프·꺾은선 점
import numpy as np, cv2, onnxruntime as ort

YN = {0: "bar", 1: "y_tick", 2: "value_label", 3: "x_tick", 4: "pie", 5: "point"}

class OnnxYolo:
    def __init__(self, path, size=416):
        self.s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0].name; self.size = size

    def __call__(self, img, conf=0.25, iou=0.7):
        a = np.asarray(img.convert("RGB")); h, w = a.shape[:2]; S = self.size
        r = min(S / h, S / w); nh, nw = round(h * r), round(w * r)
        PH, PW = nh + (-nh) % 32, nw + (-nw) % 32          # 원래 학습·예측과 같게 32의 배수까지만 여백
        top, left = round((PH - nh) / 2 - 0.1), round((PW - nw) / 2 - 0.1)
        canvas = np.full((PH, PW, 3), 114, np.uint8)
        canvas[top:top + nh, left:left + nw] = cv2.resize(a, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.s.run(None, {self.inp: x})[0][0].T          # (N, 4+nc)
        box, sc = out[:, :4], out[:, 4:]
        cls = sc.argmax(1); cf = sc.max(1); k = cf >= conf
        box, cls, cf = box[k], cls[k], cf[k]
        x0 = (box[:, 0] - box[:, 2] / 2 - left) / r; y0 = (box[:, 1] - box[:, 3] / 2 - top) / r
        x1 = (box[:, 0] + box[:, 2] / 2 - left) / r; y1 = (box[:, 1] + box[:, 3] / 2 - top) / r
        res = []
        for c in np.unique(cls):
            m = np.where(cls == c)[0]
            b = [[float(x0[i]), float(y0[i]), float(x1[i] - x0[i]), float(y1[i] - y0[i])] for i in m]
            keep = cv2.dnn.NMSBoxes(b, cf[m].astype(float).tolist(), conf, iou)
            for j in np.array(keep).flatten():
                i = m[j]; res.append((int(c), float(cf[i]), (float(np.clip(x0[i], 0, w)), float(np.clip(y0[i], 0, h)),
                                                             float(np.clip(x1[i], 0, w)), float(np.clip(y1[i], 0, h)))))
        return res

class Detector:
    def __init__(self, bar_w="bar_model.onnx", chart_w="chart_model.onnx"):
        self.mb, self.mc = OnnxYolo(bar_w), OnnxYolo(chart_w)

    def __call__(self, img):
        cd = [(YN[c], b, s) for c, s, b in self.mc(img)]
        pies = [b for c, b, s in cd if c == "pie" and s >= 0.6]
        if pies:   # 원그래프로 보이면 5클래스 모델 결과만 사용
            p = max(pies, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            outside = [b for c, b, s in cd if c == "bar" and not (p[0] <= (b[0] + b[2]) / 2 <= p[2] and p[1] <= (b[1] + b[3]) / 2 <= p[3])]
            if len(outside) < 2: return [(c, b) for c, b, s in cd]
        out = [(YN[c], b) for c, s, b in self.mb(img)]
        out += [(c, b) for c, b, s in cd if c in ("y_tick", "point") or (c == "pie" and s >= 0.6)]
        return out
