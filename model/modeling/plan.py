DETECTOR_MODELS = ("opencv", "yolo", "faster")
OCR_MODELS = ("paddle", "easyocr", "tesseract")

# Each learned-model arm starts from the same official weights. Two epochs
# per arm keep training budgets equal. NMS and confidence are validation-only.
TRAINING = {
    "yolo": {"base": (320, None), "larger": (384, None), "lr": (320, .004)},
    "faster": {"base": (320, None), "larger": (384, None), "lr": (320, .003)},
}
TRAIN_EPOCHS = 2
DETECTION_MEASURE = "IoU 0.50 일대일 매칭 F1, 동률은 CPU 중앙값 오름차순"
OCR_MEASURE = "수치·역할과 위치 일대일 F1, 동률은 CPU 중앙값 오름차순"
