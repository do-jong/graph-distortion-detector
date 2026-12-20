import json
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

import cv2
import numpy as np

from benchmark.prepare import digest, prepare, read_csv, write_csv, write_json
from dataset import read_image


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "datasets" / "그래프 데이터_수정"
DEFAULT_OUTPUT = ROOT / "results" / "modeling"
SEED = 42

# Visible vectors transcribed from held-out images for conservative source exclusion.
# They are used for leakage checks only. OCR truth has separately checked locations.
REAL_VECTORS = {
    "kr_basic_research": "17907 20014 20501 21179 23357 27362 29102",
    "kr_ev": "16.3 14.7 22.1", "kr_hometown_tax": "650 151 879 207 1515 352",
    "kr_injury_death": "128 138 137 113", "kr_parental_pie": "76768 107559 42 58",
    "kr_sme_export": "1155 1145 1097 1110 1200", "namu03_gyeonggi_orig": "36.0 34.7",
    "namu03_sejong_orig": "41.3 40.6", "namu03_seoul_orig": "34.9 48.7",
    "namu04_sbs_export": "26.7 26.3", "namu08_jtbc": "33 22 9 9 5 2",
    "namu09_sbs_orig": "35.2 17.4 12.0 9.5 7.7 5.3 3.4 2.6",
    "namu10_line_trunc": "84 83 77 72", "namu12_kinder": "9810 10395 10896",
    "namu12_pension": "20 25 30", "namu13_yonhaptv": "43 19 7 5 4 3 19",
    "namu14_ytn2020": "37.8 33.7 31.0 32.8 5.7 7.1 4.6 4.3 3.9 4.2 13.8 14.2",
    "namu16_ytn2022": "39.1 26.0 3.1 10.6 0.6",
    "namu18_excel_line": "78300000 39756000 5668000 6875000 11659000",
}


def guarded_path(path, data):
    source = Path(path).resolve(strict=True)
    real = (data / "실제그래프").resolve()
    if source.is_relative_to(real) or not source.is_relative_to(data.resolve()):
        raise ValueError(f"개발 manifest에 허용되지 않은 파일이 있습니다. {source}")
    return source


def image_descriptor(image):
    thumb = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA)
    values = thumb.astype(np.float32)
    centered = values - values.mean()
    return float(image.shape[1] / image.shape[0]), centered / max(1, np.linalg.norm(centered))


def decoded_hash(image):
    height, width = image.shape[:2]
    return digest(f"{width}x{height}".encode() + image.tobytes())


def values(text):
    return tuple(sorted(Decimal(value.replace(",", "")) for value in text.split() if value))


def build_development(data, output):
    data = data.resolve()
    output.mkdir(parents=True, exist_ok=True)
    real_root = data / "실제그래프"
    # Read only the three explicit image/label directories via the existing parser.
    # Never walk the parent directory recursively when collecting development files.
    rows = prepare(data, output / "source_audit", seed=SEED)
    real_paths = sorted(real_root.glob("*.png"))
    if not real_paths:
        raise ValueError(f"실제그래프 파일이 없습니다. {real_root}")
    descriptors = []
    hashes = {}
    for path in real_paths:
        image = read_image(path)
        if image is None:
            raise ValueError(f"최종 평가 이미지를 읽을 수 없습니다. {path}")
        descriptors.append((path.stem, *image_descriptor(image)))
        hashes[decoded_hash(image)] = path.stem
    real_csv = {Path(r['파일']).stem: r for r in read_csv(real_root / "정답_및_근거.csv")}
    source_urls = {r["가져온곳"] for r in real_csv.values() if "namu.wiki" not in r["가져온곳"]}
    vector_index = defaultdict(set)
    for name, vector in REAL_VECTORS.items():
        vector_index[values(vector)].add(name)
    raw = {Path(row["file"]).stem: row for row in read_csv(data / "meta.csv")}
    exclusions = defaultdict(list)
    closest = []
    for row in rows:
        file = guarded_path(row["image"], data)
        guarded_path(row["source_label"], data)
        if row["fingerprint"] in hashes:
            exclusions[row["group"]].append(f"동일 픽셀 · {hashes[row['fingerprint']]}")
        source = raw[row["id"]]["source"]
        if any(url and url in source for url in source_urls):
            exclusions[row["group"]].append(f"동일 기사 URL · {source}")
        for field in ("values", "drawn"):
            try:
                vector = values(row[field].replace("|", " "))
            except InvalidOperation:
                continue
            if len(vector) >= 2 and vector in vector_index:
                exclusions[row["group"]].append(f"동일 수치 벡터 · {', '.join(sorted(vector_index[vector]))}")
        ratio, thumb = image_descriptor(read_image(file))
        candidates = [(float(thumb.ravel() @ ref.ravel()), name) for name, aspect, ref in descriptors
                      if .82 <= ratio / aspect <= 1.22]
        if candidates:
            similarity, real_id = max(candidates)
            if similarity >= .85:
                closest.append(dict(id=row["id"], group=row["group"], real_id=real_id, similarity=similarity))
            if similarity >= .965:
                exclusions[row["group"]].append(f"유사 이미지 · {real_id} · {similarity:.3f}")
    rejected = [dict(id=r["id"], group=r["group"], split=r["new_split"], reason=" / ".join(sorted(set(exclusions[r["group"]]))))
                for r in rows if r["group"] in exclusions]
    write_csv(output / "excluded_groups.csv", rejected, ("id", "group", "split", "reason"))
    write_csv(output / "visual_overlap_review.csv", closest, ("id", "group", "real_id", "similarity"))
    kept = [r for r in rows if r["group"] not in exclusions]
    for r in kept:
        if r["fingerprint"] in hashes:
            raise RuntimeError("동일 이미지 제외 검사 실패")
    write_json(output / "development.json", kept)
    write_json(output / "data_audit.json", dict(seed=SEED, real_images=len(real_paths), excluded_groups=len(exclusions),
               excluded_images=len(rejected), splits={s: sum(r["new_split"] == s for r in kept) for s in ("train", "val", "test")}))
    return load_development(data, output)


def load_development(data, output, smoke=False):
    rows = json.loads((output / "development.json").read_text(encoding="utf-8"))
    groups = defaultdict(set)
    paths = defaultdict(set)
    for row in rows:
        guarded_path(row["image"], data)
        guarded_path(row["source_label"], data)
        groups[row["group"]].add(row["new_split"])
        paths[row["fingerprint"]].add(row["new_split"])
    if any(len(splits) > 1 for splits in (*groups.values(), *paths.values())):
        raise ValueError("개발 세트 사이에 원본 그룹 또는 동일 이미지가 섞였습니다.")
    usable = [r for r in rows if r["chart"] in ("bar", "pie") and r["boxes"] and r["new_split"] in ("train", "val")]
    if smoke:
        return [r for split in ("train", "val") for kind in ("bar", "pie")
                for r in [row for row in usable if row["new_split"] == split and row["chart"] == kind][:4]]
    return usable


def validation_rows(rows):
    output = []
    for kind, limit in (("bar", 24), ("pie", 15)):
        candidates = sorted((r for r in rows if r["new_split"] == "val" and r["chart"] == kind),
                            key=lambda row: digest(f"{SEED}:{row['id']}".encode()))
        seen = set()
        for row in candidates:
            if row["group"] not in seen:
                output.append(row)
                seen.add(row["group"])
            if len(seen) == limit:
                break
    return output
