import csv
import hashlib
import json
import math
import random
import shutil
import unicodedata
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

import yaml

from dataset import read_image


SPLITS = ("train", "val", "test")
CLASSES = ("bar", "pie")
EXPECTED = {0: "bar", 1: "y_tick", 2: "value_label", 3: "x_tick", 4: "pie", 5: "point"}
REVIEW = {f"pie_{index:05d}" for index in (1890, 1941, 1965, 2017, 2023)}
SOURCE_NOTE = """SBS 수출 비중 출처 대조

- 실제그래프/정답_및_근거.csv 8행의 namu04_sbs_export.png는 2018-10-31과 2018년 상반기 수출 비중을 기록한다.
- SBS 기사 N1004997030의 게시일은 2018-10-31 20:55다. 본문에서 해당 수출 비중 26.7%의 시점을 ‘올해 상반기’로 명시하므로 통계 기준은 2018년 상반기다. 방송편성 URL도 8뉴스 프로그램에 속하나 기사 게시각을 방송 시작각으로 사용할 근거는 없다. [SBS 기사](https://news.sbs.co.kr/news/endPage.do?cooper=SBSNEWSPROGRAM&news_id=N1004997030&plink=THUMB)
- 프로젝트에서 이 그래프를 2015년으로 분류한 ‘2번 자료’는 확인되지 않았다. 관련 비교표 원본이 확보되면 해당 행의 연도 의미를 다시 확인할 수 있다.
"""


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, columns):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def digest(value):
    return hashlib.sha256(value).hexdigest()


def normalized(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def numbers(text):
    return [Decimal(part.strip().replace(",", "")) for part in text.split("|")] if text else []


def source_key(row):
    raw = row["values"]
    if row["chart"] == "pie":
        # Sum variants modify printed values. Angle variants modify drawn geometry.
        if "합계" in row["info"] or row["cls"] == "0":
            raw = row["drawn"]
        elif "각도" not in row["info"]:
            raise ValueError("원그래프 변형의 원본 수치 필드를 확인할 수 없음")
    categories = row["cats"].split("|")
    values = numbers(raw)
    if not row["title"].strip() or not row["unit"].strip() or len(categories) != len(values) or not all(categories):
        raise ValueError("제목·항목·원본 수치·단위의 일대일 대응 누락")
    pairs = sorted((normalized(name), format(value.normalize(), "f")) for name, value in zip(categories, values))
    if len({name for name, _ in pairs}) != len(pairs):
        raise ValueError("항목 이름 중복")
    return (normalized(row["title"]), normalized(row["unit"]), tuple(pairs))


def parse_boxes(path, width, height):
    entries = defaultdict(list)
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            kind, *fields = line.split()
            kind = int(kind)
            x, y, w, h = map(float, fields)
            bounds = (x - w/2, y - h/2, x + w/2, y + h/2)
            if kind not in EXPECTED or w <= 0 or h <= 0 or not all(math.isfinite(v) and -.000002 <= v <= 1.000002 for v in bounds):
                raise ValueError
        except ValueError as error:
            raise ValueError(f"{path.name}:{line_no} 클래스 또는 좌표 오류") from error
        entries[kind].append((max(0,bounds[0])*width, max(0,bounds[1])*height,
                              min(1,bounds[2])*width, min(1,bounds[3])*height))
    return entries


def union(boxes):
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def partition(groups, seed):
    rng = random.Random(seed)
    sets = dict(zip(SPLITS, (.7, .15, .15)))
    global_counts = Counter((r["chart"], r["cls"]) for group in groups for r in group)
    assigned = {name: Counter() for name in SPLITS}
    random_order = groups.copy()
    rng.shuffle(random_order)
    for group in sorted(random_order, key=len, reverse=True):
        kinds = Counter((r["chart"], r["cls"]) for r in group)
        def cost(split):
            return sum((2 * assigned[split][key] + count - 2 * sets[split] * global_counts[key])
                       * count / global_counts[key] for key, count in kinds.items())
        split = min(SPLITS, key=cost)
        assigned[split].update(kinds)
        for row in group:
            row["new_split"] = split


def leakage(groups, field):
    crossing = [g for g in groups if len({r[field] for r in g}) > 1]
    return dict(groups=len(crossing), images=sum(map(len, crossing)))


def prepare(root, output, seed=42):
    root = root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8-sig"))
    if cfg.get("names") != EXPECTED:
        raise ValueError("검수된 라벨 스키마와 data.yaml이 다릅니다.")
    lookup = defaultdict(list)
    labels = defaultdict(list)
    for split in SPLITS:
        for image in (root / "images" / split).iterdir():
            if image.is_file():
                lookup[image.name.casefold()].append((split, image))
        for label in (root / "labels" / split).glob("*.txt"):
            labels[(split, label.stem.casefold())].append(label)
    source = read_csv(root / "meta.csv")
    counts = Counter(row["file"].casefold() for row in source)
    rows, issues, corrections, review = [], [], [], []
    keys, by_image, groups = {}, {}, {}
    for row in source:
        name = row["file"]
        stem = Path(name).stem
        locations = lookup[name.casefold()]
        if counts[name.casefold()] != 1 or len(locations) != 1:
            issues.append(dict(id=name, reason="중복 ID 또는 이미지 누락", count=len(locations)))
            continue
        old, image = locations[0]
        paired = labels[(old, stem.casefold())]
        if old != row["split"]:
            issues.append(dict(id=name, reason=f"메타 {row['split']} / 실제 {old}", count=1))
        if len(paired) != 1:
            issues.append(dict(id=name, reason="라벨 짝 누락 또는 중복", count=len(paired)))
            continue
        frame = read_image(image)
        if frame is None:
            issues.append(dict(id=name, reason="디코딩 실패", count=1))
            continue
        height, width = frame.shape[:2]
        try:
            boxes = parse_boxes(paired[0], width, height)
            if not boxes:
                raise ValueError("그래프 메타가 있는 빈 라벨 · 음성으로 간주 불가")
            group_key = source_key(row)
        except (ValueError, InvalidOperation) as error:
            review.append(dict(id=name, reason=str(error), count=1))
            continue
        pix = hashlib.sha256()
        pix.update(f"{width}x{height}".encode())
        pix.update(frame.tobytes())
        fingerprint = pix.hexdigest()
        identity = digest(repr(group_key).encode("utf-8"))[:20]
        a = keys.get(group_key)
        b = by_image.get(fingerprint)
        key = a or b or identity
        if a and b and a != b:
            groups[a].extend(groups.pop(b))
            keys = {k: a if v == b else v for k, v in keys.items()}
            by_image = {k: a if v == b else v for k, v in by_image.items()}
        keys[group_key] = key
        by_image[fingerprint] = key
        chart = row["chart"]
        truth = []
        if chart == "bar" and boxes.get(0):
            truth.append(union(boxes[0] + boxes.get(1, []) + boxes.get(2, []) + boxes.get(3, [])))
        elif chart == "pie":
            truth.extend(boxes.get(4, []))
        elif chart == "bar":
            issues.append(dict(id=name, reason="막대 클래스 박스 누락", count=1))
        verdicts = {}
        if chart == "pie":
            shown, drawn = numbers(row["values"]), numbers(row["drawn"])
            if len(shown) == len(drawn) == len(row["cats"].split("|")):
                rounding = sum(Decimal(".5") * (Decimal(10) ** min(0, val.as_tuple().exponent)) for val in shown)
                total = sum(shown)
                diff = max(abs(a-b) for a, b in zip(shown, drawn))
                verdicts = {"pie_sum": abs(total - 100) > rounding, "pie_size": diff > 2}
                if stem in REVIEW:
                    corrections.append(dict(id=stem, old_split=old, existing_label=row["cls_name"], label="정상 · 유지",
                                            values=row["values"], total=str(total), slices=row["drawn"], max_pp=str(diff),
                                            basis="원본 이미지의 표시와 meta.csv values·drawn 대조. 현 메타는 이미 정상. 위치 라벨 유지"))
                    verdicts = {"pie_sum": False, "pie_size": False}
        elif chart == "bar":
            if row["cls"] in {"0", "1", "2"}:
                verdicts = {"bar_axis": row["cls"] == "1", "bar_height": row["cls"] == "2"}
        record = dict(id=stem, image=str(image), source_label=str(paired[0]), old_split=old, chart=chart,
                      cls=row["cls"], cls_name=row["cls_name"], num_boxes=len(truth), boxes=truth,
                      elements=boxes, width=width, height=height, fingerprint=fingerprint,
                      values=row["values"], drawn=row["drawn"], cats=row["cats"], unit=row["unit"],
                      show_values=row["show_values"], show_axis=row["show_axis"], info=row["info"],
                      title=row["title"], verdicts=verdicts, scope="generated_chart")
        groups.setdefault(key, []).append(record)
        rows.append(record)

    for name in lookup.keys() - counts.keys():
        issues.append(dict(id=name, reason="메타 없는 이미지", count=len(lookup[name])))
    image_stems = {(s, path.stem.casefold()) for locations in lookup.values() for s, path in locations}
    for split, stem in labels:
        if (split, stem) not in image_stems:
            issues.append(dict(id=stem, reason="이미지 없는 라벨", count=1))
    existing = {item["id"] for item in corrections}
    for stem in sorted(REVIEW - existing):
        corrections.append(dict(id=stem, label="왜곡 평가 제외", basis="메타·이미지·구성값 대조 실패"))
    for group_id, members in groups.items():
        for row in members:
            row["group"] = group_id
    partitions = list(groups.values())
    if not partitions:
        raise ValueError("분할에 사용할 근거가 확인된 이미지가 없습니다.")
    partition(partitions, seed)
    after = leakage(partitions, "new_split")
    if after["groups"]:
        raise RuntimeError("재분할 후 누수가 검출되었습니다.")
    fingerprints = defaultdict(set)
    identities = defaultdict(set)
    for row in rows:
        fingerprints[row["fingerprint"]].add(row["new_split"])
        identities[row["group"]].add(row["new_split"])
    if any(len(splits) != 1 for splits in (*fingerprints.values(), *identities.values())):
        raise RuntimeError("그룹 또는 픽셀 복제 누수")
    rows.sort(key=lambda row: row["id"])
    write_json(output / "manifest.json", rows)
    write_csv(output / "manifest.csv", rows,
              ("id", "image", "source_label", "old_split", "new_split", "group", "chart", "cls_name", "scope", "fingerprint"))
    write_csv(output / "data_issues.csv", issues, ("id", "reason", "count"))
    write_csv(output / "needs_review.csv", review, ("id", "reason", "count"))
    write_csv(output / "pie_review.csv", corrections,
              ("id", "old_split", "existing_label", "label", "values", "total", "slices", "max_pp", "basis"))
    distribution = []
    for split in SPLITS:
        for chart, label in sorted({(row["chart"], row["cls_name"]) for row in rows}):
            subset = [r for r in rows if (r["new_split"],r["chart"],r["cls_name"]) == (split,chart,label)]
            distribution.append(dict(split=split, chart=chart, label=label, images=len(subset), groups=len({r["group"] for r in subset})))
    write_csv(output / "split_counts.csv", distribution, ("split","chart","label","images","groups"))
    literal_groups = defaultdict(list)
    for row in rows:
        literal_groups[(normalized(row["title"]), normalized(row["values"]))].append(row)
    audit = dict(seed=seed, metadata=len(source), accepted=len(rows), groups=len(groups), issues=len(issues),
                 pending_review=len(review), before=leakage(partitions, "old_split"), after=after,
                 literal_title_values_before=leakage(literal_groups.values(), "old_split"),
                 duplicate_images=len(rows) - len(fingerprints),
                 box_truth=sum(bool(row["boxes"]) for row in rows), distortion_truth=sum(bool(row["verdicts"]) for row in rows),
                 ocr_value_recovery=sum(bool(row["elements"].get(2)) and row["show_values"]=="1" for row in rows),
                 split_images={split: sum(row["new_split"] == split for row in rows) for split in SPLITS},
                 split_groups={split: len({row["group"] for row in rows if row["new_split"] == split}) for split in SPLITS})
    write_json(output / "audit.json", audit)
    (output / "sbs_source.md").write_text(SOURCE_NOTE, encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False), flush=True)
    return rows


def materialize(output, rows):
    target = output / "data"
    for split in SPLITS:
        for folder in ("images", "labels"):
            (target / folder / split).mkdir(parents=True, exist_ok=True)
    for row in rows:
        if row["chart"] not in CLASSES or not row["boxes"]:
            continue
        split = row["new_split"]
        old = Path(row["image"])
        new = target / "images" / split / old.name
        if not new.exists():
            shutil.copyfile(old, new)
        width, height = row["width"], row["height"]
        labels = [f"{CLASSES.index(row['chart'])} {(a+c)/2/width:.8f} {(b+d)/2/height:.8f} {(c-a)/width:.8f} {(d-b)/height:.8f}"
                  for a,b,c,d in row["boxes"]]
        (target / "labels" / split / (old.stem + ".txt")).write_text("\n".join(labels) + "\n", encoding="ascii")
    yaml_path = target / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(dict(path=target.resolve().as_posix(), train="images/train",
                                             val="images/val", test="images/test", names=dict(enumerate(CLASSES)))),
                         encoding="utf-8")
    return yaml_path
