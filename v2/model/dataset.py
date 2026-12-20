import argparse
import csv
from dataclasses import dataclass
from math import isfinite
import os
from pathlib import Path
import random
import shutil
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import yaml

from yolo_detector import CLASS_NAME, file_digest


DATASET = Path(__file__).resolve().parent / "datasets" / "broadcast"
SPLITS = ("train", "val", "test")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".dng", ".mpo", ".pfm", ".heic"}
PREPARE = "raw/images에 전체 방송 화면, raw/labels에 같은 이름의 .txt(음성은 빈 파일), sources.csv에 영상·그래프 ID를 넣고 dataset.py split을 실행하세요."


class DataError(Exception):
    pass


@dataclass(frozen=True)
class Source:
    image: str
    video: str
    graphs: tuple[str, ...]


@dataclass(frozen=True)
class Example:
    image: Path
    label: Path
    source: Source
    boxes: tuple


def read_image(path):
    try:
        contents = path.read_bytes()
        return cv2.imdecode(np.frombuffer(contents, dtype=np.uint8), cv2.IMREAD_COLOR) if contents else None
    except (OSError, cv2.error):
        return None


def _sources(root):
    path = root / "sources.csv"
    if not path.is_file():
        raise DataError(f"출처 목록이 없습니다. {path}")
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["image", "video_id", "graph_ids"]:
            raise DataError(f"CSV 첫 줄은 image,video_id,graph_ids여야 합니다. {path}")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise DataError(f"출처 목록 형식 오류 {path}:{reader.line_num}")
            image, video, graphs = (row[key].strip() for key in reader.fieldnames)
            if (not image or "/" in image or "\\" in image or Path(image).suffix.lower() not in EXTENSIONS
                    or not video or image.casefold() in result):
                raise DataError(f"파일 이름·영상 ID 누락 또는 중복 {path}:{reader.line_num}")
            result[image.casefold()] = Source(image, video.casefold(), tuple(g.strip().casefold() for g in graphs.split("|") if g.strip()))
    if not result:
        raise DataError(f"출처에 등록된 이미지가 없습니다. {path}\n{root / 'raw' / 'images'}\n{root / 'raw' / 'labels'}")
    return result


def _boxes(label, width, height):
    rows = []
    if not label.is_file():
        raise DataError(f"라벨이 없습니다. 음성 샘플에는 빈 .txt를 만드세요. {label}")
    for line_id, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = line.split()
        try:
            if len(row) != 5 or row[0] != "0":
                raise ValueError
            cx, cy, w, h = map(float, row[1:])
            if (not all(isfinite(v) and 0 <= v <= 1 for v in (cx, cy, w, h)) or not w or not h
                    or not (-1e-6 <= cx - w / 2 <= cx + w / 2 <= 1 + 1e-6)
                    or not (-1e-6 <= cy - h / 2 <= cy + h / 2 <= 1 + 1e-6)):
                raise ValueError
        except ValueError:
            raise DataError(f"클래스 0 또는 정규화 좌표 오류 {label}:{line_id}") from None
        box = ((cx - w / 2) * width, (cy - h / 2) * height, w * width, h * height)
        if box in rows:
            raise DataError(f"중복 박스 {label}:{line_id}")
        rows.append(box)
    return tuple(rows)


def _scan(images, labels, sources, issues):
    for directory in (images, labels):
        if not directory.is_dir():
            issues.append(f"폴더가 없습니다. {directory}")
    found = []
    stems = set()
    if not images.is_dir() or not labels.is_dir():
        return found
    for path in sorted(images.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        if path.parent != images:
            issues.append(f"하위 폴더의 이미지를 세트 폴더 바로 아래에 배치하세요. {path}")
            continue
        source = sources.get(path.name.casefold())
        if source is None:
            issues.append(f"sources.csv에 등록되지 않았습니다. {path}")
            continue
        stem = path.stem.casefold()
        if stem in stems:
            issues.append(f"같은 이름의 서로 다른 이미지 확장자가 있습니다. {path}")
            continue
        stems.add(stem)
        label = labels / f"{path.stem}.txt"
        image = read_image(path)
        if image is None:
            issues.append(f"이미지를 읽을 수 없습니다. {path}")
            continue
        if min(image.shape[:2]) < 10:
            issues.append(f"이미지의 너비와 높이는 각각 10픽셀 이상이어야 합니다. {path}")
            continue
        try:
            boxes = _boxes(label, image.shape[1], image.shape[0])
            if len(boxes) != len(source.graphs):
                raise DataError(f"박스 수와 graph_ids 수가 다릅니다. {path}")
        except (DataError, OSError, UnicodeError) as error:
            issues.append(str(error))
            continue
        found.append(Example(path, label, source, boxes))
    for label in labels.rglob("*.txt"):
        if label.parent != labels or label.stem.casefold() not in stems:
            issues.append(f"이미지와 짝이 없는 라벨입니다. {label}")
    return found


def _assert_complete(examples, sources, issues):
    actual = {example.source.image.casefold() for example in examples}
    for name in sorted(sources.keys() - actual):
        issues.append(f"검증을 통과한 이미지·라벨 쌍이 없습니다. {sources[name].image}")


def _raise_if(issues):
    if issues:
        more = f"\n외 {len(issues) - 25}개" if len(issues) > 25 else ""
        raise DataError("\n".join(issues[:25]) + more)


def _check_yaml(root):
    path = root / "data.yaml"
    if not path.is_file():
        raise DataError(f"데이터 설정이 없습니다. {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    configured_root = data.get("path") if isinstance(data, dict) else None
    if (not isinstance(data, dict) or data.get("names") != {0: CLASS_NAME}
            or any(data.get(split) != f"images/{split}" for split in SPLITS)
            or (configured_root is not None and
                (not isinstance(configured_root, str) or Path(configured_root).resolve() != root.resolve()))):
        raise DataError(f"클래스 0 및 images/train, images/val, images/test를 확인하세요. {path}")


def _identities(example):
    return (
        ("영상", example.source.video),
        *(("그래프", graph) for graph in example.source.graphs),
        ("동일 이미지", file_digest(example.image)),
    )


def validate(root=DATASET, *, training=False, test=False):
    _check_yaml(root)
    sources = _sources(root)
    issues = []
    sets = {name: _scan(root / "images" / name, root / "labels" / name, sources, issues) for name in SPLITS}
    _assert_complete([example for examples in sets.values() for example in examples], sources, issues)
    identities = {}
    names = {}
    for split, examples in sets.items():
        for example in examples:
            previous_split = names.setdefault(example.source.image.casefold(), split)
            if previous_split != split:
                issues.append(f"동일 파일 이름이 {previous_split}/{split}에 있습니다. {example.image}")
            for kind, identity in _identities(example):
                previous_split, previous = identities.setdefault((kind, identity), (split, example.image))
                if previous_split != split:
                    issues.append(f"{kind} 출처가 {previous_split}/{split}에 섞였습니다. {previous.name} ↔ {example.image.name}")
    if training:
        for name in ("train", "val"):
            if not any(example.boxes for example in sets[name]):
                issues.append(f"{name}에 그래프가 있는 이미지·라벨이 필요합니다. {root / 'images' / name} / {root / 'labels' / name}")
    if test and not sets["test"]:
        issues.append(f"평가 이미지가 없습니다. {root / 'images' / 'test'} / {root / 'labels' / 'test'}")
    _raise_if(issues)
    return sets


def _grouped(examples):
    parents = list(range(len(examples)))

    def leader(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    seen = {}
    for index, example in enumerate(examples):
        for identity in _identities(example):
            other = seen.setdefault(identity, index)
            parents[leader(index)] = leader(other)
    groups = {}
    for index, example in enumerate(examples):
        groups.setdefault(leader(index), []).append(example)
    return list(groups.values())


def split_dataset(root=DATASET, seed=42):
    _check_yaml(root)
    sources = _sources(root)
    issues = []
    examples = _scan(root / "raw" / "images", root / "raw" / "labels", sources, issues)
    _assert_complete(examples, sources, issues)
    _raise_if(issues)
    groups = _grouped(examples)
    random.Random(seed).shuffle(groups)
    groups.sort(key=len, reverse=True)
    positives = [group for group in groups if any(example.boxes for example in group)]
    free = {name: [] for name in SPLITS}
    for name, group in zip(SPLITS, positives):
        free[name].extend(group)
    assigned = {id(group) for group in positives[:3]}
    negatives = [group for group in groups if id(group) not in assigned and not any(example.boxes for example in group)]
    # 가능할 때 그래프가 없는 독립 그룹도 평가 세트와 학습 세트에 배치한다.
    for name in ("test", "train"):
        if negatives and not any(not item.boxes for item in free[name]):
            group = negatives.pop() if name == "test" else negatives.pop(0)
            free[name].extend(group)
            assigned.add(id(group))
    targets = dict(zip(SPLITS, (0.70, 0.15, 0.15)))
    for group in groups:
        if id(group) in assigned:
            continue
        name = max(SPLITS, key=lambda split: targets[split] * len(examples) - len(free[split]))
        free[name].extend(group)
    copies = {}
    for name, group in free.items():
        for example in group:
            copies[root / "images" / name / example.image.name] = example.image
            copies[root / "labels" / name / example.label.name] = example.label
    for folder in (root / kind / name for kind in ("images", "labels") for name in SPLITS):
        for path in folder.rglob("*"):
            if path.is_file() and path.suffix.lower() in EXTENSIONS | {".txt"} and path not in copies:
                issues.append(f"기존 분할과 충돌합니다. 기존 결과를 보관하거나 새 데이터 루트에서 분할하세요. {path}")
    for target, origin in copies.items():
        if target.is_file() and file_digest(target) != file_digest(origin):
            issues.append(f"기존 파일 내용과 충돌합니다. {target}")
    _raise_if(issues)
    for name in SPLITS:
        (root / "images" / name).mkdir(parents=True, exist_ok=True)
        (root / "labels" / name).mkdir(parents=True, exist_ok=True)
    for target, origin in copies.items():
        if not target.exists():
            with TemporaryDirectory(dir=target.parent) as temporary:
                staged = Path(temporary) / target.name
                shutil.copy2(origin, staged)
                os.replace(staged, target)
    return validate(root)


def main():
    parser = argparse.ArgumentParser(description="방송 영상·원본 그래프 단위 데이터 분할 및 검증")
    parser.add_argument("command", choices=("split", "validate"))
    parser.add_argument("--root", type=Path, default=DATASET)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        sets = split_dataset(args.root, args.seed) if args.command == "split" else validate(args.root, training=True)
    except (DataError, OSError, UnicodeError, yaml.YAMLError) as error:
        print(f"데이터 준비 오류\n{error}\n{PREPARE}", file=sys.stderr)
        return 2
    for name, examples in sets.items():
        positives = sum(bool(example.boxes) for example in examples)
        print(f"{name} · 이미지 {len(examples)}장 / 그래프 있음 {positives}장 / 그래프 없음 {len(examples) - positives}장")
    return 0


if __name__ == "__main__":
    sys.exit(main())
