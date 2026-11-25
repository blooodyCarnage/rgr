"""Readers for pinned benchmark assets. Archives are read in place."""
from collections import defaultdict
import hashlib
from pathlib import PurePosixPath
import pickle
import random
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np

from prepare import FILES, ROOT, checksum

DATA = ROOT / "data"
SEED = 54


class BenchmarkUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {
            ("numpy", "dtype"): np.dtype,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
        }
        try:
            return allowed[module, name]
        except KeyError as error:
            raise pickle.UnpicklingError(f"Unexpected class {module}.{name}") from error


def decode(encoded):
    image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Не удалось декодировать изображение.")
    return image


def read_pairs(name):
    path = DATA / (name + ".bin")
    if checksum(path) != FILES[f"data/{name}.bin"][1]:
        raise ValueError(f"Повреждён {path.name}. Повторите python prepare.py --datasets.")
    with path.open("rb") as source:
        images, labels = BenchmarkUnpickler(source, encoding="bytes").load()
    if len(images) != 2 * len(labels) or len(labels) % 10 != 0:
        raise ValueError(f"Неожиданный формат {path.name}")
    fold_size = len(labels) // 10
    fingerprints = [hashlib.sha256(image).digest() for image in images]
    rng = random.Random(SEED)
    calibration_images = set()
    for fold in range(10):
        calibration = name == "lfw" and fold < 2
        indexes = range(fold * fold_size, (fold + 1) * fold_size)
        for same in (True, False):
            candidates = [
                i for i in indexes
                if bool(labels[i]) == same and (calibration or
                   (fingerprints[2*i] not in calibration_images
                    and fingerprints[2*i+1] not in calibration_images))
            ]
            for i in rng.sample(candidates, 50):
                fingerprints_pair = fingerprints[2*i:2*i+2]
                if calibration:
                    calibration_images.update(fingerprints_pair)
                yield fold, i, same, images[2*i], images[2*i+1], *fingerprints_pair


def gallery_images():
    groups = defaultdict(list)
    archive_path = DATA / "lfw-funneled.tgz"
    with tarfile.open(archive_path, "r|gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if not member.isfile() or path.suffix.lower() != ".jpg":
                continue
            group = groups[path.parent.name]
            if len(group) < 5:
                with archive.extractfile(member) as source:
                    group.append((path.name, source.read()))
    eligible = sorted(name for name, group in groups.items() if len(group) == 5)
    for number, name in enumerate(random.Random(SEED).sample(eligible, 16), start=1):
        yield f"G{number:02}", sorted(groups[name])


def boxes(rows):
    array = np.asarray(rows, dtype=np.float64)
    return array.reshape(-1, 4)


def wider_images(count):
    with ZipFile(DATA / "wider_face_split.zip") as archive:
        annotation_name = next(name for name in archive.namelist()
                               if name.endswith("/wider_face_val_bbx_gt.txt"))
        text = archive.read(annotation_name).decode("utf-8")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    annotations = {}
    index = 0
    while index < len(lines):
        name, number = lines[index], int(lines[index + 1])
        index += 2
        valid, ignored = [], []
        for row in lines[index:index + number]:
            x, y, w, h, _, _, _, invalid, *_ = map(int, row.split())
            if w > 0 and h > 0:
                (ignored if invalid else valid).append([x, y, w, h])
        index += number
        if number == 0 and index < len(lines) and not lines[index].lower().endswith(".jpg"):
            index += 1
        annotations[name] = (boxes(valid), boxes(ignored))
    selection = random.Random(SEED).sample(sorted(annotations), count)
    with ZipFile(DATA / "WIDER_val.zip") as archive:
        for name in selection:
            yield name, decode(archive.read("WIDER_val/images/" + name)), annotations[name]
