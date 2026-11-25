"""Fetch pinned pretrained models and optional datasets into the project."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
HF = "https://huggingface.co/datasets/namkuner/namkuner_face_dataset/resolve/c5cd982/"
FILES = {
    "models/face_detection_yunet_2023mar.onnx": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "data/buffalo_sc.zip": (
        "https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_sc.zip",
        "57d31b56b6ffa911c8a73cfc1707c73cab76efe7f13b675a05223bf42de47c72",
    ),
    "data/lfw.bin": (HF + "lfw.bin", "9b711dca71a47fc9f295a28514abe8cc4e457632a8d634264691398c99569593"),
    "data/cfp_fp.bin": (HF + "cfp_fp.bin", "d47cdcfe71efe12ff34438fa2254472f144eaa6f22f8ae7e210410c885fa2e43"),
    "data/agedb_30.bin": (HF + "agedb_30.bin", "1af672c0ea829b95951b12628687956fe54263614b60b0ec5af9cdfdc4480b30"),
    "data/lfw-funneled.tgz": (
        "https://ndownloader.figshare.com/files/5976015",
        "b47c8422c8cded889dc5a13418c4bc2abbda121092b3533a83306f90d900100a",
    ),
    "data/wider_face_split.zip": (
        "https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/wider_face_split.zip",
        "c7561e4f5e7a118c249e0a5c5c902b0de90bbf120d7da9fa28d99041f68a8a5c",
    ),
    "data/WIDER_val.zip": (
        "https://huggingface.co/datasets/wider_face/resolve/main/data/WIDER_val.zip",
        "f9efbd09f28c5d2d884be8c0eaef3967158c866a593fc36ab0413e4b2a58a17a",
    ),
}
RECOGNIZER_HASH = "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f"


def checksum(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def download(name):
    url, expected_hash = FILES[name]
    destination = ROOT / name
    if destination.is_file() and checksum(destination) == expected_hash:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Загрузка {name}", flush=True)
    request = Request(url, headers={"User-Agent": "rgr54-educational/1.0"})
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        path = Path(temporary.name)
    try:
        with urlopen(request, timeout=90) as source, path.open("wb") as target:
            shutil.copyfileobj(source, target)
        if checksum(path) != expected_hash:
            raise ValueError(f"Контрольная сумма не совпадает для {name}")
        path.replace(destination)
    finally:
        path.unlink(missing_ok=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", action="store_true", help="Загрузить также данные для evaluate.py")
    args = parser.parse_args()
    download("models/face_detection_yunet_2023mar.onnx")
    recognizer = ROOT / "models" / "w600k_mbf.onnx"
    if not (recognizer.is_file() and checksum(recognizer) == RECOGNIZER_HASH):
        with ZipFile(download("data/buffalo_sc.zip")) as archive:
            weights = archive.read("w600k_mbf.onnx")
        if hashlib.sha256(weights).hexdigest() != RECOGNIZER_HASH:
            raise ValueError("Контрольная сумма MobileFaceNet не совпадает")
        with tempfile.NamedTemporaryFile(dir=recognizer.parent, delete=False) as temporary:
            temporary.write(weights)
            staged = Path(temporary.name)
        try:
            staged.replace(recognizer)
        finally:
            staged.unlink(missing_ok=True)
    if args.datasets:
        for name in FILES:
            if name.startswith("data/") and name != "data/buffalo_sc.zip":
                download(name)
    print("Файлы готовы.")


if __name__ == "__main__":
    main()
