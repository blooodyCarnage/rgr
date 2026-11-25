"""Face localization, five-point alignment and embedding extraction."""
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
DETECTOR_NAME = "face_detection_yunet_2023mar.onnx"
RECOGNIZER_NAME = "w600k_mbf.onnx"
DETECTION_THRESHOLD = 0.65
DEFAULT_THRESHOLD = 0.35
TEMPLATE = np.array([
    [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
    [41.5493, 92.3655], [70.7299, 92.2041],
], dtype=np.float32)


class FaceError(ValueError):
    """Input that cannot be processed unambiguously."""


@dataclass(frozen=True)
class Detection:
    box: np.ndarray  # x, y, width, height
    landmarks: np.ndarray
    score: float


@dataclass(frozen=True)
class Face:
    detection: Detection
    aligned: np.ndarray
    embedding: np.ndarray


def read_image(path):
    with Image.open(path) as source:
        rgb = np.asarray(ImageOps.exif_transpose(source).convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def calibrated_threshold():
    config = ROOT / "results" / "threshold.json"
    if not config.is_file():
        return DEFAULT_THRESHOLD
    threshold = float(json.loads(config.read_text(encoding="utf-8"))["arcface"])
    if not np.isfinite(threshold) or not -1 <= threshold <= 1:
        raise ValueError("Некорректный порог в results/threshold.json.")
    return threshold


def align(image, points):
    # Least squares fit to x'=a*x-b*y+tx, y'=b*x+a*y+ty.
    x, y = np.asarray(points, dtype=np.float64).T
    ones, zeros = np.ones(len(x)), np.zeros(len(x))
    design = np.empty((2 * len(x), 4))
    design[0::2] = np.column_stack((x, -y, ones, zeros))
    design[1::2] = np.column_stack((y, x, zeros, ones))
    coeffs, _, rank, _ = np.linalg.lstsq(design, TEMPLATE.ravel(), rcond=None)
    a, b, tx, ty = coeffs
    if rank < 4 or not np.isfinite(coeffs).all() or np.hypot(a, b) < 1e-6:
        raise FaceError("Не удалось выровнять лицо по ключевым точкам.")
    matrix = np.array([[a, -b, tx], [b, a, ty]])
    return cv2.warpAffine(image, matrix, (112, 112), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def unit(vector):
    magnitude = float(np.linalg.norm(vector))
    if magnitude < 1e-8 or not np.isfinite(magnitude):
        raise FaceError("Не удалось получить признаки лица.")
    return np.asarray(vector / magnitude, dtype=np.float32)


def similarity(left, right):
    return float(np.clip(np.dot(left, right), -1.0, 1.0))


class Analyzer:
    """Owns the OpenCV detector and the CPU inference session."""

    def __init__(self, models=ROOT / "models"):
        detector = models / DETECTOR_NAME
        recognizer = models / RECOGNIZER_NAME
        if not detector.is_file() or not recognizer.is_file():
            raise FileNotFoundError("Веса моделей отсутствуют. Выполните python prepare.py.")
        # Loading bytes also works when the project path contains Cyrillic.
        self.detector = cv2.FaceDetectorYN.create(
            "onnx", detector.read_bytes(), b"", (320, 320), DETECTION_THRESHOLD, 0.3, 5000
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.encoder = ort.InferenceSession(
            recognizer.read_bytes(), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.encoder.get_inputs()[0].name

    def detect(self, image, threshold=DETECTION_THRESHOLD):
        height, width = image.shape[:2]
        if height < 2 or width < 2:
            return []
        longest = max(width, height)
        scale = np.clip(longest, 192, 1280) / longest
        new_width = max(2, round(width * scale))
        new_height = max(2, round(height * scale))
        sized = image
        if (new_width, new_height) != (width, height):
            interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
            sized = cv2.resize(image, (new_width, new_height), interpolation=interpolation)
        self.detector.setInputSize((new_width, new_height))
        self.detector.setScoreThreshold(threshold)
        _, rows = self.detector.detect(sized)
        coordinates = np.array([width / new_width, height / new_height], dtype=np.float32)
        if rows is None:
            return []
        return [
            Detection(row[:4] * np.tile(coordinates, 2),
                      row[4:14].reshape(5, 2) * coordinates, float(row[14]))
            for row in rows
        ]

    def embed(self, aligned):
        blob = cv2.dnn.blobFromImage(
            aligned, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True
        )
        vector = self.encoder.run(None, {self.input_name: blob})[0].ravel()
        return unit(vector)

    def analyze(self, image):
        detections = self.detect(image)
        if not detections:
            raise FaceError("Лицо не обнаружено. Добавьте света или приблизьтесь к камере.")
        if len(detections) > 1:
            raise FaceError("Обнаружено несколько лиц. Оставьте в кадре одно лицо.")
        detection = detections[0]
        aligned = align(image, detection.landmarks)
        return Face(detection, aligned, self.embed(aligned))
