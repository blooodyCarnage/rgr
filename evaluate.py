"""Run the reproducible verification, identification and detection experiments."""
import argparse
import csv
import json
from pathlib import Path
import platform
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from experiment_data import decode, gallery_images, read_pairs, wider_images
from experiment_metrics import calibrate, decisions, detection_metrics, roc
from face_pipeline import Analyzer, DETECTION_THRESHOLD, FaceError, ROOT, similarity, unit

HOG = cv2.HOGDescriptor((112, 112), (16, 16), (8, 8), (8, 8), 9)
METHODS = ("arcface", "hog")
NAMES = {
    "lfw": "LFW",
    "dark": "LFW, затемнение",
    "side": "LFW, боковая тень",
    "cfp_fp": "CFP-FP (поза)",
    "agedb_30": "AgeDB-30 (возраст)",
}


def darken(image, condition):
    if condition == "dark":
        gain = 0.25
    elif condition == "side":
        gain = np.linspace(0.15, 1, image.shape[1])[None, :, None]
    else:
        return image
    return np.round(image.astype(np.float32) * gain).astype(np.uint8)


def descriptors(analyzer, encoded, condition):
    try:
        face = analyzer.analyze(darken(decode(encoded), condition))
        grayscale = cv2.cvtColor(face.aligned, cv2.COLOR_BGR2GRAY)
        return face.embedding, unit(HOG.compute(grayscale).ravel())
    except FaceError:
        return None


def verification(analyzer):
    rows = []
    for name, conditions in (("lfw", ("lfw", "dark", "side")),
                             ("cfp_fp", ("cfp_fp",)), ("agedb_30", ("agedb_30",))):
        cache = {}
        for fold, index, same, first, second, first_key, second_key in read_pairs(name):
            split = "calibration" if name == "lfw" and fold < 2 else "test"
            key = (first_key, name)
            if key not in cache:
                cache[key] = descriptors(analyzer, first, name)
            reference = cache[key]
            for condition in (conditions[:1] if split == "calibration" else conditions):
                key = (second_key, condition)
                if key not in cache:
                    cache[key] = descriptors(analyzer, second, condition)
                probe = cache[key]
                scores = ([float("nan")] * len(METHODS) if reference is None or probe is None
                          else [similarity(x, y) for x, y in zip(reference, probe)])
                rows.append({"condition": condition, "fold": fold + 1, "pair": index,
                             "split": split, "same": int(same), **dict(zip(METHODS, scores))})
        print(f"Верификация: {name}, обработано {len(cache)} уникальных входов.", flush=True)
    calibration = [row for row in rows if row["split"] == "calibration"]
    thresholds = {method: calibrate([r[method] for r in calibration], [r["same"] for r in calibration])
                  for method in METHODS}
    stats, curves = {}, {}
    for name in NAMES:
        testing = [row for row in rows if row["condition"] == name and row["split"] == "test"]
        truth = [row["same"] for row in testing]
        stats[name], curves[name] = {}, {}
        for method in METHODS:
            scores = [row[method] for row in testing]
            stats[name][method] = decisions(scores, truth, thresholds[method])
            fpr, tpr, area = roc(scores, truth)
            stats[name][method]["auc"] = area
            curves[name][method] = (fpr, tpr, area)
    return rows, thresholds, stats, curves


def identification(analyzer, threshold):
    labels = [f"G{number:02}" for number in range(1, 13)] + ["Неизв."]
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    gallery, probes, samples = {}, [], {}
    timings = []
    for index, (_, group) in enumerate(gallery_images()):
        pictures = [decode(encoded) for _, encoded in group]
        if index < 12:
            try:
                gallery[index] = analyzer.analyze(pictures[0]).embedding
            except FaceError:
                pass
        for picture in pictures[1:]:
            truth = min(index, 12)
            start = time.perf_counter()
            try:
                vector = analyzer.analyze(picture).embedding
            except FaceError:
                vector = None
            elapsed = (time.perf_counter() - start) * 1000
            if vector is not None:
                timings.append(elapsed)
            probes.append((truth, vector))
        samples[index] = pictures
    records = []
    for truth, probe in probes:
        best, score = 12, None
        if probe is not None and gallery:
            best, score = max(((i, similarity(v, probe)) for i, v in gallery.items()),
                              key=lambda match: match[1])
        predicted = best if score is not None and score >= threshold else 12
        matrix[truth, predicted] += 1
        records.append({"truth": labels[truth], "predicted": labels[predicted], "score": score})
    stats = {"labels": labels, "matrix": matrix.tolist(), "accuracy": float(np.trace(matrix) / matrix.sum()),
             "known_accuracy": float(np.trace(matrix[:12, :12]) / matrix[:12].sum()),
             "unknown_rejection": float(matrix[12, 12] / matrix[12].sum()),
             "enrolled": len(gallery), "probes": int(matrix.sum()),
             "unprocessed_probes": sum(probe is None for _, probe in probes),
             "median_ms": float(np.median(timings))}
    return stats, records, samples


def detection(analyzer):
    ground, predictions = {}, []
    for key, image, targets in wider_images(120):
        ground[key] = targets
        predictions.extend((face.score, key, face.box) for face in analyzer.detect(image, threshold=0.02))
    return detection_metrics(predictions, ground, DETECTION_THRESHOLD)


def plot_roc(curves, output):
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.25), layout="constrained", sharey=True)
    for axis, method, title in zip(axes, METHODS, ("MobileFaceNet / ArcFace", "HOG")):
        for name, methods in curves.items():
            x, y, area = methods[method]
            axis.plot(x, y, label=f"{NAMES[name]} · {area:.3f}", linewidth=1.6)
        axis.plot([0, 1], [0, 1], color="#aab0b9", linestyle=":", linewidth=0.9)
        axis.set(xlim=(-0.015, 1.015), ylim=(0, 1.02), xlabel="FAR", title=title)
        axis.grid(alpha=0.2)
        axis.legend(loc="lower right", fontsize=8)
    axes[0].set_ylabel("Доля верных принятий (1 − FRR)")
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_confusion(stats, output):
    matrix = np.asarray(stats["matrix"])
    figure, axis = plt.subplots(figsize=(6.5, 5.4), layout="constrained")
    axis.imshow(matrix, cmap="Blues", vmin=0)
    for y, x in np.ndindex(matrix.shape):
        if matrix[y, x]:
            axis.text(x, y, matrix[y, x], ha="center", va="center", fontsize=8,
                      color="white" if matrix[y, x] > matrix.max() / 2 else "#16324f")
    ticks = range(len(matrix))
    axis.set_xticks(ticks, stats["labels"], rotation=45, ha="right", fontsize=8)
    axis.set_yticks(ticks, stats["labels"], fontsize=8)
    axis.set(xlabel="Решение системы", ylabel="Истинный класс")
    figure.savefig(output, dpi=180)
    plt.close(figure)


def mock_document(portrait):
    document = Image.new("RGB", (550, 330), "#f6f8fb")
    draw = ImageDraw.Draw(document)
    draw.rounded_rectangle((10, 10, 539, 319), radius=17, fill="#dce9f6", outline="#8da8c3", width=2)
    font = ImageFont.load_default(size=23)
    draw.text((35, 27), "DEMO DOCUMENT", font=font, fill="#16334e")
    draw.line((35, 64, 515, 64), fill="#8da8c3", width=2)
    rgb = Image.fromarray(cv2.cvtColor(portrait, cv2.COLOR_BGR2RGB))
    document.paste(rgb.resize((208, 208), Image.Resampling.LANCZOS), (35, 82))
    draw.text((268, 88), "Sample portrait", font=ImageFont.load_default(size=17), fill="#16334e")
    for y, length in ((135, 180), (158, 220), (181, 155)):
        draw.rounded_rectangle((268, y, 268 + length, y + 5), radius=2, fill="#98b1c9")
    draw.text((268, 262), "EDUCATIONAL SAMPLE", font=ImageFont.load_default(size=13), fill="#415d78")
    return cv2.cvtColor(np.asarray(document), cv2.COLOR_RGB2BGR)


def save_demo(analyzer, threshold, samples, output):
    output.mkdir(parents=True, exist_ok=True)
    for index in range(12):
        mock = mock_document(samples[index][0])
        try:
            reference = analyzer.analyze(mock).embedding
            match = next(
                (photo for photo in samples[index][1:]
                 if similarity(reference, analyzer.analyze(photo).embedding) >= threshold + 0.08),
                None,
            )
            other = next(
                (pictures[0] for other_id, pictures in samples.items() if other_id != index
                 and similarity(reference, analyzer.analyze(pictures[0]).embedding) < threshold - 0.08),
                None,
            )
        except FaceError:
            continue
        if match is not None and other is not None:
            break
    else:
        raise RuntimeError("Не найдены подходящие демонстрационные примеры.")

    for name, image in (("document.jpg", mock), ("match.jpg", match), ("different.jpg", other)):
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise RuntimeError(f"Не удалось сохранить {name}")
        (output / name).write_bytes(encoded.tobytes())

    # OpenCV VideoWriter may reject Unicode filenames on Windows.
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        staged = Path(directory) / "stream.avi"
        video = cv2.VideoWriter(str(staged), cv2.VideoWriter_fourcc(*"MJPG"), 15, (400, 400))
        try:
            if not video.isOpened():
                raise RuntimeError("Не удалось создать демонстрационное видео.")
            for picture in (match, other):
                frame = cv2.resize(picture, (400, 400), interpolation=cv2.INTER_LINEAR)
                for number in range(60):
                    angle = 5 * np.sin(number * np.pi / 30)
                    transform = cv2.getRotationMatrix2D((200, 200), angle, 1.02)
                    rotated = cv2.warpAffine(frame, transform, (400, 400), borderMode=cv2.BORDER_REFLECT)
                    video.write(rotated)
        finally:
            video.release()
        (output / "stream.avi").write_bytes(staged.read_bytes())


def write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-detection", action="store_true",
                        help="Пропустить WIDER FACE, если скачаны только наборы распознавания.")
    args = parser.parse_args()
    results = ROOT / "results"
    results.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    analyzer = Analyzer()
    rows, thresholds, stats, curves = verification(analyzer)
    identity, records, samples = identification(analyzer, thresholds["arcface"])
    (results / "threshold.json").write_text(json.dumps(thresholds, indent=2) + "\n", encoding="utf-8")
    write_rows(results / "verification.csv", rows)
    write_rows(results / "identification.csv", records)
    plot_roc(curves, results / "roc.png")
    plot_confusion(identity, results / "confusion.png")
    save_demo(analyzer, thresholds["arcface"], samples, ROOT / "demo")
    report = {"threshold": thresholds, "verification": stats, "identification": identity,
              "environment": {"platform": platform.platform(), "python": platform.python_version(),
                              "opencv": cv2.__version__}}
    if not args.skip_detection:
        report["detection"] = detection(analyzer)
    (results / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    print("Готово. Результаты находятся в results/.", flush=True)


if __name__ == "__main__":
    main()
