"""Exercise the Tk application with the included demo fixtures (no webcam required)."""
import argparse
import json
import time
import tkinter as tk

import cv2
import numpy as np
from PIL import ImageGrab

from app import App, DEMO
from face_pipeline import FaceError, ROOT, read_image

RESULTS = ROOT / "results"


def wait_for(root, predicate, timeout=12):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        root.update()
        if predicate():
            return
        time.sleep(0.025)
    raise AssertionError("Expected GUI state did not appear")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screenshots", action="store_true")
    args = parser.parse_args()
    results = {}
    root = tk.Tk()
    app = App(root)
    root.geometry("+45+45")
    if args.screenshots:
        root.attributes("-topmost", True)

    def status():
        return str(app.message.cget("text"))

    def check(kind, expected, key, capture=False):
        app.demo(kind)
        try:
            wait_for(root, lambda: status() == expected)
        except AssertionError as error:
            raise AssertionError(f"{kind}: {status()} | {app.details.cget('text')}") from error
        results[key] = str(app.details.cget("text"))
        if args.screenshots and capture:
            root.update_idletasks()
            left, top = root.winfo_rootx(), root.winfo_rooty()
            width, height = root.winfo_width(), root.winfo_height()
            pic = ImageGrab.grab(bbox=(left, top, left + width, top + height))
            pic.save(RESULTS / f"ui-{key}.png")

    try:
        wait_for(root, lambda: app.analyzer is not None)
        app.show_gallery()
        root.update()
        assert app.gallery_list.size() == 0
        assert app.gallery_preview.original is None
        check("match", "Лица совпадают", "match", capture=True)
        check("different", "Лица не совпадают", "different")
        check("gallery", "Найдено совпадение — Участник А", "gallery")
        assert app.gallery_list.size() == 2
        assert set(app.gallery_photos) == set(app.gallery)
        app.gallery_list.selection_clear(0, tk.END)
        app.gallery_list.selection_set(1)
        app._select_gallery_photo()
        assert app.gallery_preview.original is app.gallery_photos["Участник Б"]
        app._store_reference("Участник Б")
        assert app.gallery_list.size() == 2
        app.gallery_window.destroy()
        app.show_gallery()
        root.update()
        assert app.gallery_list.size() == 2
        app.gallery_window.destroy()
        results["gallery_view"] = "Empty, populated, selection, replacement and reopening passed"
        check("video", "Лица совпадают", "video_match", capture=True)
        wait_for(root, lambda: status() == "Лица не совпадают")
        results["video_different"] = str(app.details.cget("text"))
        wait_for(root, lambda: app.source is None)
        assert app.frames >= 75, app.frames
        results["video_frames"] = app.frames
        app.demo("video")
        wait_for(root, lambda: app.frames >= 4 and app.pending is None)
        app.freeze_frame()
        wait_for(root, lambda: app.probe is not None and status() == "Лица совпадают")
        assert app.source is None
        results["frozen_frame"] = str(app.details.cget("text"))
        app.compare()
        assert status() == "Лица совпадают"
        app.threshold_text.set("nan")
        app.apply_threshold()
        assert status() == "Проверьте порог"
        results["invalid_threshold"] = status()
        photo = read_image(DEMO / "match.jpg")
        examples = {"empty": np.zeros_like(photo),
                    "multiple": cv2.hconcat([photo, photo])}
        for key, example in examples.items():
            try:
                app.analyzer.analyze(example)
            except FaceError as error:
                results[key] = str(error)
            else:
                raise AssertionError(f"Expected FaceError: {key}")
    finally:
        app.close()
    (RESULTS / "smoke.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    print("Сценарии GUI, фото и видео проверены.")


if __name__ == "__main__":
    main()
