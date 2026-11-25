"""Open webcams and video files without blocking the Tk event loop."""
import queue
import threading
import time

import cv2


class VideoSource:
    def __init__(self, source):
        self.frames = queue.Queue(maxsize=1)
        self.events = queue.SimpleQueue()
        self.closed = threading.Event()
        threading.Thread(target=self._read, args=(source,), daemon=True).start()

    def _read(self, source):
        is_file = isinstance(source, str)
        camera = cv2.VideoCapture(source, cv2.CAP_ANY) if is_file else cv2.VideoCapture(source)
        try:
            if not camera.isOpened():
                self.events.put("Не удалось открыть видео." if is_file
                                else "Камера недоступна. Проверьте подключение и разрешения.")
                return
            fps = camera.get(cv2.CAP_PROP_FPS) if is_file else 0
            delay = 1 / fps if 1 <= fps <= 120 else (1 / 25 if is_file else 0)
            deadline = time.monotonic()
            while not self.closed.is_set():
                ok, frame = camera.read()
                if not ok:
                    self.events.put("Видео завершено." if is_file else "Камера перестала передавать кадры.")
                    break
                if self.frames.full():
                    try:
                        self.frames.get_nowait()
                    except queue.Empty:
                        pass
                self.frames.put_nowait(frame)
                if is_file:
                    deadline += delay
                    self.closed.wait(max(0, deadline - time.monotonic()))
        except cv2.error:
            self.events.put("Ошибка чтения видеопотока.")
        finally:
            camera.release()

    def stop(self):
        self.closed.set()
