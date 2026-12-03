"""Desktop application for document portrait verification."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import queue
import time
import tkinter as tk
from tkinter import filedialog, simpledialog, ttk

import cv2
from PIL import Image, ImageTk

from face_pipeline import Analyzer, FaceError, ROOT, calibrated_threshold, read_image, similarity
from video_source import VideoSource

BG = "#eff3f8"
PANEL = "#ffffff"
INK = "#15263e"
MUTED = "#51637b"
ACCENT = "#194db2"
SUCCESS = "#086144"
FAILURE = "#a32d3b"
IMAGE_FILES = [("Изображения", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"), ("Все файлы", "*.*")]
VIDEO_FILES = [("Видео", "*.avi *.mp4 *.mov *.mkv *.wmv"), ("Все файлы", "*.*")]
DEMO = ROOT / "demo"


def annotated(image, face):
    canvas = image.copy()
    x, y, width, height = map(round, face.detection.box)
    line_width = max(1, round(max(canvas.shape[:2]) / 250))
    color = (27, 163, 61)
    cv2.rectangle(canvas, (x, y), (x + width, y + height), color, line_width)
    for point in face.detection.landmarks:
        cv2.circle(canvas, tuple(map(round, point)), line_width + 1, color, -1)
    return canvas


class Preview(tk.Label):
    def __init__(self, parent, hint):
        super().__init__(parent, bg="#e8eef6", fg=MUTED, text=hint, font=("Segoe UI", 11))
        self.hint = hint
        self.picture = None
        self.original = None
        self.bind("<Configure>", lambda _: self._draw())

    def show(self, frame):
        self.original = frame
        self._draw()

    def _draw(self):
        if self.original is None:
            self.picture = None
            self.configure(image="", text=self.hint)
            return
        width, height = self.winfo_width(), self.winfo_height()
        if min(width, height) < 4:
            return
        rgb = cv2.cvtColor(self.original, cv2.COLOR_BGR2RGB)
        photo = Image.fromarray(rgb)
        photo.thumbnail((width - 2, height - 2), Image.Resampling.LANCZOS)
        self.picture = ImageTk.PhotoImage(photo)
        self.configure(image=self.picture, text="")


class App:
    def __init__(self, root):
        self.root = root
        self.analyzer = None
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.source = None
        self.latest = None
        self.frames = 0
        self.last_auto = 0.0
        self.reference = None
        self.probe = None
        self.reference_image = None
        self.probe_image = None
        self.gallery = {}
        self.gallery_photos = {}
        self.gallery_window = None
        self.generation = 0
        self.threshold = calibrated_threshold()
        self.threshold_text = tk.StringVar(value=f"{self.threshold:.5f}")
        self.auto = tk.BooleanVar(value=True)
        self.camera_index = tk.StringVar(value="0")
        self._layout()
        self._submit(Analyzer, self._ready)
        root.after(35, self._poll)
        root.protocol("WM_DELETE_WINDOW", self.close)

    def _layout(self):
        root = self.root
        root.title("Верификация лица по документу · Вариант 54")
        root.configure(bg=BG)
        root.geometry("1040x735")
        root.minsize(860, 660)
        root.grid_columnconfigure(0, weight=1)
        root.grid_rowconfigure(1, weight=1)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TButton", padding=(11, 7), font=("Segoe UI", 10),
                        background="#e5edf9", foreground=INK, bordercolor="#cad6e8")
        style.configure("Primary.TButton", background=ACCENT, foreground="white")
        style.map("Primary.TButton", background=[("active", "#143b89")], foreground=[("active", "white")])

        heading = tk.Frame(root, bg=BG)
        heading.grid(row=0, column=0, sticky="ew", padx=24, pady=(19, 13))
        tk.Label(heading, text="Верификация лица по документу", font=("Segoe UI", 23, "bold"),
                 bg=BG, fg=INK).pack(anchor="w")
        tk.Label(heading, text="Загрузите портрет из документа и сравните его с фото или кадром видео.",
                 font=("Segoe UI", 11), bg=BG, fg=MUTED).pack(anchor="w", pady=(3, 0))

        pair = tk.Frame(root, bg=BG)
        pair.grid(row=1, column=0, sticky="nsew", padx=24)
        pair.grid_columnconfigure((0, 1), weight=1, uniform="photos")
        pair.grid_rowconfigure(0, weight=1)
        left, self.left = self._card(pair, 0, "Эталон из документа", "Загрузите фото страницы или портрета")
        right, self.right = self._card(pair, 1, "Проверяемое лицо", "Выберите фото, камеру или видеофайл")
        ttk.Button(left, text="Открыть документ", command=self.load_reference).pack(side="left")
        ttk.Button(left, text="Добавить в галерею", command=self.enroll).pack(side="left", padx=6)
        ttk.Button(right, width=0, text="Фото", command=self.load_probe).pack(side="left")
        ttk.Button(right, width=0, text="Камера", command=self.camera).pack(side="left", padx=4)
        ttk.Button(right, width=0, text="Видео", command=self.open_video).pack(side="left")
        ttk.Button(right, width=0, text="Стоп", command=self.stop_video).pack(side="left", padx=4)
        ttk.Button(right, width=0, text="Кадр", command=self.freeze_frame).pack(side="left")

        actions = tk.Frame(root, bg=BG)
        actions.grid(row=2, column=0, sticky="ew", padx=24, pady=12)
        ttk.Button(actions, text="Сравнить 1:1", style="Primary.TButton",
                   command=self.compare).pack(side="left")
        ttk.Button(actions, text="Поиск 1:N", command=self.search).pack(side="left", padx=8)
        ttk.Button(actions, text="Просмотр галереи", command=self.show_gallery).pack(side="left")
        tk.Label(actions, text="Порог", bg=BG, fg=INK).pack(side="left", padx=(11, 5))
        entry = ttk.Entry(actions, textvariable=self.threshold_text, width=9)
        entry.pack(side="left")
        entry.bind("<Return>", lambda _: self.apply_threshold())
        ttk.Button(actions, text="Применить", command=self.apply_threshold).pack(side="left", padx=5)
        camera_controls = tk.Frame(root, bg=BG)
        camera_controls.grid(row=5, column=0, sticky="ew", padx=24, pady=(0, 10))
        tk.Label(camera_controls, text="Индекс камеры", bg=BG, fg=INK).pack(side="left")
        ttk.Spinbox(camera_controls, from_=0, to=9, width=3,
                    textvariable=self.camera_index).pack(side="left", padx=6)
        tk.Label(camera_controls, text="0 — первая камера, 1 — следующая. Выберите индекс и нажмите «Камера».",
                 bg=BG, fg=MUTED).pack(side="left")
        tk.Checkbutton(camera_controls, text="Автопроверка видео", variable=self.auto, bg=BG,
                       activebackground=BG, fg=INK).pack(side="right")

        result = tk.Frame(root, bg=PANEL, padx=15, pady=11)
        result.grid(row=3, column=0, sticky="ew", padx=24)
        self.message = tk.Label(result, text="Загрузка моделей…", bg=PANEL, fg=INK,
                                font=("Segoe UI", 15, "bold"), anchor="w")
        self.message.pack(fill="x")
        self.details = tk.Label(result, text="YuNet · MobileFaceNet · косинусное сходство",
                                bg=PANEL, fg=MUTED, font=("Segoe UI", 10), anchor="w")
        self.details.pack(fill="x", pady=(2, 0))

        demo = tk.Frame(root, bg=BG)
        demo.grid(row=4, column=0, sticky="ew", padx=24, pady=(10, 15))
        tk.Label(demo, text="Демонстрация", bg=BG, fg=MUTED, font=("Segoe UI", 10)).pack(side="left", padx=(0, 10))
        ttk.Button(demo, text="Совпадение", command=lambda: self.demo("match")).pack(side="left")
        ttk.Button(demo, text="Другой человек", command=lambda: self.demo("different")).pack(side="left", padx=5)
        ttk.Button(demo, text="Видеопоток", command=lambda: self.demo("video")).pack(side="left")
        ttk.Button(demo, text="Галерея", command=lambda: self.demo("gallery")).pack(side="left", padx=5)

    @staticmethod
    def _card(parent, column, title, hint):
        card = tk.Frame(parent, bg=PANEL, padx=12, pady=10)
        card.grid(row=0, column=column, sticky="nsew", padx=(0, 5) if column == 0 else (5, 0))
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(1, weight=1)
        tk.Label(card, text=title, font=("Segoe UI", 13, "bold"),
                 bg=PANEL, fg=INK).grid(row=0, sticky="w", pady=(0, 8))
        preview = Preview(card, hint)
        preview.grid(row=1, sticky="nsew")
        controls = tk.Frame(card, bg=PANEL)
        controls.grid(row=2, sticky="ew", pady=(9, 0))
        return controls, preview

    def _status(self, title, detail="", color=INK):
        self.message.configure(text=title, fg=color)
        self.details.configure(text=detail)

    def _ready(self, analyzer):
        self.analyzer = analyzer
        self._status("Готово к проверке", "Эталон и проверяемое изображение должны содержать по одному лицу.")

    def _submit(self, work, on_success, *, stream=False):
        if self.pending is not None:
            return False
        self.pending = (self.worker.submit(work), on_success, self.generation if stream else None)
        return True

    def _available(self):
        if self.analyzer is None or self.pending is not None:
            return False
        return True

    def _poll(self):
        if self.pending and self.pending[0].done():
            future, success, generation = self.pending
            self.pending = None
            if generation is None or generation == self.generation:
                try:
                    success(future.result())
                except Exception as error:
                    self._status("Обработка невозможна", str(error).splitlines()[0], FAILURE)
        self._poll_stream()
        self.root.after(35, self._poll)

    def close(self):
        if self.source is not None:
            self.source.stop()
        self.worker.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()

    def _choose(self, options):
        return filedialog.askopenfilename(parent=self.root, filetypes=options)

    def load_reference(self):
        if self._available() and (path := self._choose(IMAGE_FILES)):
            self._load_image(path, reference=True)

    def load_probe(self):
        if self._available() and (path := self._choose(IMAGE_FILES)):
            self._stop_stream()
            self._load_image(path, reference=False)

    def _load_image(self, path, *, reference, after=None):
        preview = self.left if reference else self.right
        if reference:
            self.reference = self.reference_image = None
        else:
            self.probe = self.probe_image = None
        preview.show(None)
        self._status("Обработка изображения…", Path(path).name)

        def analyze_file():
            image = read_image(path)
            try:
                return image, self.analyzer.analyze(image), None
            except FaceError as error:
                return image, None, error

        def done(result):
            image, face, error = result
            preview.show(image if face is None else annotated(image, face))
            if error is not None:
                raise error
            if reference:
                self.reference, self.reference_image = face, image
            else:
                self.probe, self.probe_image = face, image
            self._status("Эталон загружен" if reference else "Проверяемое лицо загружено",
                         f"{Path(path).name}  ·  Оценка детектора {face.detection.score:.3f}")
            if after:
                after()

        self._submit(analyze_file, done)

    def apply_threshold(self):
        try:
            threshold = float(self.threshold_text.get().replace(",", "."))
            if not -1 <= threshold <= 1:
                raise ValueError
        except ValueError:
            self._status("Проверьте порог", "Введите число от −1 до 1.", FAILURE)
            return
        self.threshold = threshold
        self.threshold_text.set(f"{threshold:.5f}")
        self._status("Порог применён", f"Совпадение принимается при сходстве ≥ {threshold:.5f}.")

    def _verification(self, face):
        score = similarity(self.reference.embedding, face.embedding)
        same = score >= self.threshold
        self._status("Лица совпадают" if same else "Лица не совпадают",
                     f"Сходство {score:.4f}   ·   Порог {self.threshold:.5f}",
                     SUCCESS if same else FAILURE)

    def compare(self):
        if not self._available():
            return
        if self.reference is None:
            self._status("Загрузите эталон из документа", "Для сравнения нужен один портрет.", FAILURE)
        elif self.source is not None and self.latest is not None:
            self._analyze_frame(self.latest.copy(), self._verification)
        elif self.probe is not None:
            self._verification(self.probe)
        else:
            self._status("Выберите проверяемое лицо", "Загрузите фото или получите кадр видео.", FAILURE)

    def enroll(self):
        if not self._available():
            return
        if self.reference is None:
            self._status("Загрузите эталон из документа", "Затем добавьте его в галерею.", FAILURE)
            return
        name = simpledialog.askstring("Галерея", "Имя или метка участника", parent=self.root)
        if name and name.strip():
            self._store_reference(name.strip())
            self._status("Галерея обновлена", f"Записей в памяти этой сессии  {len(self.gallery)}")

    def _store_reference(self, name):
        self.gallery[name] = self.reference.embedding
        self.gallery_photos[name] = self.reference_image.copy()
        if self.gallery_window is not None and self.gallery_window.winfo_exists():
            self._refresh_gallery()

    def show_gallery(self):
        if self.gallery_window is not None and self.gallery_window.winfo_exists():
            self.gallery_window.lift()
            return
        window = self.gallery_window = tk.Toplevel(self.root)
        window.title("Загруженные фотографии галереи")
        window.geometry("760x540")
        window.minsize(580, 400)
        window.configure(bg=BG)
        window.grid_columnconfigure(1, weight=1)
        window.grid_rowconfigure(1, weight=1)
        self.gallery_count = tk.Label(window, bg=BG, fg=INK, anchor="w")
        self.gallery_count.grid(row=0, column=0, columnspan=2, sticky="ew", padx=14, pady=12)
        participants = tk.Frame(window, bg=BG)
        participants.grid(row=1, column=0, sticky="ns", padx=(14, 8))
        participants.grid_rowconfigure(0, weight=1)
        self.gallery_list = tk.Listbox(participants, width=24, exportselection=False,
                                       font=("Segoe UI", 11))
        self.gallery_list.grid(row=0, column=0, sticky="ns")
        scrollbar = ttk.Scrollbar(participants, command=self.gallery_list.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.gallery_list.configure(yscrollcommand=scrollbar.set)
        self.gallery_preview = Preview(window, "Галерея пуста. Загрузите документ и нажмите «Добавить в галерею».")
        self.gallery_preview.configure(wraplength=300)
        self.gallery_preview.grid(row=1, column=1, sticky="nsew", padx=(0, 14))
        tk.Label(window, text="Выберите участника слева. Фотографии хранятся до закрытия приложения.",
                 bg=BG, fg=MUTED, wraplength=540).grid(
                     row=2, column=0, columnspan=2, sticky="w", padx=14, pady=12)
        self.gallery_list.bind("<<ListboxSelect>>", self._select_gallery_photo)
        self._refresh_gallery()

    def _refresh_gallery(self):
        selected = self.gallery_list.curselection()
        name = self.gallery_list.get(selected[0]) if selected else None
        self.gallery_list.delete(0, tk.END)
        names = list(self.gallery)
        for participant in names:
            self.gallery_list.insert(tk.END, participant)
        self.gallery_count.configure(text=f"Загружено участников — {len(names)}")
        if names:
            index = names.index(name) if name in names else 0
            self.gallery_list.selection_set(index)
            self.gallery_list.see(index)
        self._select_gallery_photo()

    def _select_gallery_photo(self, event=None):
        selected = self.gallery_list.curselection()
        name = self.gallery_list.get(selected[0]) if selected else None
        self.gallery_preview.show(self.gallery_photos.get(name))

    def _identify(self, face):
        name, score = max(
            ((name, similarity(template, face.embedding)) for name, template in self.gallery.items()),
            key=lambda entry: entry[1],
        )
        known = score >= self.threshold
        self._status(f"Найдено совпадение — {name}" if known else "Участник не найден",
                     f"Лучшее сходство {score:.4f}   ·   Порог {self.threshold:.5f}"
                     f"   ·   Галерея {len(self.gallery)}",
                     SUCCESS if known else FAILURE)

    def search(self):
        if not self._available():
            return
        if not self.gallery:
            self._status("Галерея пуста", "Добавьте хотя бы один эталон.", FAILURE)
        elif self.source is not None and self.latest is not None:
            self._analyze_frame(self.latest.copy(), self._identify)
        elif self.probe is not None:
            self._identify(self.probe)
        else:
            self._status("Выберите проверяемое лицо", "Загрузите фото или получите кадр видео.", FAILURE)

    def camera(self):
        if not self._available():
            return
        try:
            index = int(self.camera_index.get())
            if not 0 <= index <= 9:
                raise ValueError
        except ValueError:
            self._status("Проверьте номер камеры", "Введите целое число от 0 до 9.", FAILURE)
            return
        self._start_stream(index)

    def open_video(self):
        if self._available() and (path := self._choose(VIDEO_FILES)):
            self._start_stream(path)

    def _start_stream(self, source):
        self._stop_stream()
        self.probe = self.probe_image = None
        self.right.show(None)
        self.last_auto = 0
        self.frames = 0
        self.source = VideoSource(source)
        self._status("Открытие видеопотока…")

    def _stop_stream(self):
        if self.source is not None:
            self.source.stop()
            self.source = None
            self.latest = None
            self.generation += 1

    def stop_video(self):
        if self.source is not None:
            self._stop_stream()
            self.probe = self.probe_image = None
            self.right.show(None)
            self._status("Видеопоток остановлен", "Можно открыть новый источник.")

    def freeze_frame(self):
        if not self._available() or self.latest is None:
            return
        frame = self.latest.copy()
        self._stop_stream()
        self.probe = self.probe_image = None

        def captured(face):
            self.probe, self.probe_image = face, frame
            if self.reference is not None:
                self._verification(face)
            else:
                self._status("Кадр сохранён для проверки", "Загрузите эталон или выберите поиск по галерее.")

        self._analyze_frame(frame, captured)

    def _analyze_frame(self, frame, after, keep=False):
        def done(face):
            self.right.show(annotated(frame, face))
            if keep:
                self.probe, self.probe_image = face, frame
            after(face)

        self._submit(lambda: self.analyzer.analyze(frame), done, stream=self.source is not None)

    def _poll_stream(self):
        if self.source is None:
            return
        try:
            frame = self.source.frames.get_nowait()
        except queue.Empty:
            frame = None
        if frame is not None:
            if self.frames == 0:
                self._status("Видеопоток открыт", "Выберите «Кадр», чтобы зафиксировать лицо.")
            self.frames += 1
            self.latest = frame
            self.right.show(frame)
        try:
            event = self.source.events.get_nowait()
        except queue.Empty:
            event = ""
        if event:
            self._stop_stream()
            if self.probe_image is not None and self.probe is not None:
                self.right.show(annotated(self.probe_image, self.probe))
            self._status(event, "Последний проверенный кадр доступен для сравнения."
                         if self.probe is not None else "")
            return
        if (frame is not None and self.auto.get() and self._available()
                and self.reference is not None and time.monotonic() - self.last_auto >= 0.5):
            self.last_auto = time.monotonic()
            self._analyze_frame(frame.copy(), self._verification, keep=True)

    def demo(self, kind):
        if not self._available():
            return
        self._stop_stream()
        self.probe = self.probe_image = None
        self.right.show(None)
        portrait = DEMO / "document.jpg"
        probe = DEMO / ("different.jpg" if kind == "different" else "match.jpg")
        if not portrait.is_file():
            self._status("Демонстрационные примеры отсутствуют",
                         "Подготовьте их командой python evaluate.py.", FAILURE)
            return

        def proceed():
            if kind == "video":
                self._start_stream(str(DEMO / "stream.avi"))
            elif kind == "gallery":
                self._store_reference("Участник А")

                def enroll_second():
                    self._store_reference("Участник Б")
                    self._load_image(probe, reference=False, after=self.search)

                self._load_image(DEMO / "different.jpg", reference=True, after=enroll_second)
            else:
                self._load_image(probe, reference=False, after=self.compare)

        self._load_image(portrait, reference=True, after=proceed)


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
