import tkinter as tk
from tkinter import filedialog, ttk, messagebox
import numpy as np
from PIL import Image

from image_processing import (
    adaptive_threshold,
    box_filter,
    gaussian_filter,
    generate_sample_images,
    global_threshold_iterative,
    global_threshold_otsu,
)
from ui_views import ImageComparePanel, show_theory_dialog


class ImageLabApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Обработка изображений — Вариант 7 (Сглаживание + Пороговая обработка)")
        self.root.geometry("1180x700")

        self.samples = generate_sample_images()
        self.orig_pil: Image.Image | None = None
        self.proc_pil: Image.Image | None = None

        self._build_ui()
        first_key = next(iter(self.samples))
        self.sample_var.set(first_key)
        self.load_sample()

    def _build_ui(self):
        top = tk.Frame(self.root, padx=10, pady=8)
        top.pack(fill="x")

        ttk.Button(top, text="Открыть своё изображение...", command=self.open_image).pack(side="left", padx=4)
        ttk.Button(top, text="Сохранить результат...", command=self.save_image).pack(side="left", padx=4)

        tk.Label(top, text="Встроенные тесты:").pack(side="left", padx=(15, 4))
        self.sample_var = tk.StringVar()
        sample_cb = ttk.Combobox(
            top, textvariable=self.sample_var, values=list(self.samples.keys()), state="readonly", width=44
        )
        sample_cb.pack(side="left", padx=4)
        sample_cb.bind("<<ComboboxSelected>>", lambda _: self.load_sample())

        ttk.Button(top, text="Пояснения к методам (для защиты)", command=show_theory_dialog).pack(side="right", padx=4)

        ctrl = ttk.LabelFrame(self.root, text="Выбор метода обработки и параметров", padding=10)
        ctrl.pack(fill="x", padx=10, pady=4)

        tk.Label(ctrl, text="Метод:").grid(row=0, column=0, sticky="w", padx=4)
        self.methods = [
            "НЧ-фильтр: Однородный усредняющий (Box)",
            "НЧ-фильтр: Фильтр Гаусса (Gaussian)",
            "Глобальный порог 1: Метод Оцу (Otsu)",
            "Глобальный порог 2: Итеративный метод (лекционный)",
            "Адаптивная пороговая обработка (лекционный алгоритм)",
        ]
        self.method_var = tk.StringVar(value=self.methods[0])
        method_cb = ttk.Combobox(
            ctrl, textvariable=self.method_var, values=self.methods, state="readonly", width=48
        )
        method_cb.grid(row=0, column=1, sticky="w", padx=4)
        method_cb.bind("<<ComboboxSelected>>", lambda _: self.update_param_state())

        tk.Label(ctrl, text="Размер окна / ядра (нечёт.):").grid(row=0, column=2, sticky="e", padx=(15, 4))
        self.ksize_var = tk.IntVar(value=5)
        self.ksize_spin = ttk.Spinbox(ctrl, from_=3, to=51, increment=2, textvariable=self.ksize_var, width=6)
        self.ksize_spin.grid(row=0, column=3, sticky="w")

        tk.Label(ctrl, text="Sigma (Гаусс):").grid(row=0, column=4, sticky="e", padx=(12, 4))
        self.sigma_var = tk.DoubleVar(value=1.5)
        self.sigma_spin = ttk.Spinbox(ctrl, from_=0.3, to=10.0, increment=0.2, textvariable=self.sigma_var, width=6)
        self.sigma_spin.grid(row=0, column=5, sticky="w")

        tk.Label(ctrl, text="Константа C (Адапт.):").grid(row=0, column=6, sticky="e", padx=(12, 4))
        self.c_var = tk.DoubleVar(value=10.0)
        self.c_spin = ttk.Spinbox(ctrl, from_=-50.0, to=100.0, increment=1.0, textvariable=self.c_var, width=6)
        self.c_spin.grid(row=0, column=7, sticky="w")

        ttk.Button(ctrl, text="▶ Применить", command=self.apply_method).grid(row=0, column=8, padx=(18, 4))

        self.info_label = tk.Label(
            self.root, text="Готово к работе.", font=("Segoe UI", 9, "bold"), fg="#1e3a8a", padx=12
        )
        self.info_label.pack(anchor="w", pady=2)

        self.compare_panel = ImageComparePanel(self.root)
        self.compare_panel.pack(fill="both", expand=True)

        self.update_param_state()

    def update_param_state(self):
        m = self.method_var.get()
        is_box = "Box" in m
        is_gauss = "Gaussian" in m
        is_adapt = "Адаптивная" in m

        self.ksize_spin.config(state="normal" if (is_box or is_gauss or is_adapt) else "disabled")
        self.sigma_spin.config(state="normal" if is_gauss else "disabled")
        self.c_spin.config(state="normal" if is_adapt else "disabled")

        if is_adapt and self.ksize_var.get() < 11:
            self.ksize_var.set(21)

    def load_sample(self):
        key = self.sample_var.get()
        if key in self.samples:
            self.orig_pil = self.samples[key].copy()
            self.proc_pil = self.orig_pil.copy()
            self.info_label.config(text=f"Загружен встроенный тест: {key}")
            self.compare_panel.set_images(self.orig_pil, self.proc_pil)

    def open_image(self):
        path = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[("Изображения", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("Все файлы", "*.*")],
        )
        if not path:
            return
        img = Image.open(path)
        if img.mode not in ("L", "RGB"):
            img = img.convert("RGB")
        self.orig_pil = img
        self.proc_pil = img.copy()
        self.info_label.config(text=f"Открыт файл: {path} ({img.width}×{img.height})")
        self.compare_panel.set_images(self.orig_pil, self.proc_pil)

    def save_image(self):
        if self.proc_pil is None:
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("BMP", "*.bmp")],
        )
        if path:
            self.proc_pil.save(path)
            messagebox.showinfo("Сохранено", f"Результат сохранён в:\n{path}")

    def apply_method(self):
        if self.orig_pil is None:
            return

        arr = np.array(self.orig_pil)
        method = self.method_var.get()

        try:
            ksize = int(self.ksize_var.get())
            if ksize < 3:
                ksize = 3
            if ksize % 2 == 0:
                ksize += 1
                self.ksize_var.set(ksize)
        except ValueError:
            ksize = 5

        if "Box" in method:
            res = box_filter(arr, ksize=ksize)
            self.info_label.config(text=f"Применён однородный НЧ-фильтр (ядро {ksize}×{ksize}).")

        elif "Gaussian" in method:
            sigma = float(self.sigma_var.get())
            res = gaussian_filter(arr, ksize=ksize, sigma=sigma)
            self.info_label.config(text=f"Применён фильтр Гаусса (ядро {ksize}×{ksize}, σ = {sigma}).")

        elif "Оцу" in method:
            res, thresh = global_threshold_otsu(arr)
            self.info_label.config(text=f"Глобальная обработка (метод Оцу): найден оптимальный порог T = {thresh}.")

        elif "Итеративный" in method:
            res, thresh = global_threshold_iterative(arr)
            self.info_label.config(text=f"Глобальная обработка (итеративный метод): порог стабилизировался на T = {thresh}.")

        else:
            c_val = float(self.c_var.get())
            res = adaptive_threshold(arr, block_size=ksize, c_const=c_val)
            self.info_label.config(
                text=f"Адаптивная обработка (лекционный алгоритм): окно {ksize}×{ksize}, константа C = {c_val}."
            )

        self.proc_pil = Image.fromarray(res)
        self.compare_panel.set_processed(self.proc_pil)
