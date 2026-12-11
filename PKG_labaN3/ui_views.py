import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk


class ImageComparePanel(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, padx=10, pady=6)
        self.orig_pil: Image.Image | None = None
        self.proc_pil: Image.Image | None = None
        self._tk_orig = None
        self._tk_proc = None

        left_box = ttk.LabelFrame(self, text="Исходное изображение", padding=6)
        left_box.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        right_box = ttk.LabelFrame(self, text="Результат обработки", padding=6)
        right_box.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        self.columnconfigure(0, weight=1)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        self.canvas_orig = tk.Canvas(left_box, bg="#e5e7eb")
        self.canvas_orig.pack(fill="both", expand=True)

        self.canvas_proc = tk.Canvas(right_box, bg="#e5e7eb")
        self.canvas_proc.pack(fill="both", expand=True)

        self.canvas_orig.bind("<Configure>", lambda _: self.redraw())
        self.canvas_proc.bind("<Configure>", lambda _: self.redraw())

    def set_images(self, orig: Image.Image | None, proc: Image.Image | None):
        self.orig_pil = orig
        self.proc_pil = proc
        self.redraw()

    def set_processed(self, proc: Image.Image):
        self.proc_pil = proc
        self.redraw()

    def _draw_fit(self, canvas: tk.Canvas, pil_img: Image.Image | None, attr_name: str):
        if pil_img is None:
            return
        cw = max(canvas.winfo_width(), 10)
        ch = max(canvas.winfo_height(), 10)
        scale = min((cw - 12) / pil_img.width, (ch - 12) / pil_img.height, 1.0)
        nw = max(1, int(pil_img.width * scale))
        nh = max(1, int(pil_img.height * scale))
        resized = pil_img.resize((nw, nh), Image.Resampling.BILINEAR)
        tk_img = ImageTk.PhotoImage(resized)
        setattr(self, attr_name, tk_img)
        canvas.delete("all")
        canvas.create_image(cw // 2, ch // 2, image=tk_img, anchor="center")

    def redraw(self):
        self._draw_fit(self.canvas_orig, self.orig_pil, "_tk_orig")
        self._draw_fit(self.canvas_proc, self.proc_pil, "_tk_proc")


def show_theory_dialog():
    text = (
        "КРАТКИЕ ПОЯСНЕНИЯ ДЛЯ ЗАЩИТЫ (ВАРИАНТ 7):\n\n"
        "1. Низкочастотные фильтры (Box и Гаусс):\n"
        "Подавляют высокочастотный шум за счёт усреднения соседних пикселей. "
        "Фильтр Гаусса даёт более мягкое сглаживание без артефактов за счёт весов exp(-(x²+y²)/(2σ²)).\n\n"
        "2. Глобальная пороговая обработка (Оцу и итеративный метод):\n"
        "Вычисляет единый порог T для всего изображения. Отлично работает при бимодальной гистограмме "
        "и равномерном освещении (встроенный тест №2), но теряет детали в тенях (тест №3).\n\n"
        "3. Адаптивная пороговая обработка (лекционный алгоритм):\n"
        "Для каждого пикселя вычисляется собственный порог T(x,y) = Mean(окно K×K) - C. "
        "Единственный метод, корректно выделяющий текст и контуры при неравномерном освещении и тенях (тест №3)."
    )
    messagebox.showinfo("Пояснения к лабораторной работе", text)
