import tkinter as tk
from tkinter import ttk, messagebox
from raster_engine import RasterEngine
from virtual_grid import VirtualGrid


class GridPainter(tk.Canvas):
    def __init__(self, parent, grid: VirtualGrid):
        super().__init__(parent, bg="#ffffff", highlightthickness=1, highlightbackground="#cbd5e1")
        self.grid = grid
        self.cell_size = 22
        self.bind("<Configure>", lambda _: self.redraw())
        self.bind("<MouseWheel>", self._on_wheel)

    def _on_wheel(self, event):
        if event.delta > 0:
            self.cell_size = min(50, self.cell_size + 2)
        else:
            self.cell_size = max(8, self.cell_size - 2)
        self.redraw()

    def set_zoom(self, size: int):
        self.cell_size = size
        self.redraw()

    def redraw(self):
        self.delete("all")
        cw = self.winfo_width()
        ch = self.winfo_height()
        if cw < 20 or ch < 20:
            return

        cs = self.cell_size
        cx = cw // 2
        cy = ch // 2

        cols_half = cw // (2 * cs) + 1
        rows_half = ch // (2 * cs) + 1

        for (gx, gy), intensity in self.grid.pixels.items():
            x0 = cx + gx * cs
            y0 = cy - (gy + 1) * cs
            x1 = x0 + cs
            y1 = y0 + cs
            r = int(round(255 - intensity * (255 - 29)))
            g = int(round(255 - intensity * (255 - 78)))
            b = int(round(255 - intensity * (255 - 216)))
            color = f"#{r:02x}{g:02x}{b:02x}"
            self.create_rectangle(x0, y0, x1, y1, fill=color, outline="")

        for i in range(-cols_half, cols_half + 1):
            x = cx + i * cs
            self.create_line(x, 0, x, ch, fill="#e2e8f0")
            if i != 0 and (cs >= 18 or i % 2 == 0):
                self.create_text(x + cs // 2, cy + 10, text=str(i), fill="#64748b", font=("Segoe UI", 8))

        for j in range(-rows_half, rows_half + 1):
            y = cy - j * cs
            self.create_line(0, y, cw, y, fill="#e2e8f0")
            if j != 0 and (cs >= 18 or j % 2 == 0):
                self.create_text(cx - 12, y - cs // 2, text=str(j), fill="#64748b", font=("Segoe UI", 8))

        self.create_line(0, cy, cw, cy, fill="#0f172a", width=2)
        self.create_line(cx, 0, cx, ch, fill="#0f172a", width=2)
        self.create_text(cx - 10, cy + 10, text="0", fill="#0f172a", font=("Segoe UI", 8, "bold"))
        self.create_text(cw - 14, cy - 12, text="X", fill="#0f172a", font=("Segoe UI", 9, "bold"))
        self.create_text(cx + 12, 12, text="Y", fill="#0f172a", font=("Segoe UI", 9, "bold"))


class RasterApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("ЛР №4: Базовые растровые алгоритмы (ЦДА, Брезенхем, Ву, Кастл-Питвей)")
        self.root.geometry("1220x740")

        self.grid = VirtualGrid()
        self._build_ui()
        self.draw_primitive()

    def _build_ui(self):
        ctrl = ttk.LabelFrame(self.root, text="Параметры растеризации", padding=8)
        ctrl.pack(fill="x", padx=10, pady=6)

        tk.Label(ctrl, text="Алгоритм:").grid(row=0, column=0, padx=4, sticky="w")
        self.algos = [
            "1. Пошаговый алгоритм (отрезок)",
            "2. Алгоритм ЦДА / DDA (отрезок)",
            "3. Алгоритм Брезенхема (отрезок)",
            "4. Алгоритм Брезенхема (окружность)",
            "5. Алгоритм Ву (сглаженный отрезок)",
            "6. Алгоритм Кастла-Питвея (отрезок)",
        ]
        self.algo_var = tk.StringVar(value=self.algos[2])
        cb = ttk.Combobox(ctrl, textvariable=self.algo_var, values=self.algos, state="readonly", width=34)
        cb.grid(row=0, column=1, padx=4)

        tk.Label(ctrl, text="X0 (Xc):").grid(row=0, column=2, padx=(10, 2))
        self.x0_var = tk.IntVar(value=-8)
        ttk.Spinbox(ctrl, from_=-40, to=40, textvariable=self.x0_var, width=5).grid(row=0, column=3)

        tk.Label(ctrl, text="Y0 (Yc):").grid(row=0, column=4, padx=(8, 2))
        self.y0_var = tk.IntVar(value=-5)
        ttk.Spinbox(ctrl, from_=-30, to=30, textvariable=self.y0_var, width=5).grid(row=0, column=5)

        tk.Label(ctrl, text="X1 (R):").grid(row=0, column=6, padx=(8, 2))
        self.x1_var = tk.IntVar(value=11)
        ttk.Spinbox(ctrl, from_=-40, to=40, textvariable=self.x1_var, width=5).grid(row=0, column=7)

        tk.Label(ctrl, text="Y1:").grid(row=0, column=8, padx=(8, 2))
        self.y1_var = tk.IntVar(value=7)
        ttk.Spinbox(ctrl, from_=-30, to=30, textvariable=self.y1_var, width=5).grid(row=0, column=9)

        ttk.Button(ctrl, text="▶ Построить", command=self.draw_primitive).grid(row=0, column=10, padx=(12, 4))
        ttk.Button(ctrl, text="Очистить", command=self.clear_all).grid(row=0, column=11, padx=4)
        ttk.Button(ctrl, text="Бенчмарк (100 000)", command=self.open_benchmark).grid(row=0, column=12, padx=6)
        ttk.Button(ctrl, text="Аналитика (9-10 б.)", command=self.show_analytics).grid(row=0, column=13, padx=4)

        zoom_bar = tk.Frame(self.root, padx=12)
        zoom_bar.pack(fill="x")
        tk.Label(zoom_bar, text="Масштаб сетки (px):").pack(side="left")
        self.zoom_scale = tk.Scale(
            zoom_bar, from_=10, to=44, orient="horizontal", showvalue=True, length=180,
            command=lambda v: self.painter.set_zoom(int(v))
        )
        self.zoom_scale.set(22)
        self.zoom_scale.pack(side="left", padx=6)

        self.coord_note = tk.Label(
            zoom_bar,
            text="Привязка: центр пикселя (x, y) занимает ячейку [x, x+1] × [y, y+1] на дискретной сетке.",
            fg="#334155",
            font=("Segoe UI", 9),
        )
        self.coord_note.pack(side="right")

        main_area = tk.Frame(self.root, padx=10, pady=6)
        main_area.pack(fill="both", expand=True)

        self.painter = GridPainter(main_area, self.grid)
        self.painter.pack(side="left", fill="both", expand=True)

        right_panel = ttk.LabelFrame(main_area, text="Пошаговые координаты пикселей", padding=6)
        right_panel.pack(side="right", fill="y", padx=(8, 0))

        self.log_text = tk.Text(right_panel, width=28, font=("Consolas", 9))
        self.log_text.pack(fill="both", expand=True)

    def clear_all(self):
        self.grid.clear()
        self.painter.redraw()
        self.log_text.delete("1.0", tk.END)

    def draw_primitive(self):
        self.grid.clear()
        algo = self.algo_var.get()
        x0, y0 = self.x0_var.get(), self.y0_var.get()
        x1, y1 = self.x1_var.get(), self.y1_var.get()

        if "Пошаговый" in algo:
            RasterEngine.step_by_step_line(x0, y0, x1, y1, self.grid.set_pixel)
        elif "ЦДА" in algo:
            RasterEngine.dda_line(x0, y0, x1, y1, self.grid.set_pixel)
        elif "Брезенхема (отрезок)" in algo:
            RasterEngine.bresenham_line(x0, y0, x1, y1, self.grid.set_pixel)
        elif "окружность" in algo:
            RasterEngine.bresenham_circle(x0, y0, abs(x1), self.grid.set_pixel)
        elif "Ву" in algo:
            RasterEngine.wu_line(x0, y0, x1, y1, self.grid.set_pixel)
        else:
            RasterEngine.castle_pitteway_line(x0, y0, x1, y1, self.grid.set_pixel)

        self.painter.redraw()
        self.log_text.delete("1.0", tk.END)
        lines = [f"#{i+1:02d}: ({px}, {py}) I={inten}" for i, (px, py, inten) in enumerate(self.grid.trace_log)]
        self.log_text.insert(tk.END, "\n".join(lines))

    def open_benchmark(self):
        results = self.grid.run_benchmark(100000)
        win = tk.Toplevel(self.root)
        win.title("Бенчмарк производительности (100 000 итераций)")
        win.geometry("680x420")

        canvas = tk.Canvas(win, bg="#ffffff")
        canvas.pack(fill="both", expand=True, padx=12, pady=12)

        max_val = max(results.values()) if results else 1.0
        bar_h = 34
        gap = 18
        left_margin = 180
        max_bar_w = 380

        canvas.create_text(
            340, 22, text="Время выполнения 100 000 построений (мс, меньше — лучше)",
            font=("Segoe UI", 11, "bold"), fill="#0f172a"
        )

        for idx, (name, ms) in enumerate(results.items()):
            y = 55 + idx * (bar_h + gap)
            w = int((ms / max_val) * max_bar_w)
            canvas.create_text(left_margin - 10, y + bar_h // 2, text=name, anchor="e", font=("Segoe UI", 10))
            canvas.create_rectangle(left_margin, y, left_margin + w, y + bar_h, fill="#2563eb", outline="")
            canvas.create_text(
                left_margin + w + 8, y + bar_h // 2, text=f"{ms:.2f} мс", anchor="w", font=("Segoe UI", 9, "bold")
            )

    @staticmethod
    def show_analytics():
        info = (
            "АНАЛИТИЧЕСКИЙ РАЗБОР ДЛЯ ЗАЩИТЫ (9-10 БАЛЛОВ):\n\n"
            "1. Почему ЦДА медленнее Брезенхема:\n"
            "- ЦДА на каждой итерации использует числа с плавающей точкой (float), сложение дробных приращений "
            "и вызов функции округления round(x), round(y) — это дорогие операции FPU и приведения типов.\n"
            "- Алгоритм Брезенхема оперирует исключительно целыми числами (int), сложением и побитовым сдвигом (2*err), "
            "полностью исключая деление и округление внутри цикла.\n\n"
            "2. Алгоритм Кастла-Питвея:\n"
            "Строит отрезок с помощью алгоритма Евклида через чередование двух базовых шагов (диагонального и прямого), "
            "используя только целочисленные вычитания и склейку паттернов.\n\n"
            "3. Алгоритм Ву (сглаживание):\n"
            "Вычисляет дробную часть пересечения линии с сеткой и распределяет интенсивность между двумя соседними "
            "пикселями (1 - f и f), устраняя эффект «лесенки» (алиасинга)."
        )
        messagebox.showinfo("Аналитика для отчёта", info)
