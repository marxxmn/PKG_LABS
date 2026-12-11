import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import tkinter as tk
from tkinter import filedialog, ttk, messagebox

from metadata_parser import find_images_in_folder, get_image_metadata


class ImageInspectorApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Анализатор графических файлов (Лабораторная работа №2)")
        self.root.geometry("1150x620")

        self.is_scanning = False
        self.cancel_flag = False
        self.all_rows = []

        self._build_ui()

    def _build_ui(self):
        toolbar = tk.Frame(self.root, padx=10, pady=8)
        toolbar.pack(fill="x")

        ttk.Button(toolbar, text="Выбрать файлы...", command=self.select_files).pack(side="left", padx=4)
        ttk.Button(toolbar, text="Выбрать папку...", command=self.select_folder).pack(side="left", padx=4)

        self.btn_stop = ttk.Button(toolbar, text="Остановить", command=self.stop_scan, state="disabled")
        self.btn_stop.pack(side="left", padx=4)

        ttk.Button(toolbar, text="Справка по доп. полям", command=self.show_help).pack(side="left", padx=12)

        tk.Label(toolbar, text="Фильтр по имени:").pack(side="left", padx=(15, 4))
        self.search_var = tk.StringVar()
        self.search_var.trace_add("write", self.apply_filter)
        ttk.Entry(toolbar, textvariable=self.search_var, width=22).pack(side="left")

        status_frame = tk.Frame(self.root, padx=12, pady=4)
        status_frame.pack(fill="x")

        self.status_label = tk.Label(
            status_frame,
            text="Выберите папку или отдельные изображения (jpg, gif, tif, bmp, png, pcx).",
            font=("Segoe UI", 9, "bold"),
            fg="#1e3a8a",
        )
        self.status_label.pack(side="left")

        self.progress = ttk.Progressbar(status_frame, mode="determinate", length=260)
        self.progress.pack(side="right")

        table_frame = tk.Frame(self.root, padx=10, pady=6)
        table_frame.pack(fill="both", expand=True)

        columns = ("name", "size", "dpi", "bpp", "compression", "extra")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", selectmode="browse")

        headers = {
            "name": ("Имя файла", 220),
            "size": ("Размер (px)", 120),
            "dpi": ("Разрешение (dpi)", 140),
            "bpp": ("Глубина цвета", 160),
            "compression": ("Сжатие", 190),
            "extra": ("Дополнительные характеристики", 290),
        }

        for col, (title, width) in headers.items():
            self.tree.heading(col, text=title, command=lambda c=col: self.sort_by_column(c, False))
            self.tree.column(col, width=width, anchor="w")

        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        hsb = ttk.Scrollbar(table_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")

        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)

    def select_files(self):
        if self.is_scanning:
            return
        filepaths = filedialog.askopenfilenames(
            title="Выберите графические файлы",
            filetypes=[
                ("Изображения", "*.jpg *.jpeg *.gif *.tif *.tiff *.bmp *.png *.pcx"),
                ("Все файлы", "*.*"),
            ],
        )
        if filepaths:
            self.start_processing(list(filepaths))

    def select_folder(self):
        if self.is_scanning:
            return
        folder = filedialog.askdirectory(title="Выберите папку с изображениями")
        if not folder:
            return

        self.status_label.config(text="Поиск файлов в папке...")
        self.root.update_idletasks()

        files = find_images_in_folder(folder)
        if not files:
            messagebox.showinfo("Информация", "В выбранной папке не найдено поддерживаемых изображений.")
            self.status_label.config(text="Файлы не найдены.")
            return

        self.start_processing(files)

    def stop_scan(self):
        self.cancel_flag = True
        self.status_label.config(text="Остановка обработки...")

    def start_processing(self, filepaths: list[str]):
        self.is_scanning = True
        self.cancel_flag = False
        self.btn_stop.config(state="normal")
        self.all_rows.clear()
        self.tree.delete(*self.tree.get_children())

        total = len(filepaths)
        self.progress["maximum"] = total
        self.progress["value"] = 0

        threading.Thread(target=self._worker, args=(filepaths,), daemon=True).start()

    def _worker(self, filepaths: list[str]):
        start_time = time.perf_counter()
        total = len(filepaths)
        processed = 0
        batch = []
        BATCH_SIZE = 250
        workers = min(16, (os.cpu_count() or 4) * 2)

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(get_image_metadata, fp) for fp in filepaths]

            for future in as_completed(futures):
                if self.cancel_flag:
                    executor.shutdown(wait=False, cancel_futures=True)
                    break

                batch.append(future.result())
                processed += 1

                if len(batch) >= BATCH_SIZE or processed == total:
                    current_batch = batch
                    batch = []
                    elapsed = time.perf_counter() - start_time
                    self.root.after(0, self._append_batch, current_batch, processed, total, elapsed)

        elapsed_total = time.perf_counter() - start_time
        self.root.after(0, self._finish_processing, processed, total, elapsed_total)

    def _append_batch(self, rows, processed, total, elapsed):
        self.all_rows.extend(rows)
        filter_txt = self.search_var.get().lower().strip()

        for row in rows:
            if not filter_txt or filter_txt in row[0].lower():
                self.tree.insert("", "end", values=row)

        self.progress["value"] = processed
        self.status_label.config(
            text=f"Обработано: {processed} из {total} | Время: {elapsed:.2f} сек."
        )

    def _finish_processing(self, processed, total, elapsed):
        self.is_scanning = False
        self.btn_stop.config(state="disabled")
        status = "Прервано" if self.cancel_flag else "Готово"
        speed = processed / elapsed if elapsed > 0 else 0
        self.status_label.config(
            text=f"{status}: обработано {processed} из {total} файлов за {elapsed:.2f} сек. ({speed:.0f} файл/сек)"
        )

    def apply_filter(self, *_):
        if self.is_scanning:
            return
        query = self.search_var.get().lower().strip()
        self.tree.delete(*self.tree.get_children())
        for row in self.all_rows:
            if not query or query in row[0].lower():
                self.tree.insert("", "end", values=row)

    def sort_by_column(self, col, reverse):
        if self.is_scanning:
            return
        data = [(self.tree.set(k, col), k) for k in self.tree.get_children("")]
        data.sort(key=lambda t: t[0].lower(), reverse=reverse)
        for index, (_, k) in enumerate(data):
            self.tree.move(k, "", index)
        self.tree.heading(col, command=lambda: self.sort_by_column(col, not reverse))

    @staticmethod
    def show_help():
        info = (
            "Пояснение дополнительных характеристик (для защиты):\n\n"
            "1. Таблицы квантования JPEG (Y[0]): определяют степень сжатия высокочастотных "
            "деталей. Чем больше числа в матрице квантования, тем сильнее сжатие и ниже качество.\n"
            "2. Цветовая субдискретизация (4:4:4, 4:2:2, 4:2:0): показывает, во сколько раз сжата "
            "цветовая информация по сравнению с яркостной (глаз менее чувствителен к цвету).\n"
            "3. Количество цветов в палитре GIF/PNG: индексированные форматы хранят таблицу из "
            "максимум 256 цветов (от 2 до 256), что уменьшает вес файла.\n"
            "4. Чересстрочная развёртка (Progressive JPEG / Adam7 PNG): позволяет загружать "
            "изображение постепенно от размытого к чёткому."
        )
        messagebox.showinfo("Справка для защиты", info)
