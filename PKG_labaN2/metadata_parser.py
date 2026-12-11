import os
from PIL import Image

SUPPORTED_EXT = {".jpg", ".jpeg", ".gif", ".tif", ".tiff", ".bmp", ".png", ".pcx"}

MODE_TO_BPP = {
    "1": "1 бит (ч/б)",
    "L": "8 бит (градации серого)",
    "P": "8 бит (палитра)",
    "RGB": "24 бита",
    "RGBA": "32 бита",
    "CMYK": "32 бита",
    "YCbCr": "24 бита",
    "LAB": "24 бита",
    "HSV": "24 бита",
    "I": "32 бита (целочисленный)",
    "F": "32 бита (с плавающей точкой)",
    "LA": "16 бит",
    "PA": "16 бит",
    "RGBX": "32 бита",
    "RGBa": "32 бита",
    "I;16": "16 бит",
    "I;16L": "16 бит",
    "I;16B": "16 бит",
}

TIFF_COMPRESSION = {
    1: "Без сжатия (None)",
    2: "CCITT RLE",
    3: "CCITT Group 3",
    4: "CCITT Group 4",
    5: "LZW",
    6: "JPEG (old)",
    7: "JPEG",
    8: "Deflate / ZIP",
    32773: "PackBits",
}

BMP_COMPRESSION = {
    0: "BI_RGB (без сжатия)",
    1: "BI_RLE8 (RLE 8-bit)",
    2: "BI_RLE4 (RLE 4-bit)",
    3: "BI_BITFIELDS",
    4: "BI_JPEG",
    5: "BI_PNG",
}


def find_images_in_folder(folder: str) -> list[str]:
    """Быстрый рекурсивный поиск поддерживаемых графических файлов через os.scandir."""
    files = []

    def _scan(path: str):
        try:
            with os.scandir(path) as it:
                for entry in it:
                    if entry.is_file():
                        ext = os.path.splitext(entry.name)[1].lower()
                        if ext in SUPPORTED_EXT:
                            files.append(entry.path)
                    elif entry.is_dir():
                        _scan(entry.path)
        except PermissionError:
            pass

    _scan(folder)
    return files


def get_image_metadata(filepath: str) -> tuple:
    """
    Считывает метаданные одного файла без декодирования матрицы пикселей.
    Возвращает кортеж: (имя, размер, разрешение, глубина цвета, сжатие, доп. данные).
    """
    filename = os.path.basename(filepath)
    ext = os.path.splitext(filename)[1].lower()

    try:
        with Image.open(filepath) as img:
            width, height = img.size
            size_str = f"{width} × {height}"

            dpi = img.info.get("dpi")
            if dpi and isinstance(dpi, tuple) and len(dpi) >= 2:
                dpi_str = f"{round(dpi[0])} × {round(dpi[1])} dpi"
            elif "jfif_density" in img.info:
                dens = img.info["jfif_density"]
                unit = img.info.get("jfif_unit", 1)
                if unit == 1:
                    dpi_str = f"{dens[0]} × {dens[1]} dpi"
                elif unit == 2:
                    dpi_str = f"{round(dens[0] * 2.54)} × {round(dens[1] * 2.54)} dpi"
                else:
                    dpi_str = f"{dens[0]} × {dens[1]} (отн.)"
            else:
                dpi_str = "Не задано (по ум. 72/96)"

            bpp_str = MODE_TO_BPP.get(img.mode, f"{img.mode}")
            if "bits" in img.info:
                bpp_str = f"{img.info['bits']} бит ({img.mode})"

            comp = img.info.get("compression")
            if ext in (".jpg", ".jpeg"):
                comp_str = "JPEG (DCT / с потерями)"
            elif ext == ".png":
                comp_str = "Deflate / LZ77 (без потерь)"
            elif ext == ".gif":
                comp_str = "LZW (без потерь)"
            elif ext == ".pcx":
                comp_str = "RLE (Run-Length Encoding)"
            elif ext in (".tif", ".tiff"):
                if isinstance(comp, int):
                    comp_str = TIFF_COMPRESSION.get(comp, f"TIFF код {comp}")
                elif comp:
                    comp_str = str(comp)
                else:
                    comp_str = "Без сжатия / не указано"
            elif ext == ".bmp":
                if isinstance(comp, int):
                    comp_str = BMP_COMPRESSION.get(comp, f"BMP код {comp}")
                else:
                    comp_str = "BI_RGB (без сжатия)"
            else:
                comp_str = str(comp) if comp else "—"

            extra_parts = [f"Формат: {img.format}"]

            if ext in (".jpg", ".jpeg"):
                subsampling = img.info.get("subsampling")
                if subsampling is not None:
                    sub_map = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}
                    extra_parts.append(f"Субдискретизация: {sub_map.get(subsampling, subsampling)}")
                qtables = getattr(img, "quantization", None)
                if qtables:
                    extra_parts.append(f"Таблиц квантования: {len(qtables)} (Y[0]={qtables[0][0]})")
                if img.info.get("progressive"):
                    extra_parts.append("Progressive")

            elif ext == ".gif":
                if img.palette:
                    num_colors = len(img.palette.getdata()[1]) // 3
                    extra_parts.append(f"Цветов в палитре: {num_colors}")
                frames = getattr(img, "n_frames", 1)
                if frames > 1:
                    extra_parts.append(f"Кадров: {frames}")

            elif ext == ".png":
                if img.info.get("interlace"):
                    extra_parts.append("Чересстрочный (Adam7)")
                if img.palette:
                    num_colors = len(img.palette.getdata()[1]) // 3
                    extra_parts.append(f"Палитра: {num_colors} цв.")

            elif ext in (".tif", ".tiff"):
                frames = getattr(img, "n_frames", 1)
                if frames > 1:
                    extra_parts.append(f"Страниц: {frames}")

            return (filename, size_str, dpi_str, bpp_str, comp_str, "; ".join(extra_parts))

    except Exception as e:
        return (filename, "Ошибка чтения", "—", "—", "—", str(e)[:60])
