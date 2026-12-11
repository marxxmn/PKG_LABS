import os
import random
from PIL import Image

OUT_DIR = r"D:\ПКГ\PKG_labaN2\TestImages_2GB"
os.makedirs(OUT_DIR, exist_ok=True)

w, h = 2400, 1800
noise = os.urandom(w * h * 3)
base_img = Image.frombytes("RGB", (w, h), noise)

print("Генерация 600 JPEG-файлов (~2 ГБ)...")
for i in range(1, 601):
    dpi_val = random.choice([72, 96, 150, 300])
    filepath = os.path.join(OUT_DIR, f"test_photo_{i:04d}.jpg")
    base_img.save(filepath, "JPEG", quality=95, dpi=(dpi_val, dpi_val))
    if i % 100 == 0:
        print(f"Создано {i} / 600 файлов...")

print(f"Готово! Папка: {OUT_DIR}")
