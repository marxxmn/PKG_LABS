import os
import sys
import math
import numpy as np
import pygame

if getattr(sys, 'frozen', False):
    BASE_DIR = os.path.dirname(sys.executable)
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

W, H = 1440, 900
MAX_SEG = 500000

BG_COLOR = (6, 9, 17)
GRID_COLOR = (16, 26, 46)
TREE_COLOR = (0, 240, 255, 28)
CYAN = (0, 240, 255)
PINK = (255, 0, 85)
GREEN = (57, 255, 20)
YELLOW = (255, 190, 11)
DIM_LINE = (45, 62, 95)
TEXT_MAIN = (220, 236, 255)

CONVEX_POLY = [
    (390.0, 410.0), (610.0, 150.0), (910.0, 240.0), (830.0, 640.0), (470.0, 610.0)
]

CONCAVE_WITH_HOLE = [
    [
        (660.0, 170.0), (1100.0, 170.0), (1100.0, 690.0), (960.0, 690.0),
        (960.0, 330.0), (800.0, 330.0), (800.0, 690.0), (660.0, 690.0)
    ],
    [
        (760.0, 210.0), (760.0, 280.0), (1000.0, 280.0), (1000.0, 210.0)
    ]
]


def generate_dataset(mode, win_rect):
    if mode == 'degen':
        x0, y0, x1, y1 = win_rect
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        return np.array([
            [x0, y0 - 90, x0, y1 + 90],
            [x1, y0 + 25, x1, y1 - 25],
            [x0 - 110, y0, x1 + 110, y0],
            [x0 - 60, y0 - 60, x1 + 60, y1 + 60],
            [cx, y0 - 130, cx, y1 + 130],
            [x0 - 130, cy, x1 + 130, cy],
            [x0 - 140, y0, x0, y0 + 140],
            [x0 - 190, y0 - 40, x0 - 70, y1 + 40],
            [cx - 50, cy - 50, cx + 50, cy + 50],
            [x0 + 20, y0 - 50, x0 + 20, y0],
            [x1 - 35, y1, x1 + 95, y1 + 95],
            [x0 - 25, y1 - 25, x0 + 65, y1 + 45],
        ], dtype=np.float32)

    count = 100000 if mode == '100k' else MAX_SEG
    rng = np.random.default_rng(42)
    x1 = rng.uniform(0, W, count).astype(np.float32)
    y1 = rng.uniform(0, H, count).astype(np.float32)
    angles = rng.uniform(0, 2 * math.pi, count).astype(np.float32)
    lengths = rng.uniform(12, 65, count).astype(np.float32)
    x2 = np.clip(x1 + np.cos(angles) * lengths, 0, W)
    y2 = np.clip(y1 + np.sin(angles) * lengths, 0, H)
    return np.column_stack((x1, y1, x2, y2))


def load_from_file(filepath=None):
    if filepath is None:
        filepath = os.path.join(BASE_DIR, "input.txt")

    if not os.path.exists(filepath):
        sample_lines = [
            "8",
            "450 180 1020 650",
            "520 150 520 680",
            "480 220 1010 220",
            "420 620 1050 190",
            "600 300 880 540",
            "300 400 490 400",
            "960 250 960 580",
            "500 650 990 650",
            "520 220 960 620"
        ]
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("\n".join(sample_lines) + "\n")

    with open(filepath, "r", encoding="utf-8") as f:
        tokens = f.read().split()

    n = int(tokens[0])
    segs = []
    idx = 1
    for _ in range(n):
        x1, y1, x2, y2 = map(float, tokens[idx:idx + 4])
        segs.append([x1, y1, x2, y2])
        idx += 4

    xmin, ymin, xmax, ymax = map(float, tokens[idx:idx + 4])
    if xmin > xmax:
        xmin, xmax = xmax, xmin
    if ymin > ymax:
        ymin, ymax = ymax, ymin

    seg_arr = np.array(segs, dtype=np.float32) if segs else np.empty((0, 4), dtype=np.float32)
    return seg_arr, [xmin, ymin, xmax, ymax]


def create_scanline_overlay(width, height):
    surf = pygame.Surface((width, height), pygame.SRCALPHA)
    for y in range(0, height, 3):
        pygame.draw.line(surf, (0, 0, 0, 55), (0, y), (width, y))
    return surf
