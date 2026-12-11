import io
import time
import numpy as np
import pygame
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quadtree_engine import FlatQuadtree, query_flat_quadtree
from geometry_core import clip_candidates_batch


def build_benchmark_surface(seg_data, win_rect, w, h):
    depths = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    depth_times = []
    n_total = seg_data.shape[0]
    visited = np.zeros(n_total, dtype=np.int32)
    cands = np.empty(n_total, dtype=np.int32)
    clipped = np.empty((n_total, 4), dtype=np.float32)
    stamp = 1
    qx0, qy0, qx1, qy1 = win_rect

    for d in depths:
        pygame.event.pump()
        qt = FlatQuadtree(w, h, max_depth=d, capacity=96)
        qt.build(seg_data)
        t0 = time.perf_counter()
        for _ in range(5):
            stamp += 1
            cc = query_flat_quadtree(qt.bounds_arr, qt.children_arr, qt.leaf_ranges, qt.flat_indices, qx0, qy0, qx1, qy1, stamp, visited, cands)
            clip_candidates_batch(seg_data, cands, cc, qx0, qy0, qx1, qy1, clipped)
        depth_times.append(((time.perf_counter() - t0) / 5.0) * 1000.0)

    counts = [50000, 100000, 200000, 300000, 400000, 500000]
    density_times = []
    for cnt in counts:
        pygame.event.pump()
        sub = seg_data[:cnt]
        qt = FlatQuadtree(w, h, max_depth=7, capacity=96)
        qt.build(sub)
        t0 = time.perf_counter()
        for _ in range(5):
            stamp += 1
            cc = query_flat_quadtree(qt.bounds_arr, qt.children_arr, qt.leaf_ranges, qt.flat_indices, qx0, qy0, qx1, qy1, stamp, visited, cands)
            clip_candidates_batch(sub, cands, cc, qx0, qy0, qx1, qy1, clipped)
        density_times.append(((time.perf_counter() - t0) / 5.0) * 1000.0)

    plt.style.use('dark_background')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=100)
    fig.patch.set_facecolor('#070b14')

    for ax in (ax1, ax2):
        ax.set_facecolor('#0b1120')
        ax.grid(True, color='#1c2b4a', linestyle='--', linewidth=0.7)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#00f0ff')
        ax.spines['bottom'].set_color('#00f0ff')

    ax1.plot(depths, depth_times, marker='o', color='#00f0ff', linewidth=2.2)
    ax1.set_title('Время отсечения от глубины Quadtree (N=500k)', color='#00f0ff', fontsize=11, pad=10)
    ax1.set_xlabel('Глубина дерева (Depth)', color='#a5b8d9')
    ax1.set_ylabel('Время кадра (мс)', color='#a5b8d9')
    for x, y in zip(depths, depth_times):
        ax1.annotate(f'{y:.2f}', (x, y), textcoords="offset points", xytext=(0, 7), ha='center', fontsize=8, color='#e0f7ff')

    k_labels = [f'{c // 1000}k' for c in counts]
    ax2.plot(k_labels, density_times, marker='s', color='#ff0055', linewidth=2.2)
    ax2.set_title('Время отсечения от плотности данных (Depth=7)', color='#ff0055', fontsize=11, pad=10)
    ax2.set_xlabel('Количество отрезков в БД', color='#a5b8d9')
    ax2.set_ylabel('Время кадра (мс)', color='#a5b8d9')
    for x, y in zip(k_labels, density_times):
        ax2.annotate(f'{y:.2f}', (x, y), textcoords="offset points", xytext=(0, 7), ha='center', fontsize=8, color='#ffe0eb')

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png', facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    best_d = depths[int(np.argmin(depth_times))]
    best_t = min(depth_times)
    return pygame.image.load(buf).convert_alpha(), best_d, best_t
