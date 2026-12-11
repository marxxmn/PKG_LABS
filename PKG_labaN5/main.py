import sys
import time
import numpy as np
import pygame

from scene_data import W, H, MAX_SEG, generate_dataset, load_from_file, create_scanline_overlay
from geometry_core import clip_candidates_batch, rasterize_lines_fast
from quadtree_engine import FlatQuadtree, query_flat_quadtree
from build_benchmark_surface import build_benchmark_surface
from hud_renderer import HudRenderer


def pump_events():
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()


def toggle_fullscreen(is_fullscreen):
    is_fullscreen = not is_fullscreen
    flags = (pygame.DOUBLEBUF | pygame.FULLSCREEN | pygame.SCALED) if is_fullscreen else pygame.DOUBLEBUF
    screen = pygame.display.set_mode((W, H), flags)
    return screen, is_fullscreen


def main():
    pygame.init()
    is_fullscreen = False
    screen = pygame.display.set_mode((W, H), pygame.DOUBLEBUF)
    pygame.display.set_caption("Отсечение отрезков и многоугольников — Вариант 7")
    clock = pygame.time.Clock()

    scanlines = create_scanline_overlay(W, H).convert_alpha()
    renderer = HudRenderer()

    win_rect = [520.0, 220.0, 960.0, 620.0]
    mode = '500k'
    max_depth = 7
    show_tree = True
    show_polys = True
    show_report = False
    report_img = None
    report_meta = (7, 0.0)

    renderer.render_loading_screen(screen, scanlines, 0.15, "Генерация 500 000 отрезков...")
    pump_events()
    seg_data = generate_dataset(mode, win_rect)

    renderer.render_loading_screen(screen, scanlines, 0.40, "Построение дерева квадрантов (Quadtree)...")
    pump_events()
    qt = FlatQuadtree(W, H, max_depth=max_depth, capacity=96)
    qt.build(seg_data)

    renderer.render_loading_screen(screen, scanlines, 0.65, "JIT-компиляция параллельного ядра Numba...")
    pump_events()
    visited = np.zeros(MAX_SEG, dtype=np.int32)
    cands = np.empty(MAX_SEG, dtype=np.int32)
    clipped_buf = np.empty((MAX_SEG, 4), dtype=np.float32)
    stamp = 1

    cc = query_flat_quadtree(qt.bounds_arr, qt.children_arr, qt.leaf_ranges, qt.flat_indices, *win_rect, stamp, visited, cands)
    clipped_count = clip_candidates_batch(seg_data, cands, cc, *win_rect, clipped_buf)

    dummy_px = np.zeros((16, 16, 3), dtype=np.uint8)
    rasterize_lines_fast(dummy_px, clipped_buf[:1], 1, 255, 0, 85)

    renderer.render_loading_screen(screen, scanlines, 0.85, "Кэширование фоновой сцены и сетки...")
    pump_events()
    renderer.rebuild_bg_cache(seg_data)
    renderer.rebuild_tree_cache(qt)

    renderer.render_loading_screen(screen, scanlines, 1.00, "Готово! Запуск 120 FPS...")
    pump_events()
    pygame.time.wait(120)

    algo_ms = 0.0
    dirty = True
    drag_mode = None
    drag_off = (0.0, 0.0)
    pulse_phase = 0.0
    while True:
        dt = clock.tick(120)
        pulse_phase += 0.03
        mx, my = pygame.mouse.get_pos()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_F11:
                    screen, is_fullscreen = toggle_fullscreen(is_fullscreen)
                elif event.key == pygame.K_ESCAPE:
                    if show_report:
                        show_report = False
                    else:
                        pygame.quit()
                        sys.exit()
                elif event.key == pygame.K_1:
                    mode = '500k'
                    seg_data = generate_dataset(mode, win_rect)
                    qt.build(seg_data)
                    renderer.rebuild_bg_cache(seg_data)
                    renderer.rebuild_tree_cache(qt)
                    dirty = True
                elif event.key == pygame.K_2:
                    mode = '100k'
                    seg_data = generate_dataset(mode, win_rect)
                    qt.build(seg_data)
                    renderer.rebuild_bg_cache(seg_data)
                    renderer.rebuild_tree_cache(qt)
                    dirty = True
                elif event.key == pygame.K_3:
                    mode = 'degen'
                    seg_data = generate_dataset(mode, win_rect)
                    renderer.rebuild_bg_cache(seg_data)
                    dirty = True
                elif event.key == pygame.K_f:
                    mode = 'file'
                    seg_data, win_rect = load_from_file()
                    if seg_data.shape[0] > visited.shape[0]:
                        new_cap = seg_data.shape[0]
                        visited = np.zeros(new_cap, dtype=np.int32)
                        cands = np.empty(new_cap, dtype=np.int32)
                        clipped_buf = np.empty((new_cap, 4), dtype=np.float32)
                        stamp = 1
                    if seg_data.shape[0] > 1000:
                        qt.build(seg_data)
                        renderer.rebuild_tree_cache(qt)
                    renderer.rebuild_bg_cache(seg_data)
                    dirty = True
                elif event.key == pygame.K_t:
                    show_tree = not show_tree
                elif event.key == pygame.K_p:
                    show_polys = not show_polys
                elif event.key in (pygame.K_UP, pygame.K_EQUALS):
                    max_depth = min(10, max_depth + 1)
                    qt = FlatQuadtree(W, H, max_depth=max_depth, capacity=96)
                    qt.build(seg_data)
                    renderer.rebuild_tree_cache(qt)
                    dirty = True
                elif event.key in (pygame.K_DOWN, pygame.K_MINUS):
                    max_depth = max(2, max_depth - 1)
                    qt = FlatQuadtree(W, H, max_depth=max_depth, capacity=96)
                    qt.build(seg_data)
                    renderer.rebuild_tree_cache(qt)
                    dirty = True
                elif event.key == pygame.K_b:
                    show_report = not show_report
                    if show_report and report_img is None:
                        full_data = generate_dataset('500k', win_rect)
                        report_img, best_d, best_t = build_benchmark_surface(full_data, win_rect, W, H)
                        report_meta = (best_d, best_t)

            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and not show_report:
                x0, y0, x1, y1 = win_rect
                if abs(mx - x1) < 18 and abs(my - y1) < 18:
                    drag_mode = 'resize'
                elif x0 <= mx <= x1 and y0 <= my <= y1:
                    drag_mode = 'move'
                    drag_off = (mx - x0, my - y0)

            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                drag_mode = None

            elif event.type == pygame.MOUSEMOTION and drag_mode:
                if drag_mode == 'resize':
                    win_rect[2] = max(win_rect[0] + 60, min(W - 15, float(mx)))
                    win_rect[3] = max(win_rect[1] + 60, min(H - 15, float(my)))
                elif drag_mode == 'move':
                    ww = win_rect[2] - win_rect[0]
                    wh = win_rect[3] - win_rect[1]
                    win_rect[0] = max(10.0, min(W - ww - 10, mx - drag_off[0]))
                    win_rect[1] = max(10.0, min(H - wh - 10, my - drag_off[1]))
                    win_rect[2] = win_rect[0] + ww
                    win_rect[3] = win_rect[1] + wh
                if mode == 'degen':
                    seg_data = generate_dataset('degen', win_rect)
                    renderer.rebuild_bg_cache(seg_data)
                dirty = True

        if dirty:
            t0 = time.perf_counter()
            n_seg = seg_data.shape[0]
            if n_seg <= 1000:
                cands[:n_seg] = np.arange(n_seg, dtype=np.int32)
                cand_count = n_seg
            else:
                stamp += 1
                cand_count = query_flat_quadtree(
                    qt.bounds_arr, qt.children_arr, qt.leaf_ranges, qt.flat_indices,
                    win_rect[0], win_rect[1], win_rect[2], win_rect[3], stamp, visited, cands
                )
            clipped_count = clip_candidates_batch(
                seg_data, cands, cand_count,
                win_rect[0], win_rect[1], win_rect[2], win_rect[3], clipped_buf
            )
            algo_ms = (time.perf_counter() - t0) * 1000.0
            dirty = False

        state = {
            'seg_data': seg_data,
            'clipped_buf': clipped_buf,
            'clipped_count': clipped_count,
            'win_rect': win_rect,
            'show_tree': show_tree,
            'show_polys': show_polys,
            'show_report': show_report,
            'report_img': report_img,
            'report_meta': report_meta,
            'pulse_phase': pulse_phase,
            'fps': int(clock.get_fps()),
            'dt': dt,
            'algo_ms': algo_ms,
            'max_depth': max_depth,
        }

        renderer.render_frame(screen, scanlines, state)
        pygame.display.flip()


if __name__ == "__main__":
    main()
