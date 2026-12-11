import math
import time
import numpy as np
import pygame

from scene_data import (
    W, H, BG_COLOR, GRID_COLOR, TREE_COLOR, CYAN, PINK, GREEN, YELLOW,
    DIM_LINE, CONVEX_POLY, CONCAVE_WITH_HOLE
)
from geometry_core import clip_convex_sh, clip_weiler_atherton, rasterize_lines_fast
from hud_overlays import HudOverlays
from bg_3d_engine import Navy3DBackground


def _signed_area(poly):
    area = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


class HudRenderer:
    def __init__(self):
        self.overlays = HudOverlays()
        self.bg_3d = Navy3DBackground(W, H)
        self.font_axis = pygame.font.SysFont("consolas", 11, bold=True)
        self.glow_layer = pygame.Surface((W, H), pygame.SRCALPHA).convert_alpha()
        self.poly_layer = pygame.Surface((W, H), pygame.SRCALPHA).convert_alpha()
        self.hole_layer = pygame.Surface((W, H), pygame.SRCALPHA).convert_alpha()
        self.tree_layer = pygame.Surface((W, H), pygame.SRCALPHA).convert_alpha()
        self.axes_layer = self._build_axes_layer()

        self.bg_cache = pygame.Surface((W, H)).convert()
        self.composed_cache = pygame.Surface((W, H)).convert()
        self.bg_array = np.zeros((W, H, 3), dtype=np.uint8)
        self.frame_array = np.zeros((W, H, 3), dtype=np.uint8)

        self.fast_vector_mode = False
        self.last_sig = None
        self.start_time = time.perf_counter()

    def _build_axes_layer(self):
        surf = pygame.Surface((W, H), pygame.SRCALPHA).convert_alpha()
        axis_col = (0, 210, 255, 180)
        tick_col = (120, 215, 255, 210)

        pygame.draw.rect(surf, (0, 180, 255, 110), (6, 6, W - 12, H - 12), 1)
        pygame.draw.line(surf, axis_col, (6, 6), (W - 6, 6), 2)
        pygame.draw.line(surf, axis_col, (6, 6), (6, H - 6), 2)

        for gx in range(120, W, 120):
            pygame.draw.line(surf, tick_col, (gx, 6), (gx, 14), 1)
            if 445 < gx < W - 110:
                lbl = self.font_axis.render(str(gx), True, tick_col)
                surf.blit(lbl, (gx - lbl.get_width() // 2, 16))

        for gy in range(120, H, 120):
            pygame.draw.line(surf, tick_col, (6, gy), (14, gy), 1)
            if 355 < gy < H - 165:
                lbl = self.font_axis.render(str(gy), True, tick_col)
                surf.blit(lbl, (17, gy - lbl.get_height() // 2))

        surf.blit(self.font_axis.render("ОСЬ X (PX)", True, GREEN), (W - 92, 14))
        surf.blit(self.font_axis.render("ОСЬ Y (PX)", True, YELLOW), (18, H - 156))
        return surf


    def render_loading_screen(self, screen, scanlines, progress, status_text):
        self.overlays.render_loading_screen(screen, scanlines, progress, status_text)

    def rebuild_bg_cache(self, seg_data):
        total_n = seg_data.shape[0]
        if total_n <= 5000:
            self.fast_vector_mode = True
            self.last_sig = None
            return

        self.fast_vector_mode = False
        self.bg_array.fill(0)

        step = max(1, total_n // 22000)
        sub = np.ascontiguousarray(seg_data[::step])
        rasterize_lines_fast(self.bg_array, sub, sub.shape[0], 24, 58, 105)

        pygame.surfarray.blit_array(self.bg_cache, self.bg_array)
        self.last_sig = None

    def rebuild_tree_cache(self, qt):
        self.tree_layer.fill((0, 0, 0, 0))
        bounds = qt.bounds_arr.tolist()
        children = qt.children_arr.tolist()
        for i in range(len(bounds)):
            if children[i][0] != -1:
                bx0, by0, bx1, by1 = bounds[i]
                mx, my = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
                pygame.draw.line(self.tree_layer, (0, 220, 255, 34), (mx, by0), (mx, by1), 1)
                pygame.draw.line(self.tree_layer, (0, 220, 255, 34), (bx0, my), (bx1, my), 1)
    def render_frame(self, screen, scanlines, state):
        t_sec = time.perf_counter() - self.start_time

        self.bg_3d.render(screen, t_sec)

        win_rect = state['win_rect']
        clipped_count = state['clipped_count']

        if self.fast_vector_mode:
            for x1, y1, x2, y2 in state['seg_data'].tolist():
                pygame.draw.line(screen, (70, 125, 195), (x1, y1), (x2, y2), 1)
            if clipped_count > 0:
                for x1, y1, x2, y2 in state['clipped_buf'][:clipped_count].tolist():
                    pygame.draw.line(screen, PINK, (x1, y1), (x2, y2), 2)
        else:
            sig = (win_rect[0], win_rect[1], win_rect[2], win_rect[3], clipped_count, state['seg_data'].shape[0])
            if sig != self.last_sig:
                self.last_sig = sig
                if clipped_count > 0:
                    np.copyto(self.frame_array, self.bg_array)
                    step = max(1, clipped_count // 14000)
                    sub_clip = np.ascontiguousarray(state['clipped_buf'][:clipped_count:step])
                    rasterize_lines_fast(self.frame_array, sub_clip, sub_clip.shape[0], 255, 35, 95)
                    pygame.surfarray.blit_array(self.composed_cache, self.frame_array)
                else:
                    self.composed_cache.blit(self.bg_cache, (0, 0))
            screen.blit(self.composed_cache, (0, 0), special_flags=pygame.BLEND_ADD)

        screen.blit(self.axes_layer, (0, 0))

        if state['show_tree'] and not self.fast_vector_mode:
            screen.blit(self.tree_layer, (0, 0))

        self.glow_layer.fill((0, 0, 0, 0))

        if state['show_polys']:
            pygame.draw.polygon(screen, (40, 145, 65), CONVEX_POLY, 1)
            c_conv = clip_convex_sh(CONVEX_POLY, *win_rect)
            if len(c_conv) >= 3:
                pygame.draw.polygon(self.glow_layer, (*GREEN, 52), c_conv)
                pygame.draw.polygon(screen, GREEN, c_conv, 2)
                for vx, vy in c_conv:
                    pygame.draw.circle(screen, (200, 255, 200), (int(vx), int(vy)), 3)

            for ring in CONCAVE_WITH_HOLE:
                pygame.draw.polygon(screen, (165, 130, 25), ring, 1)

            c_conc_parts = clip_weiler_atherton(CONCAVE_WITH_HOLE, *win_rect)
            if c_conc_parts:
                self.poly_layer.fill((0, 0, 0, 0))
                self.hole_layer.fill((0, 0, 0, 0))
                has_holes = False

                for part in c_conc_parts:
                    if _signed_area(part) > 0:
                        pygame.draw.polygon(self.poly_layer, (*YELLOW, 58), part)
                    else:
                        pygame.draw.polygon(self.hole_layer, (255, 255, 255, 255), part)
                        has_holes = True

                if has_holes:
                    self.poly_layer.blit(self.hole_layer, (0, 0), special_flags=pygame.BLEND_RGBA_SUB)

                screen.blit(self.poly_layer, (0, 0))
                for part in c_conc_parts:
                    pygame.draw.polygon(screen, YELLOW, part, 2)
                    for vx, vy in part:
                        pygame.draw.circle(screen, (255, 245, 180), (int(vx), int(vy)), 3)

        x0, y0, x1, y1 = win_rect
        rect = pygame.Rect(x0, y0, x1 - x0, y1 - y0)
        pulse_alpha = int(20 + 10 * math.sin(state['pulse_phase']))
        pygame.draw.rect(self.glow_layer, (*CYAN, pulse_alpha), rect)
        pygame.draw.rect(self.glow_layer, (*CYAN, 80), rect.inflate(10, 10), 2)
        screen.blit(self.glow_layer, (0, 0))
        pygame.draw.rect(screen, CYAN, rect, 2)

        cs = 16
        pygame.draw.lines(screen, PINK, False, [(x0 - 4, y0 + cs), (x0 - 4, y0 - 4), (x0 + cs, y0 - 4)], 3)
        pygame.draw.lines(screen, GREEN, False, [(x1 - cs, y0 - 4), (x1 + 4, y0 - 4), (x1 + 4, y0 + cs)], 3)
        pygame.draw.lines(screen, YELLOW, False, [(x0 - 4, y1 - cs), (x0 - 4, y1 + 4), (x0 + cs, y1 + 4)], 3)
        pygame.draw.rect(screen, PINK, (x1 - 7, y1 - 7, 14, 14))
        pygame.draw.rect(screen, (255, 255, 255), (x1 - 7, y1 - 7, 14, 14), 1)

        lbl_tl = self.font_axis.render(f"MIN[{int(x0)},{int(y0)}]", True, GREEN)
        lbl_br = self.font_axis.render(f"MAX[{int(x1)},{int(y1)}]", True, PINK)
        screen.blit(lbl_tl, (x0, max(12, y0 - 18)))
        screen.blit(lbl_br, (max(10, x1 - lbl_br.get_width()), min(H - 18, y1 + 8)))

        self.overlays.draw_hud_panel(screen, state, state['seg_data'].shape[0])
        screen.blit(scanlines, (0, 0))

        if state['show_report'] and state['report_img'] is not None:
            self.overlays.draw_report_modal(screen, state)
