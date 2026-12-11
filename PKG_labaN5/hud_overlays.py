import math
import pygame
from scene_data import W, H, CYAN, PINK, GREEN, YELLOW, TEXT_MAIN


def _lerp_color(c1, c2, t):
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def _dark_blue_to_neon_green(ratio):
    c_deep_navy = (6, 22, 88)
    c_electric = (0, 115, 255)
    c_aqua = (0, 235, 175)
    c_acid_green = (57, 255, 20)

    if ratio < 0.38:
        return _lerp_color(c_deep_navy, c_electric, ratio / 0.38)
    elif ratio < 0.72:
        return _lerp_color(c_electric, c_aqua, (ratio - 0.38) / 0.34)
    else:
        return _lerp_color(c_aqua, c_acid_green, (ratio - 0.72) / 0.28)


class HudOverlays:
    def __init__(self):
        self.font_title = pygame.font.SysFont("consolas", 15, bold=True)
        self.font_ui = pygame.font.SysFont("consolas", 13, bold=True)
        self.font_small = pygame.font.SysFont("consolas", 11)
        self.font_tiny = pygame.font.SysFont("consolas", 10)
        self.log_lines = [
            "ENGINE // NUMBA JIT PARALLEL",
            "ALGO_1 // SUTHERLAND-COHEN (Y=KX+B)",
            "ALGO_2 // SUTHERLAND-HODGMAN",
            "ALGO_3 // WEILER-ATHERTON (HOLES)",
            "INDEX  // FLAT QUADTREE + AABB",
            "STATUS // EPSILON-ROBUST ACTIVE"
        ]

    def render_loading_screen(self, screen, scanlines, progress, status_text):
        screen.fill((3, 10, 28))
        for gx in range(0, W, 60):
            pygame.draw.line(screen, (10, 26, 62), (gx, 0), (gx, H))
        for gy in range(0, H, 60):
            pygame.draw.line(screen, (10, 26, 62), (0, gy), (W, gy))

        bar_w = 660
        bar_h = 38
        bx = (W - bar_w) // 2
        by = (H - bar_h) // 2

        glow_surf = pygame.Surface((bar_w + 60, bar_h + 60), pygame.SRCALPHA)
        head_col = _dark_blue_to_neon_green(progress)
        pygame.draw.rect(glow_surf, (*head_col, 26), (8, 8, bar_w + 44, bar_h + 44), border_radius=10)
        pygame.draw.rect(glow_surf, (*head_col, 48), (18, 18, bar_w + 24, bar_h + 24), border_radius=6)
        screen.blit(glow_surf, (bx - 30, by - 30))

        outer_rect = pygame.Rect(bx - 8, by - 8, bar_w + 16, bar_h + 16)
        inner_rect = pygame.Rect(bx - 4, by - 4, bar_w + 8, bar_h + 8)
        pygame.draw.rect(screen, (4, 13, 34), outer_rect)
        pygame.draw.rect(screen, (20, 85, 175), outer_rect, 1)
        pygame.draw.rect(screen, head_col, inner_rect, 2)

        total_blocks = 24
        gap = 4
        block_w = (bar_w - gap * (total_blocks - 1)) / total_blocks
        active_blocks = int(round(progress * total_blocks))

        for i in range(total_blocks):
            rx = bx + i * (block_w + gap)
            rect = pygame.Rect(int(rx), by, int(block_w), bar_h)
            if i < active_blocks:
                ratio = i / max(1, total_blocks - 1)
                r, g, b = _dark_blue_to_neon_green(ratio)

                pygame.draw.rect(screen, (r, g, b), rect)

                top_gloss = (min(255, r + 115), min(255, g + 115), min(255, b + 115))
                pygame.draw.rect(screen, top_gloss, (rect.x + 2, rect.y + 2, max(2, rect.w - 4), 7))
                pygame.draw.line(screen, (235, 255, 245), (rect.x + 2, rect.y + 2), (rect.right - 3, rect.y + 2), 1)

                shadow_col = (max(0, r - 65), max(0, g - 65), max(0, b - 65))
                pygame.draw.rect(screen, shadow_col, (rect.x + 1, rect.bottom - 6, max(2, rect.w - 2), 5))

                if i == active_blocks - 1:
                    pygame.draw.rect(screen, (220, 255, 230), rect, 2)
                else:
                    pygame.draw.rect(screen, (15, 45, 70), rect, 1)
            else:
                pygame.draw.rect(screen, (7, 19, 48), rect)
                pygame.draw.rect(screen, (16, 40, 88), rect, 1)

        title_surf = self.font_title.render("ГЕОМЕТРИЧЕСКИЙ ПРОЦЕССОР ОТСЕЧЕНИЯ — ВАРИАНТ 7", True, CYAN)
        pct_surf = self.font_title.render(f"{int(progress * 100)}%", True, head_col)
        stat_surf = self.font_ui.render(status_text, True, GREEN)

        screen.blit(title_surf, (bx - 8, by - 38))
        screen.blit(pct_surf, (bx + bar_w - pct_surf.get_width() + 8, by - 38))
        screen.blit(stat_surf, (bx - 8, by + bar_h + 18))

        screen.blit(scanlines, (0, 0))
        pygame.display.flip()
    def draw_hud_panel(self, screen, state, total_n):
        t_sec = state['pulse_phase'] * 0.55

        hud_rect = pygame.Rect(18, 22, 410, 316)
        panel_surf = pygame.Surface((hud_rect.w, hud_rect.h), pygame.SRCALPHA)
        panel_surf.fill((5, 14, 34, 218))
        screen.blit(panel_surf, hud_rect.topleft)

        pygame.draw.rect(screen, (0, 225, 255), hud_rect, 2)
        pygame.draw.rect(screen, (30, 90, 160), hud_rect.inflate(-6, -6), 1)
        pygame.draw.line(screen, YELLOW, (18, 52), (428, 52), 2)

        leds = [(GREEN, True), (YELLOW, int(t_sec * 3) % 2 == 0), (PINK, state['clipped_count'] > 5000), (CYAN, True)]
        for idx, (lcol, active) in enumerate(leds):
            cx_l = 370 + idx * 14
            pygame.draw.circle(screen, lcol if active else (25, 40, 65), (cx_l, 37), 4)
            pygame.draw.circle(screen, (220, 240, 255), (cx_l, 37), 4, 1)

        screen.blit(self.font_title.render("ОТСЕЧЕНИЕ ГЕОМЕТРИИ // ВАРИАНТ 7", True, CYAN), (28, 29))

        stats = [
            (f"ЧАСТОТА КАДРОВ:    {state['fps']} FPS ({state['dt']:.1f} мс)", GREEN),
            (f"ВСЕГО ОТРЕЗКОВ:    {total_n:,}".replace(',', ' '), (120, 210, 255)),
            (f"ВИДИМЫХ В ОКНЕ:    {state['clipped_count']:,}".replace(',', ' '), PINK),
            (f"ВРЕМЯ ОТСЕЧЕНИЯ:   {state['algo_ms']:.2f} мс", YELLOW),
            (f"ГЛУБИНА QUADTREE:  D = {state['max_depth']}", CYAN),
        ]
        for idx, (txt, col) in enumerate(stats):
            screen.blit(self.font_ui.render(txt, True, col), (28, 62 + idx * 21))

        bar_x, bar_y, bar_w, bar_h = 28, 170, 388, 10
        pygame.draw.rect(screen, (10, 25, 55), (bar_x, bar_y, bar_w, bar_h))
        fill_ratio = min(1.0, state['clipped_count'] / max(1, min(total_n, 40000)))
        segs_bar = 24
        sw = bar_w / segs_bar
        for s in range(segs_bar):
            if s / segs_bar <= fill_ratio:
                scol = GREEN if s < 10 else (YELLOW if s < 18 else PINK)
                pygame.draw.rect(screen, scol, (int(bar_x + s * sw + 1), bar_y + 1, max(2, int(sw - 2)), bar_h - 2))
        pygame.draw.rect(screen, (60, 140, 210), (bar_x, bar_y, bar_w, bar_h), 1)

        controls_items = [
            ("[1] 500k   [2] 100k   [3] Вырожденные случаи", (150, 215, 255)),
            ("[F] Загрузить из файла (input.txt)", GREEN),
            ("[UP/DOWN] Глубина Quadtree   [T] Сетка дерева", CYAN),
            ("[P] Полигоны (Ходжман / Уайлер-Атертон)", YELLOW),
            ("[B] Аналитический отчёт и графики", PINK),
            ("ЛКМ: перемещение окна | Угол: масштабирование", (180, 205, 235)),
        ]
        pygame.draw.line(screen, (30, 80, 145), (28, 189), (416, 189), 1)
        for idx, (line, col) in enumerate(controls_items):
            screen.blit(self.font_small.render(line, True, col), (28, 197 + idx * 21))

        self._draw_load_profiler(screen, state, t_sec)

        self._draw_algorithm_log(screen, state, t_sec)

    def _draw_load_profiler(self, screen, state, t_sec):
        box = pygame.Rect(W - 278, H - 155, 260, 133)
        surf = pygame.Surface((box.w, box.h), pygame.SRCALPHA)
        surf.fill((5, 14, 34, 218))
        screen.blit(surf, box.topleft)
        pygame.draw.rect(screen, YELLOW, box, 2)
        pygame.draw.line(screen, PINK, (box.x, box.y + 22), (box.right, box.y + 22), 1)
        screen.blit(self.font_small.render("ПРОФИЛЬ НАГРУЗКИ ВЫБОРКИ", True, YELLOW), (box.x + 10, box.y + 5))

        amp_scale = min(1.0, 0.25 + state['clipped_count'] / 15000.0)
        bars = 16
        for i in range(bars):
            val = abs(math.sin(t_sec * 5.0 + i * 0.55) * math.cos(t_sec * 2.3 - i * 0.3)) * amp_scale
            bh = max(4, int(val * 44))
            bx = box.x + 14 + i * 14
            by = box.bottom - 10 - bh
            col = GREEN if val < 0.35 else (YELLOW if val < 0.65 else PINK)
            pygame.draw.rect(screen, col, (bx, by, 10, bh))

        pts = []
        for x_off in range(0, 232, 4):
            y_val = math.sin(t_sec * 7.0 + x_off * 0.08) * (12.0 * amp_scale)
            pts.append((box.x + 14 + x_off, box.y + 48 + int(y_val)))
        if len(pts) >= 2:
            pygame.draw.lines(screen, CYAN, False, pts, 2)

    def _draw_algorithm_log(self, screen, state, t_sec):
        box = pygame.Rect(18, H - 135, 310, 113)
        surf = pygame.Surface((box.w, box.h), pygame.SRCALPHA)
        surf.fill((5, 14, 34, 215))
        screen.blit(surf, box.topleft)
        pygame.draw.rect(screen, GREEN, box, 1)
        screen.blit(self.font_tiny.render("АКТИВНЫЙ ВЫЧИСЛИТЕЛЬНЫЙ СТЕК", True, CYAN), (box.x + 8, box.y + 5))

        shift = int(t_sec * 1.5) % len(self.log_lines)
        cols = [GREEN, CYAN, YELLOW, PINK]
        for i in range(4):
            line = self.log_lines[(shift + i) % len(self.log_lines)]
            screen.blit(self.font_tiny.render(f"> {line}", True, cols[i]), (box.x + 10, box.y + 24 + i * 20))

    def draw_report_modal(self, screen, state):
        overlay = pygame.Surface((W, H), pygame.SRCALPHA)
        overlay.fill((3, 9, 24, 240))
        screen.blit(overlay, (0, 0))
        box = pygame.Rect(120, 110, W - 240, H - 220)
        pygame.draw.rect(screen, (6, 16, 38), box)
        pygame.draw.rect(screen, CYAN, box, 2)
        screen.blit(
            self.font_title.render("Аналитический отчёт производительности (нажмите [B] или [ESC] для выхода)", True, CYAN),
            (145, 130)
        )
        screen.blit(state['report_img'], (145, 170))
        best_d, best_t = state['report_meta']
        summary = f"Вывод: оптимальная глубина Quadtree D={best_d} ({best_t:.2f} мс на 500 000 отрезков)."
        screen.blit(self.font_ui.render(summary, True, GREEN), (145, H - 155))
