import math
import pygame

V_BG_ABYSS = (10, 8, 5)
V_CHITIN_DARK = (24, 18, 11)
V_CHITIN_MID = (52, 37, 20)
V_RUST_EDGE = (128, 76, 24)
V_AMBER = (232, 148, 22)
V_GOLD = (255, 208, 68)
V_FOSTRAL_GREEN = (108, 228, 28)
V_SLIME_LIME = (178, 255, 52)
V_BLOOD_RED = (214, 42, 24)
V_BONE = (228, 212, 174)


def _lerp_rgb(c1, c2, t):
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def render_vangers_loading_screen(screen, w, h, progress, status_text, font_title, font_ui):
    """Загрузочный экран"""
    screen.fill(V_BG_ABYSS)
    for gx in range(0, w, 40):
        col = (34, 24, 12) if gx % 120 == 0 else (20, 15, 9)
        pygame.draw.line(screen, col, (gx, 0), (gx, h), 1)
    for gy in range(0, h, 40):
        col = (34, 24, 12) if gy % 120 == 0 else (20, 15, 9)
        pygame.draw.line(screen, col, (0, gy), (w, gy), 1)

    bar_w = 720
    bar_h = 34
    bx = (w - bar_w) // 2
    by = (h - bar_h) // 2

    outer_rect = pygame.Rect(bx - 6, by - 6, bar_w + 12, bar_h + 12)
    pygame.draw.rect(screen, (18, 13, 8), outer_rect)
    pygame.draw.rect(screen, V_CHITIN_MID, outer_rect, 4)
    pygame.draw.rect(screen, V_AMBER, outer_rect, 1)

    total_segments = 20
    seg_w = bar_w / total_segments
    active_segments = int(round(progress * total_segments))

    for i in range(total_segments):
        x0 = int(round(bx + i * seg_w))
        x1 = int(round(bx + (i + 1) * seg_w))
        rect = pygame.Rect(x0, by, max(1, x1 - x0), bar_h)

        if i < active_segments:
            ratio = i / max(1, total_segments - 1)
            if ratio < 0.45:
                r, g, b = _lerp_rgb((82, 44, 14), V_AMBER, ratio / 0.45)
            else:
                r, g, b = _lerp_rgb(V_AMBER, V_SLIME_LIME, (ratio - 0.45) / 0.55)

            pygame.draw.rect(screen, (r, g, b), rect)
            pygame.draw.rect(screen, (min(255, r + 65), min(255, g + 65), min(255, b + 45)), (rect.x + 1, rect.y + 2, max(1, rect.w - 2), 6))
            pygame.draw.rect(screen, (max(0, r - 55), max(0, g - 55), max(0, b - 40)), (rect.x + 1, rect.bottom - 6, max(1, rect.w - 2), 5))
            pygame.draw.rect(screen, (28, 20, 10), rect, 1)
        else:
            pygame.draw.rect(screen, (24, 18, 11), rect)
            pygame.draw.rect(screen, (44, 31, 16), rect, 1)

    draw_living_frame_tendrils(screen, w, h, progress * 4.0)

    title_s = font_title.render("//ИНИЦИАЛИЗАЦИЯ ВОКСЕЛЬНОГО ЯДРА SURMAP//", True, V_GOLD)
    pct_s = font_title.render(f"{int(progress * 100)}%", True, V_SLIME_LIME)
    stat_s = font_ui.render(status_text, True, V_BONE)

    screen.blit(title_s, (bx - 4, by - 32))
    screen.blit(pct_s, (bx + bar_w - pct_s.get_width() + 4, by - 32))
    screen.blit(stat_s, (bx - 4, by + bar_h + 14))
    pygame.display.flip()


def draw_vangers_bug(screen, cx, cy, angle_rad, scale, t_sec, variant=0):
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)

    def rot(lx, ly):
        return (cx + (lx * ca - ly * sa) * scale, cy + (lx * sa + ly * ca) * scale)

    if variant == 0:
        shell_dark, shell_bright, eye_col = (34, 58, 14), V_FOSTRAL_GREEN, V_BLOOD_RED
    elif variant == 1:
        shell_dark, shell_bright, eye_col = (68, 36, 12), V_AMBER, V_SLIME_LIME
    else:
        shell_dark, shell_bright, eye_col = (58, 18, 12), V_BLOOD_RED, V_GOLD

    for side in (-1, 1):
        for pair_idx, bx in enumerate((-5.5, 0.0, 5.0)):
            phase = t_sec * 13.5 + pair_idx * 2.1 + (0.0 if side > 0 else 1.7)
            swing = math.sin(phase) * 3.1
            p0 = rot(bx, side * 3.2)
            p1 = rot(bx + swing * 0.65, side * 9.8)
            p2 = rot(bx + swing * 1.35, side * 14.2)
            pygame.draw.line(screen, V_RUST_EDGE, p0, p1, 2)
            pygame.draw.line(screen, shell_bright, p1, p2, 1)

    wiggle = math.sin(t_sec * 9.0 + variant) * 1.8
    horn_len = 15.5 if variant == 1 else 11.5
    for side in (-1, 1):
        p_h = rot(7.0, side * 2.2)
        p_m = rot(10.5, side * (4.8 + wiggle * 0.35))
        p_t = rot(horn_len, side * (1.8 - wiggle * 0.25))
        pygame.draw.line(screen, V_GOLD, p_h, p_m, 2)
        pygame.draw.line(screen, shell_bright, p_m, p_t, 1)

    abd = [
        rot(-11.0, 0.0), rot(-8.0, -5.6), rot(-1.5, -6.4),
        rot(3.5, -4.0), rot(3.5, 4.0), rot(-1.5, 6.4), rot(-8.0, 5.6)
    ]
    pygame.draw.polygon(screen, shell_dark, abd)
    pygame.draw.polygon(screen, shell_bright, abd, 2)

    pygame.draw.line(screen, shell_bright, rot(-5.5, -5.2), rot(-5.5, 5.2), 1)
    pygame.draw.line(screen, shell_bright, rot(-1.5, -5.8), rot(-1.5, 5.8), 1)
    pygame.draw.line(screen, V_GOLD, rot(-8.5, 0.0), rot(2.5, 0.0), 1)

    hc = rot(5.8, 0.0)
    pygame.draw.circle(screen, V_CHITIN_MID, (int(hc[0]), int(hc[1])), max(2, int(4.0 * scale)))
    pygame.draw.circle(screen, shell_bright, (int(hc[0]), int(hc[1])), max(2, int(4.0 * scale)), 1)
    for side in (-1, 1):
        ex, ey = rot(7.5, side * 2.3)
        pygame.draw.circle(screen, eye_col, (int(ex), int(ey)), max(1, int(1.7 * scale)))


def draw_living_bio_panel(screen, rect, title, font_title, t_sec, seed=0.0, accent_col=V_AMBER):
    x, y, w, h = rect.x, rect.y, rect.w, rect.h
    b1 = math.sin(t_sec * 2.4 + seed) * 3.5
    b2 = math.cos(t_sec * 1.9 + seed * 1.3) * 3.5
    b3 = math.sin(t_sec * 2.8 + seed * 0.7) * 3.0
    b4 = math.cos(t_sec * 2.1 + seed * 1.7) * 3.5

    poly = [
        (x + 18 + b1, y - b2 * 0.5),
        (x + w * 0.48, y + 3 + b3 * 0.6),
        (x + w - 22 - b2, y + b1 * 0.5),
        (x + w + b3 * 0.5, y + 20 + b2),
        (x + w - 4 - b1 * 0.6, y + h * 0.55),
        (x + w + b2 * 0.5, y + h - 18 - b3),
        (x + w - 24 + b4, y + h + b1 * 0.5),
        (x + w * 0.42, y + h - 3 - b2 * 0.6),
        (x + 16 - b3, y + h - b4 * 0.5),
        (x - b1 * 0.5, y + h - 22 + b2),
        (x + 3 + b4 * 0.5, y + h * 0.45),
        (x - b2 * 0.5, y + 16 - b1),
    ]

    pad = 12
    surf = pygame.Surface((w + pad * 2, h + pad * 2), pygame.SRCALPHA)
    local_poly = [(px - x + pad, py - y + pad) for px, py in poly]
    pygame.draw.polygon(surf, (18, 13, 8, 232), local_poly)
    screen.blit(surf, (x - pad, y - pad))

    pygame.draw.polygon(screen, V_CHITIN_MID, poly, 5)
    pygame.draw.polygon(screen, accent_col, poly, 2)

    hdr = [
        (x + 16 + b1 * 0.5, y + 5),
        (x + w - 20 - b2 * 0.5, y + 6),
        (x + w - 10, y + 27 + b3 * 0.3),
        (x + 10, y + 26 - b3 * 0.3),
    ]
    pygame.draw.polygon(screen, (42, 27, 12), hdr)
    pygame.draw.line(screen, accent_col, (x + 10, y + 27), (x + w - 10, y + 27), 2)

    valve_x = int(x + w - 26)
    valve_y = int(y + 16)
    pulse_r = int(5 + math.sin(t_sec * 5.0 + seed) * 2.0)
    pygame.draw.circle(screen, V_RUST_EDGE, (valve_x, valve_y), 7)
    pygame.draw.circle(screen, V_FOSTRAL_GREEN if int(t_sec * 2 + seed) % 2 == 0 else V_BLOOD_RED, (valve_x, valve_y), max(2, pulse_r))

    for idx_d, (dx, base_l) in enumerate(((32, 10), (40, 16), (w - 58, 13))):
        drip_len = int(base_l + math.sin(t_sec * 3.4 + idx_d + seed) * 4.5)
        pygame.draw.line(screen, V_FOSTRAL_GREEN, (x + dx, y + 28), (x + dx, y + 28 + drip_len), 2)
        pygame.draw.circle(screen, V_SLIME_LIME, (x + dx, y + 28 + drip_len), 2)

    screen.blit(font_title.render(title, True, V_GOLD), (x + 22, y + 9))


def draw_living_frame_tendrils(screen, w, h, t_sec):
    margin = 7
    step = 28
    ring_pts = []

    for gx in range(margin, w - margin, step):
        wy = margin + math.sin(t_sec * 3.2 + gx * 0.016) * 2.8
        ring_pts.append((gx, wy))

    for gy in range(margin, h - margin, step):
        wx = w - margin - math.cos(t_sec * 3.0 + gy * 0.016) * 2.8
        ring_pts.append((wx, gy))

    for gx in range(w - margin, margin, -step):
        wy = h - margin - math.sin(t_sec * 3.2 + gx * 0.016) * 2.8
        ring_pts.append((gx, wy))

    for gy in range(h - margin, margin, -step):
        wx = margin + math.cos(t_sec * 3.0 + gy * 0.016) * 2.8
        ring_pts.append((wx, gy))

    if len(ring_pts) >= 3:
        pygame.draw.polygon(screen, V_CHITIN_MID, ring_pts, 5)
        pygame.draw.polygon(screen, V_AMBER, ring_pts, 2)

        n_pts = len(ring_pts)
        for p_off, p_col in ((0, V_SLIME_LIME), (n_pts // 3, V_GOLD), (2 * n_pts // 3, V_BLOOD_RED)):
            idx = (int(t_sec * 24.0) + p_off) % n_pts
            px, py = ring_pts[idx]
            pygame.draw.circle(screen, p_col, (int(px), int(py)), 4)
