import math
import random
import numpy as np
import pygame
from numba import njit, prange
from vangers_ui import (
    V_GOLD, V_SLIME_LIME, V_BLOOD_RED,
    draw_living_frame_tendrils
)


@njit(parallel=True, fastmath=True)
def _render_detailed_eye_jit(
    buf, t_sec, pupil_dx, pupil_dy, eyelid_open, pupil_scale, rage, shake_x, shake_y
):
    w = buf.shape[0]
    h = buf.shape[1]
    cx = w * 0.5 + shake_x
    cy = h * 0.48 + shake_y

    eye_rx = 248.0
    eye_ry = 142.0 * eyelid_open
    iris_r = 96.0
    pupil_r = 35.0 * pupil_scale

    ix_c = cx + pupil_dx
    iy_c = cy + pupil_dy

    for py in prange(h):
        dy_c = py - cy
        ny = dy_c / max(6.0, eye_ry)
        ny2 = ny * ny

        for px in range(w):
            dx_c = px - cx
            nx = dx_c / eye_rx
            abs_nx = abs(nx)

            lid_curve = ny2 * (1.0 + 0.55 * abs_nx * abs_nx) + (nx * nx) * 0.88

            dist_bg = math.sqrt(dx_c * dx_c * 0.65 + dy_c * dy_c)
            vig = math.exp(-dist_bg * dist_bg / 98000.0)
            ang_bg = math.atan2(dy_c, dx_c)
            rays_bg = 0.5 + 0.5 * math.sin(ang_bg * 14.0 + t_sec * (1.2 + rage * 4.5)) * math.cos(dist_bg * 0.03 - t_sec * 2.2)
            mist = 0.5 + 0.5 * math.sin(px * 0.02 + t_sec * 1.3) * math.cos(py * 0.025 - t_sec * 0.9)

            bg_r = 10.0 + vig * (28.0 + 20.0 * rays_bg + rage * 75.0) + mist * 7.0
            bg_g = (11.0 + vig * (36.0 + 24.0 * rays_bg)) * (1.0 - rage * 0.65) + mist * 5.0
            bg_b = (6.0 + vig * (14.0 + 8.0 * rays_bg)) * (1.0 - rage * 0.7) + mist * 3.0

            if lid_curve > 1.06:
                buf[px, py, 0] = min(255, int(bg_r))
                buf[px, py, 1] = min(255, int(bg_g))
                buf[px, py, 2] = min(255, int(bg_b))
                continue

            if lid_curve > 0.94:
                rim_t = (1.06 - lid_curve) / 0.12
                lid_r = (48.0 + rage * 95.0) * rim_t + bg_r * (1.0 - rim_t)
                lid_g = 22.0 * (1.0 - rage * 0.5) * rim_t + bg_g * (1.0 - rim_t)
                lid_b = 10.0 * (1.0 - rage * 0.5) * rim_t + bg_b * (1.0 - rim_t)
                buf[px, py, 0] = min(255, int(lid_r))
                buf[px, py, 1] = min(255, int(lid_g))
                buf[px, py, 2] = min(255, int(lid_b))
                continue

            sphere_r2 = (dx_c * dx_c + dy_c * dy_c) / (238.0 * 238.0)
            sphere_shade = max(0.30, 1.0 - 0.58 * sphere_r2)

            upper_shadow = 1.0
            if ny < -0.22:
                upper_shadow = max(0.42, 1.0 - ((-ny - 0.22) / 0.78) * 0.55)

            dx_i = px - ix_c
            dy_i = py - iy_c
            dist_i = math.sqrt(dx_i * dx_i + dy_i * dy_i)

            if dist_i > iris_r + 3.0:
                sc_r = 216.0 + rage * 22.0
                sc_g = 210.0 * (1.0 - rage * 0.68)
                sc_b = 192.0 * (1.0 - rage * 0.74)

                ang_s = math.atan2(dy_c, dx_c)
                v1 = abs(math.sin(ang_s * 8.0 + math.sin(dist_i * 0.05) * 2.6 + t_sec * 1.4))
                v2 = abs(math.cos(ang_s * 15.0 - math.cos(dist_i * 0.08) * 2.1 - t_sec * 1.1))
                v3 = abs(math.sin(ang_s * 23.0 + dist_i * 0.06))
                edge_blood = min(1.0, max(0.0, (dist_i - iris_r) / 115.0))
                blood_boost = min(1.0, edge_blood + rage * 0.65)

                thresh1 = 0.055 * (0.45 + blood_boost * 1.45)
                if v1 < thresh1:
                    vein_str = (1.0 - v1 / thresh1) * (0.55 + 0.45 * blood_boost)
                    sc_r = sc_r * (1.0 - vein_str) + 215.0 * vein_str
                    sc_g = sc_g * (1.0 - vein_str) + 16.0 * vein_str
                    sc_b = sc_b * (1.0 - vein_str) + 14.0 * vein_str
                elif v2 < 0.042 * blood_boost:
                    vein_str = (1.0 - v2 / (0.042 * blood_boost)) * 0.75 * blood_boost
                    sc_r = sc_r * (1.0 - vein_str) + 195.0 * vein_str
                    sc_g = sc_g * (1.0 - vein_str) + 20.0 * vein_str
                    sc_b = sc_b * (1.0 - vein_str) + 18.0 * vein_str
                elif rage > 0.25 and v3 < 0.035 * rage:
                    vein_str = (1.0 - v3 / (0.035 * rage)) * 0.65 * rage
                    sc_r = sc_r * (1.0 - vein_str) + 180.0 * vein_str
                    sc_g = sc_g * (1.0 - vein_str) + 14.0 * vein_str
                    sc_b = sc_b * (1.0 - vein_str) + 14.0 * vein_str

                corner_red = min(0.88, max(0.0, (abs_nx - 0.66) / 0.34) * (0.48 + rage * 0.45) + rage * 0.25)
                sc_r = sc_r * (1.0 - corner_red) + 195.0 * corner_red
                sc_g = sc_g * (1.0 - corner_red) + 24.0 * corner_red
                sc_b = sc_b * (1.0 - corner_red) + 20.0 * corner_red

                final_r = sc_r * sphere_shade * upper_shadow
                final_g = sc_g * sphere_shade * upper_shadow
                final_b = sc_b * sphere_shade * upper_shadow

            elif dist_i > pupil_r:
                ang_i = math.atan2(dy_i, dx_i)
                norm_ir = (dist_i - pupil_r) / max(1.0, iris_r - pupil_r)

                fib1 = 0.5 + 0.5 * math.sin(ang_i * 52.0 + math.sin(norm_ir * 10.0 + t_sec * (1.2 + rage * 4.0)) * 1.8)
                fib2 = 0.5 + 0.5 * math.cos(ang_i * 104.0 - norm_ir * 15.0)
                crypts = 0.5 + 0.5 * math.sin(ang_i * 20.0 + norm_ir * 20.0 + t_sec * 1.1)
                fiber_val = fib1 * 0.55 + fib2 * 0.25 + crypts * 0.20

                if norm_ir < 0.28:
                    t_in = norm_ir / 0.28
                    base_r = 240.0 * (1.0 - t_in) + (75.0 + rage * 165.0) * t_in
                    base_g = 165.0 * (1.0 - t_in) + (215.0 * (1.0 - rage * 0.72)) * t_in
                    base_b = 26.0 * (1.0 - t_in) + (38.0 * (1.0 - rage * 0.75)) * t_in
                    ir_r = base_r * (0.65 + 0.58 * fiber_val)
                    ir_g = base_g * (0.65 + 0.58 * fiber_val)
                    ir_b = base_b * (0.65 + 0.58 * fiber_val)
                elif norm_ir < 0.84:
                    t_mid = (norm_ir - 0.28) / 0.56
                    calm_r = 48.0 + 35.0 * fiber_val
                    calm_g = 145.0 + 110.0 * fiber_val
                    calm_b = 24.0 + 38.0 * fiber_val

                    rage_r = 165.0 + 90.0 * fiber_val
                    rage_g = 28.0 + 55.0 * fiber_val
                    rage_b = 14.0 + 22.0 * fiber_val

                    ir_r = (calm_r * (1.0 - rage) + rage_r * rage) * (1.0 - 0.32 * t_mid)
                    ir_g = (calm_g * (1.0 - rage) + rage_g * rage) * (1.0 - 0.30 * t_mid)
                    ir_b = (calm_b * (1.0 - rage) + rage_b * rage) * (1.0 - 0.28 * t_mid)
                else:
                    t_lim = (norm_ir - 0.84) / 0.16
                    ir_r = (35.0 + rage * 95.0 + 25.0 * fiber_val) * (1.0 - 0.65 * t_lim)
                    ir_g = (95.0 * (1.0 - rage * 0.8) + 45.0 * fiber_val * (1.0 - rage * 0.7)) * (1.0 - 0.65 * t_lim)
                    ir_b = (20.0 * (1.0 - rage * 0.8) + 15.0 * fiber_val) * (1.0 - 0.65 * t_lim)

                if dist_i > iris_r - 1.5:
                    blend_s = min(1.0, (dist_i - (iris_r - 1.5)) / 4.5)
                    edge_sr = 195.0 + rage * 25.0
                    edge_sg = 190.0 * (1.0 - rage * 0.75)
                    edge_sb = 175.0 * (1.0 - rage * 0.78)
                    ir_r = ir_r * (1.0 - blend_s) + edge_sr * blend_s
                    ir_g = ir_g * (1.0 - blend_s) + edge_sg * blend_s
                    ir_b = ir_b * (1.0 - blend_s) + edge_sb * blend_s

                final_r = ir_r * upper_shadow
                final_g = ir_g * upper_shadow
                final_b = ir_b * upper_shadow
            else:
                edge_p = max(0.0, (dist_i - (pupil_r - 2.5)) / 2.5)
                final_r = 5.0 + (45.0 + rage * 140.0) * edge_p
                final_g = 6.0 + 25.0 * (1.0 - rage) * edge_p
                final_b = 4.0 + 8.0 * (1.0 - rage) * edge_p

            hl1_dx = (px - (ix_c - 26.0)) / 15.0
            hl1_dy = (py - (iy_c - 24.0)) / 10.0
            hl1_d2 = hl1_dx * hl1_dx + hl1_dy * hl1_dy
            if hl1_d2 < 1.25:
                spec1 = max(0.0, 1.0 - hl1_d2 / 1.25)
                spec1 = spec1 * spec1
                final_r = final_r * (1.0 - spec1) + 255.0 * spec1
                final_g = final_g * (1.0 - spec1) + (252.0 - rage * 45.0) * spec1
                final_b = final_b * (1.0 - spec1) + (238.0 - rage * 55.0) * spec1

            hl2_dx = (px - (ix_c + 32.0)) / 8.0
            hl2_dy = (py - (iy_c + 26.0)) / 6.0
            hl2_d2 = hl2_dx * hl2_dx + hl2_dy * hl2_dy
            if hl2_d2 < 1.1:
                spec2 = max(0.0, 1.0 - hl2_d2 / 1.1) * 0.65
                final_r = final_r * (1.0 - spec2) + (225.0 + rage * 30.0) * spec2
                final_g = final_g * (1.0 - spec2) + (255.0 - rage * 140.0) * spec2
                final_b = final_b * (1.0 - spec2) + (210.0 - rage * 130.0) * spec2

            buf[px, py, 0] = min(255, max(0, int(final_r)))
            buf[px, py, 1] = min(255, max(0, int(final_g)))
            buf[px, py, 2] = min(255, max(0, int(final_b)))
class LipkyAsciiEyesScreen:
    def __init__(self, width, height):
        self.w = width
        self.h = height
        self.low_w = width // 2
        self.low_h = height // 2
        self.eye_array = np.zeros((self.low_w, self.low_h, 3), dtype=np.uint8)
        self.eye_surf = pygame.Surface((self.low_w, self.low_h)).convert()

        self.font_small = pygame.font.SysFont("consolas", 12, bold=True)

        self.curr_dx = 0.0
        self.curr_dy = 0.0
        self.curr_pupil_scale = 1.0
        self.curr_rage = 0.0

        self.saccade_x = 0.0
        self.saccade_y = 0.0
        self.saccade_timer = 0.0

        self.blink_timer = 0.0
        self.is_blinking = False
        self.blink_progress = 0.0

        rng = np.random.default_rng(1998)
        self.spores = []
        for _ in range(48):
            self.spores.append([
                float(rng.uniform(40, width - 40)),
                float(rng.uniform(40, height - 40)),
                float(rng.uniform(1.5, 4.2)),
                float(rng.uniform(0.5, 1.8)),
                float(rng.uniform(0, 6.28)),
            ])

    def _update_blink(self, dt_sec, rage):
        self.blink_timer += dt_sec * (1.0 + rage * 1.4)
        if not self.is_blinking and self.blink_timer > 3.4:
            self.is_blinking = True
            self.blink_timer = 0.0
            self.blink_progress = 0.0
        if self.is_blinking:
            # Быстрое, резкое моргание
            self.blink_progress += dt_sec * 9.5
            if self.blink_progress >= math.pi:
                self.is_blinking = False
                self.blink_progress = 0.0

    def render(self, screen, mouse_pos, t_sec, current_letter):
        mx, my = mouse_pos
        cx, cy = self.w * 0.5, self.h * 0.48
        dx_m = mx - cx
        dy_m = my - cy
        dist_m = max(1.0, math.hypot(dx_m, dy_m))

        target_rage = max(0.0, min(1.0, 1.0 - (dist_m - 45.0) / 420.0))
        self.curr_rage += (target_rage - self.curr_rage) * 0.16
        rage = self.curr_rage

        self._update_blink(1.0 / 60.0, rage)
        self.saccade_timer -= 1.0 / 60.0
        if self.saccade_timer <= 0.0:
            self.saccade_timer = random.uniform(0.10, 0.38) * (1.0 - rage * 0.45)
            jitter_amp = 6.0 + rage * 18.0
            self.saccade_x = random.uniform(-jitter_amp, jitter_amp)
            self.saccade_y = random.uniform(-jitter_amp * 0.7, jitter_amp * 0.7)

        max_shift_x = 112.0
        max_shift_y = 64.0
        norm_dx = max(-1.0, min(1.0, dx_m / 260.0))
        norm_dy = max(-1.0, min(1.0, dy_m / 200.0))

        curved_x = math.copysign(abs(norm_dx) ** 0.72, norm_dx)
        curved_y = math.copysign(abs(norm_dy) ** 0.72, norm_dy)

        target_dx = curved_x * max_shift_x + self.saccade_x
        target_dy = curved_y * max_shift_y + self.saccade_y

        self.curr_dx += (target_dx - self.curr_dx) * 0.36
        self.curr_dy += (target_dy - self.curr_dy) * 0.36

        shake_amp = 0.8 + (rage ** 1.6) * 14.5
        shake_x = (random.uniform(-1.0, 1.0) + math.sin(t_sec * 58.0)) * 0.5 * shake_amp
        shake_y = (random.uniform(-1.0, 1.0) + math.cos(t_sec * 64.0)) * 0.5 * shake_amp

        target_scale = max(0.42, 1.15 - rage * 0.68) + math.sin(t_sec * (6.0 + rage * 22.0)) * (0.04 + rage * 0.08)
        self.curr_pupil_scale += (target_scale - self.curr_pupil_scale) * 0.25

        eyelid_open = 1.0 - 0.95 * math.sin(self.blink_progress) if self.is_blinking else 1.0

        _render_detailed_eye_jit(
            self.eye_array, t_sec,
            self.curr_dx * 0.5, self.curr_dy * 0.5,
            eyelid_open, self.curr_pupil_scale,
            rage, shake_x * 0.5, shake_y * 0.5
        )

        pygame.surfarray.blit_array(self.eye_surf, self.eye_array)
        pygame.transform.smoothscale(self.eye_surf, (self.w, self.h), screen)

        for sp in self.spores:
            sp[1] -= sp[3] * (1.0 + rage * 2.2)
            if sp[1] < 20:
                sp[1] = self.h - 20
            sx = sp[0] + math.sin(t_sec * (1.5 + rage * 4.0) + sp[4]) * (18.0 + rage * 14.0)
            sy = sp[1]
            if ((sx - cx) / 480.0) ** 2 + ((sy - cy) / 260.0) ** 2 > 1.05:
                r_sp = int(sp[2])
                col_sp = V_BLOOD_RED if rage > 0.45 else (V_SLIME_LIME if r_sp >= 3 else V_GOLD)
                pygame.draw.circle(screen, col_sp, (int(sx), int(sy)), r_sp)

        draw_living_frame_tendrils(screen, self.w, self.h, t_sec * (1.0 + rage * 1.8))

        hint_col = V_BLOOD_RED if rage > 0.5 else V_GOLD
        hint = self.font_small.render(
            f"НАБЛЮДАТЕЛЬ // ОБЪЕКТ «{current_letter}»  |  [V] ВЕРНУТЬСЯ К 3D-МОДЕЛИ  |  [F11] ПОЛНЫЙ ЭКРАН",
            True, hint_col
        )
        screen.blit(hint, (self.w // 2 - hint.get_width() // 2 + int(shake_x * 0.5), self.h - 34))
