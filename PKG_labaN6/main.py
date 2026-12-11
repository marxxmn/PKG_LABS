import sys
import math
import time
import numpy as np
import pygame

from math_3d import mat_translate, mat_scale, mat_rotate_arbitrary_axis
from letter_mesh import build_3d_letter_mesh, AVAILABLE_LETTERS, DEFAULT_LETTER
from pin_art_floor import PinArtFloorAndSpace
from vangers_ui import (
    V_AMBER, V_GOLD, V_FOSTRAL_GREEN, V_SLIME_LIME, V_BLOOD_RED,
    V_BONE, V_RUST_EDGE,
    draw_living_bio_panel, draw_living_frame_tendrils, draw_vangers_bug,
    render_vangers_loading_screen
)
from lipky_eyes_screen import LipkyAsciiEyesScreen

W, H = 1480, 920


def draw_ortho_viewport(screen, box, title, verts_3d, edges, axis_pair, font_title, font_small, t_sec, seed):
    draw_living_bio_panel(screen, box, title, font_title, t_sec, seed=seed, accent_col=V_AMBER)

    cx = box.x + box.w // 2
    cy = box.y + (box.h + 26) // 2
    sc = 0.60

    for step in range(-80, 100, 20):
        gx = int(cx + step * sc * 1.4)
        gy = int(cy + step * sc * 1.4)
        if box.x + 14 < gx < box.right - 14:
            pygame.draw.line(screen, (42, 30, 16), (gx, box.y + 34), (gx, box.bottom - 14), 1)
        if box.y + 34 < gy < box.bottom - 14:
            pygame.draw.line(screen, (42, 30, 16), (box.x + 14, gy), (box.right - 14, gy), 1)

    pygame.draw.line(screen, V_BLOOD_RED, (box.x + 18, cy), (box.right - 18, cy), 1)
    pygame.draw.line(screen, V_FOSTRAL_GREEN, (cx, box.y + 36), (cx, box.bottom - 16), 1)

    ax1_name, ax2_name, idx1, idx2 = axis_pair
    screen.blit(font_small.render(ax1_name, True, V_BLOOD_RED), (box.right - 28, cy - 15))
    screen.blit(font_small.render(ax2_name, True, V_FOSTRAL_GREEN), (cx + 6, box.y + 34))

    pts_2d = []
    for v in verts_3d:
        px = cx + float(v[idx1]) * sc
        py = cy - float(v[idx2]) * sc
        pts_2d.append((px, py))

    for u, v in edges:
        pygame.draw.line(screen, V_SLIME_LIME, pts_2d[u], pts_2d[v], 1)
    for px, py in pts_2d:
        pygame.draw.circle(screen, V_GOLD, (int(px), int(py)), 2)


def _pump_quit():
    for ev in pygame.event.get():
        if ev.type == pygame.QUIT:
            pygame.quit()
            sys.exit()


def main():
    pygame.init()
    is_fullscreen = False
    display_screen = pygame.display.set_mode((W, H), pygame.DOUBLEBUF)
    screen = pygame.Surface((W, H)).convert()
    pygame.display.set_caption("VANGERS // ЭСКЕЙВ ПОДИШ — Лабораторная работа №6 (6a, 6b, 6c)")

    font_title = pygame.font.SysFont("consolas", 13, bold=True)
    font_ui = pygame.font.SysFont("consolas", 12, bold=True)
    font_small = pygame.font.SysFont("consolas", 11)

    for step_idx, msg in [
        (4, "Формирование однородного массива вершин 3D-буквы..."),
        (9, "Генерация воксельного ландшафта Фострала (12 544 вокселя)..."),
    ]:
        render_vangers_loading_screen(display_screen, W, H, step_idx / 20.0, msg, font_title, font_ui)
        _pump_quit()
        pygame.time.wait(45)

    letter_idx = AVAILABLE_LETTERS.index(DEFAULT_LETTER) if DEFAULT_LETTER in AVAILABLE_LETTERS else 0
    current_letter = AVAILABLE_LETTERS[letter_idx]
    base_verts, edges, faces = build_3d_letter_mesh(current_letter)

    floor_span = 240.0
    space_bg = PinArtFloorAndSpace(W, H, grid_size=112, span=floor_span, floor_y=-115.0)
    lipky_screen = LipkyAsciiEyesScreen(W, H)
    show_lipky_eyes = False

    trans = [0.0, 26.0, 0.0]
    scale = [1.0, 1.0, 1.0]
    arb_p0 = [0.0, 0.0, 0.0]
    arb_axis = [1.0, 1.0, 0.5]
    arb_angle = 0.0
    auto_spin = True

    cam_yaw = -0.52
    cam_pitch = 0.38
    cam_dist = 540.0
    dragging_cam = False
    last_mouse = (0, 0)

    axes_pts = np.array([
        (0.0, 0.0, 0.0),
        (170.0, 0.0, 0.0),
        (0.0, 170.0, 0.0),
        (0.0, 0.0, 170.0),
    ], dtype=np.float32)

    render_vangers_loading_screen(display_screen, W, H, 15 / 20.0, "JIT-компиляция Z-буфера и растеризатора Surmap...", font_title, font_ui)
    _pump_quit()

    dummy_arb = np.array([(0.0, 0.0, 0.0), (10.0, 10.0, 10.0)], dtype=np.float32)
    space_bg.render_voxels_and_scene(
        screen, base_verts[:, :3], edges, axes_pts, dummy_arb,
        cam_yaw, cam_pitch, cam_dist, W // 2 - 40, H // 2 - 15, 0.0, faces=faces
    )

    for step_idx in range(17, 21):
        render_vangers_loading_screen(display_screen, W, H, step_idx / 20.0, "Синхронизация био-оболочки Эскейва завершена!", font_title, font_ui)
        _pump_quit()
        pygame.time.wait(40)

    clock = pygame.time.Clock()
    start_t = time.perf_counter()
    axis_names = ["X", "Y", "Z"]
    move_axis_idx = 0

    while True:
        dt = clock.tick(120)
        t_sec = time.perf_counter() - start_t

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    if show_lipky_eyes:
                        show_lipky_eyes = False
                    elif is_fullscreen:
                        is_fullscreen = False
                        display_screen = pygame.display.set_mode((W, H), pygame.DOUBLEBUF)
                    else:
                        pygame.quit()
                        sys.exit()
                elif event.key == pygame.K_v:
                    show_lipky_eyes = not show_lipky_eyes
                elif event.key == pygame.K_b:
                    move_axis_idx = (move_axis_idx + 1) % 3
                elif event.key == pygame.K_F11:
                    is_fullscreen = not is_fullscreen
                    if is_fullscreen:
                        display_screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN | pygame.DOUBLEBUF)
                    else:
                        display_screen = pygame.display.set_mode((W, H), pygame.DOUBLEBUF)
                elif event.key == pygame.K_SPACE:
                    auto_spin = not auto_spin
                elif event.key == pygame.K_r:
                    trans = [0.0, 26.0, 0.0]
                    scale = [1.0, 1.0, 1.0]
                    arb_p0 = [0.0, 0.0, 0.0]
                    arb_axis = [1.0, 1.0, 0.5]
                    arb_angle = 0.0
                elif event.key in (pygame.K_n, pygame.K_m):
                    step = 1 if event.key == pygame.K_m else -1
                    letter_idx = (letter_idx + step) % len(AVAILABLE_LETTERS)
                    current_letter = AVAILABLE_LETTERS[letter_idx]
                    base_verts, edges, faces = build_3d_letter_mesh(current_letter)
                elif event.key == pygame.K_u:
                    a = t_sec * 1.7
                    arb_axis = [round(math.cos(a), 2), 1.0, round(math.sin(a), 2)]
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                dragging_cam = True
                last_mouse = event.pos
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging_cam = False
            elif event.type == pygame.MOUSEMOTION and dragging_cam:
                dx = event.pos[0] - last_mouse[0]
                dy = event.pos[1] - last_mouse[1]
                cam_yaw += dx * 0.006
                cam_pitch = max(-1.2, min(1.2, cam_pitch + dy * 0.006))
                last_mouse = event.pos
            elif event.type == pygame.MOUSEWHEEL:
                cam_dist = max(260.0, min(920.0, cam_dist - event.y * 28.0))

        if show_lipky_eyes:
            mx, my = pygame.mouse.get_pos()
            if is_fullscreen:
                dw, dh = display_screen.get_size()
                mx = int(mx * W / max(1, dw))
                my = int(my * H / max(1, dh))
            lipky_screen.render(screen, (mx, my), t_sec, current_letter)
            if is_fullscreen:
                pygame.transform.scale(screen, display_screen.get_size(), display_screen)
            else:
                display_screen.blit(screen, (0, 0))
            pygame.display.flip()
            continue

        keys = pygame.key.get_pressed()

        move_speed = 3.2
        if keys[pygame.K_UP]:
            trans[move_axis_idx] += move_speed
        if keys[pygame.K_DOWN]:
            trans[move_axis_idx] -= move_speed
        if keys[pygame.K_w]:
            trans[1] += move_speed
        if keys[pygame.K_s]:
            trans[1] -= move_speed
        if keys[pygame.K_q]:
            trans[2] -= move_speed
        if keys[pygame.K_e]:
            trans[2] += move_speed

        if keys[pygame.K_EQUALS] or keys[pygame.K_KP_PLUS]:
            scale = [min(2.0, s + 0.018) for s in scale]
        if keys[pygame.K_MINUS] or keys[pygame.K_KP_MINUS]:
            scale = [max(0.35, s - 0.018) for s in scale]

        rot_left = keys[pygame.K_a] or keys[pygame.K_LEFT]
        rot_right = keys[pygame.K_d] or keys[pygame.K_RIGHT]
        fast_rot_speed = 3.8

        if rot_left and not rot_right:
            arb_angle = (arb_angle - fast_rot_speed) % 360.0
        elif rot_right and not rot_left:
            arb_angle = (arb_angle + fast_rot_speed) % 360.0
        elif auto_spin:
            arb_angle = (arb_angle + 0.75) % 360.0

        m_scale = mat_scale(*scale)
        m_rot = mat_rotate_arbitrary_axis(arb_p0, arb_axis, arb_angle)
        m_trans = mat_translate(*trans)
        total_matrix = m_trans @ m_rot @ m_scale
        transformed_verts = (base_verts @ total_matrix.T)[:, :3]

        limit_xz = floor_span - 14.0
        min_x, max_x = float(np.min(transformed_verts[:, 0])), float(np.max(transformed_verts[:, 0]))
        min_y, max_y = float(np.min(transformed_verts[:, 1])), float(np.max(transformed_verts[:, 1]))
        min_z, max_z = float(np.min(transformed_verts[:, 2])), float(np.max(transformed_verts[:, 2]))

        corr_x, corr_y, corr_z = 0.0, 0.0, 0.0
        if min_x < -limit_xz:
            corr_x = -limit_xz - min_x
        elif max_x > limit_xz:
            corr_x = limit_xz - max_x

        if min_z < -limit_xz:
            corr_z = -limit_xz - min_z
        elif max_z > limit_xz:
            corr_z = limit_xz - max_z

        if min_y < -85.0:
            corr_y = -85.0 - min_y
        elif max_y > 185.0:
            corr_y = 185.0 - max_y

        if corr_x != 0.0 or corr_y != 0.0 or corr_z != 0.0:
            trans[0] += corr_x
            trans[1] += corr_y
            trans[2] += corr_z
            m_trans = mat_translate(*trans)
            total_matrix = m_trans @ m_rot @ m_scale
            transformed_verts = (base_verts @ total_matrix.T)[:, :3]

        norm_u = max(1e-6, math.sqrt(sum(c * c for c in arb_axis)))
        u_unit = [c / norm_u for c in arb_axis]
        arb_line_3d = np.array([
            (trans[0] - u_unit[0] * 145.0, trans[1] - u_unit[1] * 145.0, trans[2] - u_unit[2] * 145.0),
            (trans[0] + u_unit[0] * 145.0, trans[1] + u_unit[1] * 145.0, trans[2] + u_unit[2] * 145.0),
        ], dtype=np.float32)

        center_x = W // 2 - 40
        center_y = H // 2 - 15
        vx_l, vy_l, vz_l, ax_x, ax_y, ax_z, ux_2d, uy_2d, uz_2d = space_bg.render_voxels_and_scene(
            screen, transformed_verts, edges, axes_pts, arb_line_3d,
            cam_yaw, cam_pitch, cam_dist, center_x, center_y, t_sec, faces=faces
        )

        zbuf = space_bg.z_buffer
        lw, lh = space_bg.low_w, space_bg.low_h

        def is_visible_z(sx, sy, sz):
            lx, ly = int(sx * 0.5), int(sy * 0.5)
            if 0 <= lx < lw and 0 <= ly < lh:
                return sz <= float(zbuf[lx, ly]) + 4.5
            return True

        for k, (acol, albl) in enumerate([(V_BLOOD_RED, "X"), (V_FOSTRAL_GREEN, "Y"), (V_AMBER, "Z")]):
            ex, ey, ez = ax_x[k + 1], ax_y[k + 1], ax_z[k + 1]
            if is_visible_z(ex, ey, ez):
                pygame.draw.circle(screen, acol, (int(ex), int(ey)), 4)
                screen.blit(font_ui.render(albl, True, acol), (ex + 6, ey - 8))

        if is_visible_z(ux_2d[1], uy_2d[1], uz_2d[1]):
            pygame.draw.circle(screen, V_GOLD, (int(ux_2d[1]), int(uy_2d[1])), 5)
            screen.blit(font_small.render("Ось U", True, V_GOLD), (ux_2d[1] + 7, uy_2d[1] - 7))

        for idx_v in range(len(vx_l)):
            if is_visible_z(vx_l[idx_v], vy_l[idx_v], vz_l[idx_v]):
                pygame.draw.circle(screen, V_GOLD, (int(vx_l[idx_v]), int(vy_l[idx_v])), 3)

        proj_w, proj_h = 268, 268
        px_right = W - proj_w - 18
        r_oxy = pygame.Rect(px_right, 18, proj_w, proj_h)
        r_oxz = pygame.Rect(px_right, 300, proj_w, proj_h)
        r_oyz = pygame.Rect(px_right, 582, proj_w, proj_h)

        draw_ortho_viewport(screen, r_oxy, "ПРОЕКЦИЯ Oxy (СПЕРЕДИ)", transformed_verts, edges, ("X", "Y", 0, 1), font_title, font_small, t_sec, 0.5)
        draw_ortho_viewport(screen, r_oxz, "ПРОЕКЦИЯ Oxz (СВЕРХУ)", transformed_verts, edges, ("X", "Z", 0, 2), font_title, font_small, t_sec, 1.7)
        draw_ortho_viewport(screen, r_oyz, "ПРОЕКЦИЯ Oyz (СБОКУ)", transformed_verts, edges, ("Z", "Y", 2, 1), font_title, font_small, t_sec, 2.9)

        fps_now = int(round(clock.get_fps())) if clock.get_fps() > 0 else int(1000.0 / max(1, dt))
        hud_box = pygame.Rect(18, 18, 422, 495)
        draw_living_bio_panel(screen, hud_box, f"МЕХОС «{current_letter}» // МАТРИЦА 4x4 ({fps_now} FPS)", font_title, t_sec, seed=0.0, accent_col=V_AMBER)

        active_ax_name = axis_names[move_axis_idx]
        info_lines = [
            (f"Ось сдвига [B]: {active_ax_name} | Вокселей: {space_bg.n_pins}", V_FOSTRAL_GREEN),
            (f"Перенос T: ({trans[0]:.1f}, {trans[1]:.1f}, {trans[2]:.1f})", V_BONE),
            (f"Масштаб S: ({scale[0]:.2f}, {scale[1]:.2f}, {scale[2]:.2f})", V_BONE),
            (f"Ось U: ({arb_axis[0]:.2f}, {arb_axis[1]:.2f}, {arb_axis[2]:.2f}) | Угол: {arb_angle:.1f}°", V_GOLD),
        ]
        for idx, (txt, col) in enumerate(info_lines):
            screen.blit(font_ui.render(txt, True, col), (32, 52 + idx * 19))

        screen.blit(font_ui.render("ИТОГОВАЯ МАТРИЦА ПРЕОБРАЗОВАНИЯ M (4x4):", True, V_AMBER), (32, 136))
        mat_bg = pygame.Rect(32, 156, 386, 94)
        pygame.draw.rect(screen, (14, 10, 6), mat_bg)
        pygame.draw.rect(screen, V_RUST_EDGE, mat_bg, 2)
        for r_idx in range(4):
            row_vals = total_matrix[r_idx]
            row_str = f"[ {row_vals[0]:7.3f}  {row_vals[1]:7.3f}  {row_vals[2]:7.3f}  {row_vals[3]:7.2f} ]"
            screen.blit(font_ui.render(row_str, True, V_SLIME_LIME if r_idx < 3 else V_GOLD), (40, 163 + r_idx * 20))

        controls = [
            ("[N / M] Сменить первую букву фамилии", V_FOSTRAL_GREEN),
            ("[B] Ось сдвига (X/Y/Z) | [↑ / ↓] Движение", V_SLIME_LIME),
            ("[A / D] или [← / →] Быстрый поворот (5x)", V_AMBER),
            ("[+ / -] Масштаб | [U] Ось U | [SPACE] Авто-вращ.", V_GOLD),
            ("[V] ??? | [F11] Полный экран", V_SLIME_LIME),
            ("[R] Сброс | ЛКМ + мышь: камера | Колесо: зум", V_BLOOD_RED),
        ]
        for idx, (txt, col) in enumerate(controls):
            screen.blit(font_small.render(txt, True, col), (32, 262 + idx * 20))

        draw_living_frame_tendrils(screen, W, H, t_sec)

        static_bugs = [
            (hud_box.right - 46, hud_box.top + 12, 0.25, 0.90, 2),
            (hud_box.left + 20, hud_box.bottom - 12, 0.40, 1.05, 1),
            (hud_box.right - 22, hud_box.bottom - 12, -2.50, 0.95, 0),
            (r_oxy.left + 16, r_oxy.bottom - 12, -0.55, 0.95, 0),
            (r_oxz.left + 16, r_oxz.top + 14, 0.65, 0.95, 1),
            (r_oyz.left + 16, r_oyz.bottom - 12, -0.40, 1.00, 0),
        ]
        for b_idx, (bx, by, bang, bsc, bvar) in enumerate(static_bugs):
            wobble = math.sin(t_sec * 2.2 + b_idx * 1.3) * 0.22
            draw_vangers_bug(screen, bx, by, bang + wobble, bsc, t_sec + b_idx * 0.6, variant=bvar)

        if is_fullscreen:
            pygame.transform.scale(screen, display_screen.get_size(), display_screen)
        else:
            display_screen.blit(screen, (0, 0))

        pygame.display.flip()


if __name__ == "__main__":
    main()
