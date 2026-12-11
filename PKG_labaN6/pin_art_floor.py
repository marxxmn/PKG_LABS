import math
import numpy as np
import pygame
from numba import njit
from math_3d import project_perspective, update_pin_art_heights


def _lerp_rgb(c1, c2, t):
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def _build_fostral_voxel_lut():
    c_mud = (16, 12, 7)
    c_rust = (104, 58, 18)
    c_moss = (96, 204, 24)
    c_amber = (252, 196, 38)

    lut_top = np.zeros((256, 3), dtype=np.uint8)
    lut_side_l = np.zeros((256, 3), dtype=np.uint8)
    lut_side_r = np.zeros((256, 3), dtype=np.uint8)

    for i in range(256):
        ratio = i / 255.0
        if ratio < 0.18:
            r, g, b = _lerp_rgb(c_mud, c_rust, ratio / 0.18)
        elif ratio < 0.56:
            t = (ratio - 0.18) / 0.38
            r, g, b = _lerp_rgb(c_rust, c_moss, t * t * (3.0 - 2.0 * t))
        elif ratio < 0.72:
            r, g, b = c_moss
        else:
            t = (ratio - 0.72) / 0.28
            r, g, b = _lerp_rgb(c_moss, c_amber, t * t * (3.0 - 2.0 * t))

        lut_top[i] = (r, g, b)
        lut_side_l[i] = (max(5, int(r * 0.65)), max(4, int(g * 0.65)), max(2, int(b * 0.58)))
        lut_side_r[i] = (max(3, int(r * 0.38)), max(2, int(g * 0.38)), max(1, int(b * 0.34)))

    return lut_top, lut_side_l, lut_side_r


@njit(fastmath=True)
def _fill_quad_z_jit(
    buf, zbuf,
    x0, y0, z0, x1, y1, z1, x2, y2, z2, x3, y3, z3,
    r, g, b, dither
):
    w = buf.shape[0]
    h = buf.shape[1]
    min_x = int(min(min(x0, x1), min(x2, x3)))
    max_x = int(max(max(x0, x1), max(x2, x3)))
    min_y = int(min(min(y0, y1), min(y2, y3)))
    max_y = int(max(max(y0, y1), max(y2, y3)))
    if min_x < 0:
        min_x = 0
    if max_x >= w:
        max_x = w - 1
    if min_y < 0:
        min_y = 0
    if max_y >= h:
        max_y = h - 1
    if min_x > max_x or min_y > max_y:
        return

    dx0, dy0 = x1 - x0, y1 - y0
    dx1, dy1 = x2 - x1, y2 - y1
    dx2, dy2 = x3 - x2, y3 - y2
    dx3, dy3 = x0 - x3, y0 - y3

    dz1, dz3 = z1 - z0, z3 - z0
    denom = dx0 * (-dy3) - dy0 * (-dx3)
    if abs(denom) > 1e-5:
        inv_d = 1.0 / denom
        dz_dx = (dz1 * (-dy3) - dz3 * dy0) * inv_d
        dz_dy = (dx0 * dz3 - (-dx3) * dz1) * inv_d
    else:
        dz_dx = 0.0
        dz_dy = 0.0

    r_hi = min(255, r + dither)
    g_hi = min(255, g + dither)
    b_hi = min(255, b + (dither >> 1))
    r_lo = max(0, r - dither)
    g_lo = max(0, g - dither)
    b_lo = max(0, b - (dither >> 1))

    row_c0 = dx0 * (min_y - y0) - dy0 * (min_x - x0)
    row_c1 = dx1 * (min_y - y1) - dy1 * (min_x - x1)
    row_c2 = dx2 * (min_y - y2) - dy2 * (min_x - x2)
    row_c3 = dx3 * (min_y - y3) - dy3 * (min_x - x3)
    row_z = z0 + dz_dx * (min_x - x0) + dz_dy * (min_y - y0)

    for py in range(min_y, max_y + 1):
        c0 = row_c0
        c1 = row_c1
        c2 = row_c2
        c3 = row_c3
        z_val = row_z
        for px in range(min_x, max_x + 1):
            if (c0 >= 0.0 and c1 >= 0.0 and c2 >= 0.0 and c3 >= 0.0) or (
                c0 <= 0.0 and c1 <= 0.0 and c2 <= 0.0 and c3 <= 0.0
            ):
                if z_val < zbuf[px, py]:
                    zbuf[px, py] = z_val
                    if ((px + py) & 1) == 0:
                        buf[px, py, 0] = r_hi
                        buf[px, py, 1] = g_hi
                        buf[px, py, 2] = b_hi
                    else:
                        buf[px, py, 0] = r_lo
                        buf[px, py, 1] = g_lo
                        buf[px, py, 2] = b_lo
            c0 -= dy0
            c1 -= dy1
            c2 -= dy2
            c3 -= dy3
            z_val += dz_dx
        row_c0 += dx0
        row_c1 += dx1
        row_c2 += dx2
        row_c3 += dx3
        row_z += dz_dy


@njit(fastmath=True)
def _write_letter_faces_z_jit(zbuf, vx, vy, vz, faces_idx):
    w = zbuf.shape[0]
    h = zbuf.shape[1]
    n_faces = faces_idx.shape[0]

    for f in range(n_faces):
        i0 = faces_idx[f, 0]
        i1 = faces_idx[f, 1]
        i2 = faces_idx[f, 2]
        i3 = faces_idx[f, 3]

        x0, y0, z0 = vx[i0], vy[i0], vz[i0]
        x1, y1, z1 = vx[i1], vy[i1], vz[i1]
        x2, y2, z2 = vx[i2], vy[i2], vz[i2]
        x3, y3, z3 = vx[i3], vy[i3], vz[i3]

        if z0 <= 35.0 or z1 <= 35.0 or z2 <= 35.0 or z3 <= 35.0:
            continue

        min_x = int(min(min(x0, x1), min(x2, x3)))
        max_x = int(max(max(x0, x1), max(x2, x3)))
        min_y = int(min(min(y0, y1), min(y2, y3)))
        max_y = int(max(max(y0, y1), max(y2, y3)))
        if min_x < 0:
            min_x = 0
        if max_x >= w:
            max_x = w - 1
        if min_y < 0:
            min_y = 0
        if max_y >= h:
            max_y = h - 1
        if min_x > max_x or min_y > max_y:
            continue

        dx0, dy0 = x1 - x0, y1 - y0
        dx1, dy1 = x2 - x1, y2 - y1
        dx2, dy2 = x3 - x2, y3 - y2
        dx3, dy3 = x0 - x3, y0 - y3

        dz1, dz3 = z1 - z0, z3 - z0
        denom = dx0 * (-dy3) - dy0 * (-dx3)
        if abs(denom) > 1e-5:
            inv_d = 1.0 / denom
            dz_dx = (dz1 * (-dy3) - dz3 * dy0) * inv_d
            dz_dy = (dx0 * dz3 - (-dx3) * dz1) * inv_d
        else:
            dz_dx = 0.0
            dz_dy = 0.0

        row_c0 = dx0 * (min_y - y0) - dy0 * (min_x - x0)
        row_c1 = dx1 * (min_y - y1) - dy1 * (min_x - x1)
        row_c2 = dx2 * (min_y - y2) - dy2 * (min_x - x2)
        row_c3 = dx3 * (min_y - y3) - dy3 * (min_x - x3)
        row_z = z0 + dz_dx * (min_x - x0) + dz_dy * (min_y - y0) + 1.8

        for py in range(min_y, max_y + 1):
            c0 = row_c0
            c1 = row_c1
            c2 = row_c2
            c3 = row_c3
            z_val = row_z
            for px in range(min_x, max_x + 1):
                if (c0 >= 0.0 and c1 >= 0.0 and c2 >= 0.0 and c3 >= 0.0) or (
                    c0 <= 0.0 and c1 <= 0.0 and c2 <= 0.0 and c3 <= 0.0
                ):
                    if z_val < zbuf[px, py]:
                        zbuf[px, py] = z_val
                c0 -= dy0
                c1 -= dy1
                c2 -= dy2
                c3 -= dy3
                z_val += dz_dx
            row_c0 += dx0
            row_c1 += dx1
            row_c2 += dx2
            row_c3 += dx3
            row_z += dz_dy
@njit(fastmath=True)
def _render_grid_fast_jit(
    buf, zbuf, grid_size, span, floor_y, hs,
    curr_h, base_relief, t_sec,
    cam_yaw, cam_pitch, cam_dist, lcx, lcy, lfov,
    lut_top, lut_side_l, lut_side_r
):
    cyaw = math.cos(cam_yaw)
    syaw = math.sin(cam_yaw)
    cpit = math.cos(cam_pitch)
    spit = math.sin(cam_pitch)

    m00, m02 = cyaw, syaw
    m10, m11, m12 = syaw * spit, cpit, -cyaw * spit
    m20, m21, m22 = -syaw * cpit, spit, cyaw * cpit

    cam_x = -syaw * cpit * cam_dist
    cam_z = cyaw * cpit * cam_dist

    step = (2.0 * span) / max(1, grid_size - 1)
    y_bot = floor_y - 18.0

    ix_start = 0 if cam_x >= 0.0 else grid_size - 1
    ix_end = grid_size if cam_x >= 0.0 else -1
    ix_step = 1 if cam_x >= 0.0 else -1

    iz_start = 0 if cam_z >= 0.0 else grid_size - 1
    iz_end = grid_size if cam_z >= 0.0 else -1
    iz_step = 1 if cam_z >= 0.0 else -1

    t1 = t_sec * 1.8
    t2 = t_sec * 1.4

    for iz in range(iz_start, iz_end, iz_step):
        pz = -span + iz * step
        sin_z = math.cos(pz * 0.025 - t2)
        row_off = iz * grid_size
        z_a = pz - hs
        z_b = pz + hs

        for ix in range(ix_start, ix_end, ix_step):
            i = row_off + ix
            px = -span + ix * step
            wave = math.sin(px * 0.025 + t1) * sin_z * 1.2
            rel = base_relief[i]
            th = curr_h[i] + rel + wave
            if th < 0.0:
                th = 0.0
            y_top = floor_y + th

            x_a = px - hs
            x_b = px + hs

            cz_c = m20 * px + m21 * y_top + m22 * pz + cam_dist
            if cz_c <= 35.0:
                continue

            c0x = m00 * x_a + m02 * z_a
            c0z = m20 * x_a + m22 * z_a + cam_dist
            c1x = m00 * x_b + m02 * z_a
            c1z = m20 * x_b + m22 * z_a + cam_dist
            c2x = m00 * x_b + m02 * z_b
            c2z = m20 * x_b + m22 * z_b + cam_dist
            c3x = m00 * x_a + m02 * z_b
            c3z = m20 * x_a + m22 * z_b + cam_dist

            ty_base0 = m10 * x_a + m12 * z_a
            ty_base1 = m10 * x_b + m12 * z_a
            ty_base2 = m10 * x_b + m12 * z_b
            ty_base3 = m10 * x_a + m12 * z_b

            tz0 = c0z + m21 * y_top
            tz1 = c1z + m21 * y_top
            tz2 = c2z + m21 * y_top
            tz3 = c3z + m21 * y_top
            if tz0 <= 35.0 or tz1 <= 35.0 or tz2 <= 35.0 or tz3 <= 35.0:
                continue

            inv0 = lfov / tz0
            inv1 = lfov / tz1
            inv2 = lfov / tz2
            inv3 = lfov / tz3

            tx0 = c0x * inv0 + lcx
            ty0 = -(ty_base0 + m11 * y_top) * inv0 + lcy
            tx1 = c1x * inv1 + lcx
            ty1 = -(ty_base1 + m11 * y_top) * inv1 + lcy
            tx2 = c2x * inv2 + lcx
            ty2 = -(ty_base2 + m11 * y_top) * inv2 + lcy
            tx3 = c3x * inv3 + lcx
            ty3 = -(ty_base3 + m11 * y_top) * inv3 + lcy

            c_idx = int(((th - rel * 0.35) / 112.0) * 255.0)
            if c_idx > 255:
                c_idx = 255
            elif c_idx < 0:
                c_idx = 0

            tr, tg, tb = lut_top[c_idx, 0], lut_top[c_idx, 1], lut_top[c_idx, 2]
            dith = 8 if th > 2.0 else 4
            _fill_quad_z_jit(
                buf, zbuf,
                tx0, ty0, tz0 - 0.1, tx1, ty1, tz1 - 0.1, tx2, ty2, tz2 - 0.1, tx3, ty3, tz3 - 0.1,
                tr, tg, tb, dith
            )

            if th > 0.25:
                bz0 = c0z + m21 * y_bot
                bz1 = c1z + m21 * y_bot
                bz2 = c2z + m21 * y_bot
                bz3 = c3z + m21 * y_bot

                binv0 = lfov / max(35.0, bz0)
                binv1 = lfov / max(35.0, bz1)
                binv2 = lfov / max(35.0, bz2)
                binv3 = lfov / max(35.0, bz3)

                bx0 = c0x * binv0 + lcx
                by0 = -(ty_base0 + m11 * y_bot) * binv0 + lcy
                bx1 = c1x * binv1 + lcx
                by1 = -(ty_base1 + m11 * y_bot) * binv1 + lcy
                bx2 = c2x * binv2 + lcx
                by2 = -(ty_base2 + m11 * y_bot) * binv2 + lcy
                bx3 = c3x * binv3 + lcx
                by3 = -(ty_base3 + m11 * y_bot) * binv3 + lcy

                if cam_z < z_a:
                    sr, sg, sb = lut_side_l[c_idx, 0], lut_side_l[c_idx, 1], lut_side_l[c_idx, 2]
                    _fill_quad_z_jit(buf, zbuf, bx0, by0, bz0, bx1, by1, bz1, tx1, ty1, tz1, tx0, ty0, tz0, sr, sg, sb, 6)
                elif cam_z > z_b:
                    sr, sg, sb = lut_side_l[c_idx, 0], lut_side_l[c_idx, 1], lut_side_l[c_idx, 2]
                    _fill_quad_z_jit(buf, zbuf, bx2, by2, bz2, bx3, by3, bz3, tx3, ty3, tz3, tx2, ty2, tz2, sr, sg, sb, 6)

                if cam_x > x_b:
                    sr, sg, sb = lut_side_r[c_idx, 0], lut_side_r[c_idx, 1], lut_side_r[c_idx, 2]
                    _fill_quad_z_jit(buf, zbuf, bx1, by1, bz1, bx2, by2, bz2, tx2, ty2, tz2, tx1, ty1, tz1, sr, sg, sb, 6)
                elif cam_x < x_a:
                    sr, sg, sb = lut_side_r[c_idx, 0], lut_side_r[c_idx, 1], lut_side_r[c_idx, 2]
                    _fill_quad_z_jit(buf, zbuf, bx3, by3, bz3, bx0, by0, bz0, tx0, ty0, tz0, tx3, ty3, tz3, sr, sg, sb, 6)


@njit(fastmath=True)
def draw_occluded_line_3d(buf, zbuf, x0, y0, z0, x1, y1, z1, r, g, b, thickness):
    w = buf.shape[0]
    h = buf.shape[1]
    dx = x1 - x0
    dy = y1 - y0
    steps = int(max(abs(dx), abs(dy)))
    if steps < 1:
        steps = 1

    inv_steps = 1.0 / steps
    dz = z1 - z0
    for s in range(steps + 1):
        t = s * inv_steps
        px = int(x0 + dx * t)
        py = int(y0 + dy * t)
        pz = z0 + dz * t
        if 0 <= px < w and 0 <= py < h:
            if pz <= zbuf[px, py] + 0.6:
                buf[px, py, 0] = r
                buf[px, py, 1] = g
                buf[px, py, 2] = b
                if thickness > 1 and px + 1 < w and py + 1 < h:
                    buf[px + 1, py, 0] = r
                    buf[px + 1, py, 1] = g
                    buf[px + 1, py, 2] = b
                    buf[px, py + 1, 0] = r
                    buf[px, py + 1, 1] = g
                    buf[px, py + 1, 2] = b
@njit(fastmath=True)
def _draw_letter_edges_z_jit(buf, zbuf, vx, vy, vz, edges_idx):
    w = buf.shape[0]
    h = buf.shape[1]
    n_edges = edges_idx.shape[0]

    for e in range(n_edges):
        u = edges_idx[e, 0]
        v = edges_idx[e, 1]
        x0, y0, z0 = vx[u], vy[u], vz[u]
        x1, y1, z1 = vx[v], vy[v], vz[v]

        dx = x1 - x0
        dy = y1 - y0
        dz = z1 - z0
        steps = int(max(abs(dx), abs(dy)))
        if steps < 1:
            steps = 1

        inv_steps = 1.0 / steps
        for s in range(steps + 1):
            t = s * inv_steps
            px = int(x0 + dx * t)
            py = int(y0 + dy * t)
            pz = z0 + dz * t
            if 0 <= px < w and 0 <= py < h:
                if pz <= zbuf[px, py] + 0.6:
                    buf[px, py, 0] = 178
                    buf[px, py, 1] = 255
                    buf[px, py, 2] = 52
                    if px + 1 < w and py + 1 < h:
                        buf[px + 1, py, 0] = 178
                        buf[px + 1, py, 1] = 255
                        buf[px + 1, py, 2] = 52
                        buf[px, py + 1, 0] = 178
                        buf[px, py + 1, 1] = 255
                        buf[px, py + 1, 2] = 52
                else:
                    buf[px, py, 0] = 128
                    buf[px, py, 1] = 76
                    buf[px, py, 2] = 24


@njit(fastmath=True)
def _fill_edges_arr_jit(verts_3d, edges_idx, out_arr):
    for i in range(edges_idx.shape[0]):
        u = edges_idx[i, 0]
        v = edges_idx[i, 1]
        out_arr[i, 0] = verts_3d[u, 0]
        out_arr[i, 1] = verts_3d[u, 2]
        out_arr[i, 2] = verts_3d[u, 1]
        out_arr[i, 3] = verts_3d[v, 0]
        out_arr[i, 4] = verts_3d[v, 2]
        out_arr[i, 5] = verts_3d[v, 1]


class PinArtFloorAndSpace:
    def __init__(self, width, height, grid_size=112, span=240.0, floor_y=-115.0):
        self.w = width
        self.h = height
        self.low_w = width // 2
        self.low_h = height // 2
        self.grid_size = grid_size
        self.span = span
        self.floor_y = floor_y

        self.bg_low_array = self._build_fostral_sky_array()
        self.frame_low_array = np.zeros((self.low_w, self.low_h, 3), dtype=np.uint8)
        self.z_buffer = np.full((self.low_w, self.low_h), 1e9, dtype=np.float32)
        self.low_surf = pygame.Surface((self.low_w, self.low_h)).convert()

        self.lut_top, self.lut_side_l, self.lut_side_r = _build_fostral_voxel_lut()

        lin = np.linspace(-span, span, grid_size, dtype=np.float32)
        gx, gz = np.meshgrid(lin, lin)
        self.grid_xz = np.column_stack((gx.ravel(), gz.ravel())).astype(np.float32)
        self.n_pins = self.grid_xz.shape[0]

        dist_r = np.sqrt(self.grid_xz[:, 0] ** 2 + self.grid_xz[:, 1] ** 2)
        rim_hills = np.maximum(0.0, (dist_r - 125.0) * 0.14) * (
            0.6 + 0.4 * np.sin(self.grid_xz[:, 0] * 0.05) * np.cos(self.grid_xz[:, 1] * 0.05)
        )
        self.base_relief = rim_hills.astype(np.float32)

        self.target_h = np.zeros(self.n_pins, dtype=np.float32)
        self.curr_h = np.zeros(self.n_pins, dtype=np.float32)

        cell_size = (2.0 * span) / max(1, grid_size - 1)
        self.hs = cell_size * 0.495
        self._edges_buf = np.empty((64, 6), dtype=np.float32)
        self._cached_edges_ref = None
        self._cached_edges_idx = np.empty((0, 2), dtype=np.int32)

        r_span = span + self.hs * 2.0
        self.orbit_ring = np.array([
            (-r_span, floor_y, -r_span),
            (r_span, floor_y, -r_span),
            (r_span, floor_y, r_span),
            (-r_span, floor_y, r_span),
        ], dtype=np.float32)

    def _build_fostral_sky_array(self):
        arr = np.zeros((self.low_w, self.low_h, 3), dtype=np.uint8)
        for y in range(self.low_h):
            t = y / max(1, self.low_h - 1)
            glow = math.sin(t * math.pi)
            arr[:, y, 0] = int(14 + 26 * glow)
            arr[:, y, 1] = int(16 + 24 * glow)
            arr[:, y, 2] = int(7 + 9 * glow)
        arr[::2, ::2, 0] += 3
        arr[::2, ::2, 1] += 4
        return arr

    def render_voxels_and_scene(
        self, screen, verts_3d, edges, axes_pts, arb_line_3d,
        cam_yaw, cam_pitch, cam_dist, cx, cy, t_sec, faces=None
    ):
        np.copyto(self.frame_low_array, self.bg_low_array)
        self.z_buffer.fill(1e9)

        n_edges = len(edges)
        if n_edges > 0:
            if edges is not self._cached_edges_ref:
                self._cached_edges_ref = edges
                self._cached_edges_idx = np.asarray(edges, dtype=np.int32)
            if self._edges_buf.shape[0] < n_edges:
                self._edges_buf = np.empty((n_edges, 6), dtype=np.float32)
            edges_arr = self._edges_buf[:n_edges]
            _fill_edges_arr_jit(verts_3d, self._cached_edges_idx, edges_arr)
            update_pin_art_heights(self.grid_xz, edges_arr, self.target_h, self.curr_h, 0.14)

        lcx, lcy, lfov = cx * 0.5, cy * 0.5, 340.0

        _render_grid_fast_jit(
            self.frame_low_array, self.z_buffer,
            self.grid_size, self.span, self.floor_y, self.hs,
            self.curr_h, self.base_relief, t_sec,
            cam_yaw, cam_pitch, cam_dist, lcx, lcy, lfov,
            self.lut_top, self.lut_side_l, self.lut_side_r
        )

        rx, ry, rz = project_perspective(self.orbit_ring, cam_yaw, cam_pitch, cam_dist, lcx, lcy, fov=lfov)
        for k in range(4):
            kn = (k + 1) & 3
            draw_occluded_line_3d(
                self.frame_low_array, self.z_buffer,
                float(rx[k]), float(ry[k]), float(rz[k]),
                float(rx[kn]), float(ry[kn]), float(rz[kn]),
                215, 140, 22, 1
            )

        ax_x, ax_y, ax_z = project_perspective(axes_pts, cam_yaw, cam_pitch, cam_dist, lcx, lcy, fov=lfov)
        ax_cols = [(214, 42, 24), (108, 228, 28), (232, 148, 22)]
        for k in range(3):
            r, g, b = ax_cols[k]
            draw_occluded_line_3d(
                self.frame_low_array, self.z_buffer,
                float(ax_x[0]), float(ax_y[0]), float(ax_z[0]),
                float(ax_x[k + 1]), float(ax_y[k + 1]), float(ax_z[k + 1]),
                r, g, b, 2
            )

        ux, uy, uz = project_perspective(arb_line_3d, cam_yaw, cam_pitch, cam_dist, lcx, lcy, fov=lfov)
        draw_occluded_line_3d(
            self.frame_low_array, self.z_buffer,
            float(ux[0]), float(uy[0]), float(uz[0]),
            float(ux[1]), float(uy[1]), float(uz[1]),
            255, 208, 68, 2
        )

        vx, vy, vz = project_perspective(verts_3d, cam_yaw, cam_pitch, cam_dist, lcx, lcy, fov=lfov)
        if faces is not None and len(faces) > 0:
            _write_letter_faces_z_jit(self.z_buffer, vx, vy, vz, faces)

        if n_edges > 0:
            _draw_letter_edges_z_jit(
                self.frame_low_array, self.z_buffer,
                vx, vy, vz, self._cached_edges_idx
            )

        pygame.surfarray.blit_array(self.low_surf, self.frame_low_array)
        pygame.transform.scale(self.low_surf, (self.w, self.h), screen)

        return (
            (vx * 2.0).tolist(),
            (vy * 2.0).tolist(),
            vz.tolist(),
            (ax_x * 2.0).tolist(),
            (ax_y * 2.0).tolist(),
            ax_z.tolist(),
            (ux * 2.0).tolist(),
            (uy * 2.0).tolist(),
            uz.tolist(),
        )
