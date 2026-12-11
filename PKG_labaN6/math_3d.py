import math
import numpy as np
from numba import njit, prange


def mat_translate(tx, ty, tz):
    m = np.eye(4, dtype=np.float32)
    m[0, 3], m[1, 3], m[2, 3] = tx, ty, tz
    return m


def mat_scale(sx, sy, sz):
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[1, 1], m[2, 2] = sx, sy, sz
    return m


def mat_rotate_arbitrary_axis(p0, axis_dir, angle_deg):
    ux, uy, uz = axis_dir
    norm = math.sqrt(ux * ux + uy * uy + uz * uz)
    if norm < 1e-8:
        return np.eye(4, dtype=np.float32)
    ux, uy, uz = ux / norm, uy / norm, uz / norm
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    t = 1.0 - c
    rot = np.array([
        (t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy, 0.0),
        (t * ux * uy + s * uz, t * uy * uy + c, t * uy * uz - s * ux, 0.0),
        (t * ux * uz - s * uy, t * uy * uz + s * ux, t * uz * uz + c, 0.0),
        (0.0, 0.0, 0.0, 1.0)
    ], dtype=np.float32)
    return mat_translate(p0[0], p0[1], p0[2]) @ rot @ mat_translate(-p0[0], -p0[1], -p0[2])


def project_perspective(pts_3d, yaw, pitch, dist, cx, cy, fov=680.0):
    cyaw, syaw = math.cos(yaw), math.sin(yaw)
    cpit, spit = math.cos(pitch), math.sin(pitch)
    ry = np.array([(cyaw, 0.0, syaw), (0.0, 1.0, 0.0), (-syaw, 0.0, cyaw)], dtype=np.float32)
    rx = np.array([(1.0, 0.0, 0.0), (0.0, cpit, -spit), (0.0, spit, cpit)], dtype=np.float32)
    cam_pts = (pts_3d @ ry.T) @ rx.T
    z_cam = cam_pts[:, 2] + dist
    inv_z = fov / np.maximum(35.0, z_cam)
    return cam_pts[:, 0] * inv_z + cx, -cam_pts[:, 1] * inv_z + cy, z_cam


@njit(parallel=True, fastmath=True)
def update_pin_art_heights(grid_xz, edges_xz, target_heights, current_heights, dt_factor):
    floor_y = -115.0
    max_to_xz = -floor_y
    n_edges = edges_xz.shape[0]
    inv_sigma = -1.0 / 1950.0

    for i in prange(grid_xz.shape[0]):
        px, pz = grid_xz[i, 0], grid_xz[i, 1]
        max_pull = 0.0
        sum_influence = 0.0

        for e in range(n_edges):
            ax, az, ay = edges_xz[e, 0], edges_xz[e, 1], edges_xz[e, 2]
            bx, bz, by = edges_xz[e, 3], edges_xz[e, 4], edges_xz[e, 5]

            vx, vy, vz = bx - ax, by - ay, bz - az
            len2 = vx * vx + vy * vy + vz * vz
            if len2 < 1e-6:
                t = 0.0
            else:
                t = ((px - ax) * vx + (floor_y - ay) * vy + (pz - az) * vz) / len2
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0

            cx = ax + t * vx
            cz = az + t * vz
            dx = px - cx
            dz = pz - cz
            d2_xz = dx * dx + dz * dz
            if d2_xz > 18000.0:
                continue

            cy = ay + t * vy
            dy = cy - floor_y
            if dy < 0.0:
                dy = 0.0

            d2_y = dy * dy * 0.05
            influence = math.exp((d2_xz + d2_y) * inv_sigma)

            desired_h = dy if dy < max_to_xz else max_to_xz
            pull = influence * desired_h

            if pull > max_pull:
                max_pull = pull
            sum_influence += influence

        boost = 1.0 + 0.16 * min(1.0, sum_influence * 0.25)
        target = max_pull * boost
        if target > max_to_xz:
            target = max_to_xz
        target_heights[i] = target
        current_heights[i] += (target - current_heights[i]) * dt_factor
