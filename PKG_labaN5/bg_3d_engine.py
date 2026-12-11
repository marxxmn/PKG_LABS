import math
import numpy as np
import pygame


def _make_icosahedron():
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = np.array([
        [-1,  t,  0], [ 1,  t,  0], [-1, -t,  0], [ 1, -t,  0],
        [ 0, -1,  t], [ 0,  1,  t], [ 0, -1, -t], [ 0,  1, -t],
        [ t,  0, -1], [ t,  0,  1], [-t,  0, -1], [-t,  0,  1]
    ], dtype=np.float32)
    verts /= np.linalg.norm(verts[0])
    edges = [
        (0, 11), (0, 5), (0, 1), (0, 7), (0, 10),
        (1, 5), (5, 11), (11, 10), (10, 7), (7, 1),
        (3, 9), (3, 4), (3, 2), (3, 6), (3, 8),
        (4, 9), (2, 4), (6, 2), (8, 6), (9, 8),
        (4, 5), (9, 5), (9, 1), (8, 1), (8, 7),
        (6, 7), (6, 10), (2, 10), (2, 11), (4, 11)
    ]
    return verts, edges


def _make_octahedron():
    verts = np.array([
        (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0), (0.0, -1.0, 0.0),
        (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)
    ], dtype=np.float32)
    edges = [
        (0, 2), (0, 3), (0, 4), (0, 5),
        (1, 2), (1, 3), (1, 4), (1, 5),
        (2, 4), (4, 3), (3, 5), (5, 2)
    ]
    return verts, edges


def _make_tesseract_proj():
    verts = []
    for s in (0.52, 1.0):
        for x in (-s, s):
            for y in (-s, s):
                for z in (-s, s):
                    verts.append([x, y, z])
    verts = np.array(verts, dtype=np.float32)
    edges = []
    for base in (0, 8):
        for i in range(8):
            for j in range(i + 1, 8):
                if bin(i ^ j).count('1') == 1:
                    edges.append((base + i, base + j))
    for i in range(8):
        edges.append((i, i + 8))
    return verts, edges


def _make_prism_ring():
    verts = []
    edges = []
    n = 8
    for ring_idx, r in enumerate((0.55, 1.0)):
        for i in range(n):
            a = 2.0 * math.pi * i / n
            z = 0.35 if ring_idx == 0 else -0.35
            verts.append([r * math.cos(a), r * math.sin(a), z])
    for i in range(n):
        nxt = (i + 1) % n
        edges.append((i, nxt))
        edges.append((n + i, n + nxt))
        edges.append((i, n + i))
    return np.array(verts, dtype=np.float32), edges


class Navy3DBackground:
    def __init__(self, width, height):
        self.w = width
        self.h = height
        self.navy_grad = self._build_navy_gradient()

        shapes = [
            _make_icosahedron(),
            _make_tesseract_proj(),
            _make_octahedron(),
            _make_prism_ring()
        ]

        rng = np.random.default_rng(77)
        self.objects = []
        positions = [
            (220, 480, 3.6), (480, 160, 4.4), (760, 450, 3.1),
            (1080, 240, 3.9), (1260, 660, 3.5), (340, 760, 4.1),
            (920, 740, 3.8), (620, 700, 4.7), (1290, 390, 4.3),
            (150, 260, 4.5)
        ]
        for idx, (cx, cy, z_dist) in enumerate(positions):
            v, e = shapes[idx % len(shapes)]
            scale = rng.uniform(75.0, 135.0)
            angles = rng.uniform(0, 6.28, 3).astype(np.float32)
            speeds = rng.uniform(-0.012, 0.012, 3).astype(np.float32)
            for k in range(3):
                if abs(speeds[k]) < 0.004:
                    speeds[k] = 0.006 if speeds[k] >= 0 else -0.006
            self.objects.append({
                'verts': v * scale,
                'edges': e,
                'cx': float(cx),
                'cy': float(cy),
                'z_dist': float(z_dist),
                'angles': angles,
                'speeds': speeds,
                'phase': float(rng.uniform(0, 6.28))
            })

    def _build_navy_gradient(self):
        surf = pygame.Surface((self.w, self.h)).convert()
        for y in range(self.h):
            t = y / max(1, self.h - 1)
            glow = math.sin(t * math.pi)
            r = int(4 + 10 * glow)
            g = int(12 + 26 * glow)
            b = int(34 + 56 * glow)
            pygame.draw.line(surf, (r, g, b), (0, y), (self.w, y))

        grid_col = (14, 34, 72)
        sub_col = (9, 23, 52)
        for gx in range(0, self.w, 30):
            col = grid_col if gx % 120 == 0 else sub_col
            pygame.draw.line(surf, col, (gx, 0), (gx, self.h), 1)
        for gy in range(0, self.h, 30):
            col = grid_col if gy % 120 == 0 else sub_col
            pygame.draw.line(surf, col, (0, gy), (self.w, gy), 1)
        return surf

    def render(self, screen, time_sec):
        screen.blit(self.navy_grad, (0, 0))

        scan_y = int((time_sec * 55.0) % self.h)
        pygame.draw.line(screen, (18, 52, 108), (0, scan_y), (self.w, scan_y), 2)

        fov = 420.0
        for obj in self.objects:
            obj['angles'] += obj['speeds']
            ax, ay, az = obj['angles']

            cx, sx = math.cos(ax), math.sin(ax)
            cy, sy = math.cos(ay), math.sin(ay)
            cz, sz = math.cos(az), math.sin(az)

            rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
            ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
            rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
            rot = rz @ ry @ rx

            pts = obj['verts'] @ rot.T
            bob_y = math.sin(time_sec * 1.1 + obj['phase']) * 14.0
            z_cam = pts[:, 2] + obj['z_dist'] * 110.0
            inv_z = fov / np.maximum(60.0, z_cam)

            px = pts[:, 0] * inv_z + obj['cx']
            py = pts[:, 1] * inv_z + obj['cy'] + bob_y
            pz = pts[:, 2]

            px_list = px.tolist()
            py_list = py.tolist()
            pz_list = pz.tolist()

            for i, j in obj['edges']:
                z_avg = 0.5 * (pz_list[i] + pz_list[j])
                if z_avg < -10.0:
                    col = (0, 235, 255)
                    w_line = 2
                elif z_avg < 20.0:
                    col = (55, 175, 225)
                    w_line = 1
                else:
                    col = (105, 125, 155)
                    w_line = 1
                pygame.draw.line(screen, col, (px_list[i], py_list[i]), (px_list[j], py_list[j]), w_line)

            for idx_v in range(len(px_list)):
                if pz_list[idx_v] < -15.0:
                    pygame.draw.circle(screen, (170, 250, 255), (int(px_list[idx_v]), int(py_list[idx_v])), 2)
