import numpy as np
from numba import njit, prange

EPS = 1e-7
INSIDE, LEFT, RIGHT, BOTTOM, TOP = 0, 1, 2, 4, 8


@njit(fastmath=True)
def compute_outcode(x, y, xmin, ymin, xmax, ymax):
    code = INSIDE
    if x < xmin - EPS:
        code |= LEFT
    elif x > xmax + EPS:
        code |= RIGHT
    if y < ymin - EPS:
        code |= BOTTOM
    elif y > ymax + EPS:
        code |= TOP
    return code


@njit(fastmath=True)
def clip_segment_sc(x1, y1, x2, y2, xmin, ymin, xmax, ymax):
    if ((x1 < xmin - EPS and x2 < xmin - EPS) or (x1 > xmax + EPS and x2 > xmax + EPS) or
            (y1 < ymin - EPS and y2 < ymin - EPS) or (y1 > ymax + EPS and y2 > ymax + EPS)):
        return False, 0.0, 0.0, 0.0, 0.0

    code1 = compute_outcode(x1, y1, xmin, ymin, xmax, ymax)
    code2 = compute_outcode(x2, y2, xmin, ymin, xmax, ymax)

    if (code1 | code2) == 0:
        return True, x1, y1, x2, y2
    if (code1 & code2) != 0:
        return False, 0.0, 0.0, 0.0, 0.0

    dx = x2 - x1
    dy = y2 - y1
    is_vert = abs(dx) < EPS
    is_horiz = abs(dy) < EPS

    k = 0.0
    b = 0.0
    if not is_vert:
        k = dy / dx
        b = y1 - k * x1

    for _ in range(16):
        if (code1 | code2) == 0:
            return True, x1, y1, x2, y2
        if (code1 & code2) != 0:
            return False, 0.0, 0.0, 0.0, 0.0

        code_out = code1 if code1 != 0 else code2
        x, y = 0.0, 0.0

        if code_out & TOP:
            y = ymax
            x = x1 if is_vert else (ymax - b) / k
        elif code_out & BOTTOM:
            y = ymin
            x = x1 if is_vert else (ymin - b) / k
        elif code_out & RIGHT:
            x = xmax
            y = y1 if is_horiz else k * xmax + b
        elif code_out & LEFT:
            x = xmin
            y = y1 if is_horiz else k * xmin + b

        if code_out == code1:
            x1, y1 = x, y
            code1 = compute_outcode(x1, y1, xmin, ymin, xmax, ymax)
        else:
            x2, y2 = x, y
            code2 = compute_outcode(x2, y2, xmin, ymin, xmax, ymax)

    return False, 0.0, 0.0, 0.0, 0.0


@njit(parallel=True, fastmath=True)
def clip_candidates_batch(seg_data, candidates, cand_count, xmin, ymin, xmax, ymax, out_clipped):
    flags = np.zeros(cand_count, dtype=np.uint8)
    temp = np.empty((cand_count, 4), dtype=np.float32)

    for i in prange(cand_count):
        idx = candidates[i]
        ok, cx1, cy1, cx2, cy2 = clip_segment_sc(
            seg_data[idx, 0], seg_data[idx, 1], seg_data[idx, 2], seg_data[idx, 3],
            xmin, ymin, xmax, ymax
        )
        if ok:
            flags[i] = 1
            temp[i, 0] = cx1
            temp[i, 1] = cy1
            temp[i, 2] = cx2
            temp[i, 3] = cy2

    clipped_count = 0
    for i in range(cand_count):
        if flags[i] == 1:
            out_clipped[clipped_count, 0] = temp[i, 0]
            out_clipped[clipped_count, 1] = temp[i, 1]
            out_clipped[clipped_count, 2] = temp[i, 2]
            out_clipped[clipped_count, 3] = temp[i, 3]
            clipped_count += 1
    return clipped_count


@njit(parallel=True, fastmath=True)
def rasterize_lines_fast(pixels, segs, count, r, g, b):
    w = pixels.shape[0]
    h = pixels.shape[1]
    for i in prange(count):
        x0 = int(segs[i, 0])
        y0 = int(segs[i, 1])
        x1 = int(segs[i, 2])
        y1 = int(segs[i, 3])

        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy

        while True:
            if 0 <= x0 < w and 0 <= y0 < h:
                pixels[x0, y0, 0] = r
                pixels[x0, y0, 1] = g
                pixels[x0, y0, 2] = b
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy
def clip_convex_sh(poly, xmin, ymin, xmax, ymax):
    edges = [('L', xmin), ('R', xmax), ('B', ymin), ('T', ymax)]

    def inside(p, etype, val):
        if etype == 'L':
            return p[0] >= val - EPS
        if etype == 'R':
            return p[0] <= val + EPS
        if etype == 'B':
            return p[1] >= val - EPS
        return p[1] <= val + EPS

    def intersect(p1, p2, etype, val):
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        if etype in ('L', 'R'):
            t = 0.0 if abs(dx) < EPS else (val - p1[0]) / dx
            return (val, p1[1] + t * dy)
        t = 0.0 if abs(dy) < EPS else (val - p1[1]) / dy
        return (p1[0] + t * dx, val)

    output = list(poly)
    for etype, val in edges:
        inp = output
        output = []
        if not inp:
            break
        s = inp[-1]
        for p in inp:
            if inside(p, etype, val):
                if not inside(s, etype, val):
                    output.append(intersect(s, p, etype, val))
                output.append(p)
            elif inside(s, etype, val):
                output.append(intersect(s, p, etype, val))
            s = p
    return output


def _point_in_contours(x, y, contours):
    inside = False
    for contour in contours:
        n = len(contour)
        for i in range(n):
            x1, y1 = contour[i]
            x2, y2 = contour[(i + 1) % n]
            if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-15) + x1):
                inside = not inside
    return inside


def clip_weiler_atherton(contours, xmin, ymin, xmax, ymax):
    if xmin >= xmax - EPS or ymin >= ymax - EPS:
        return []

    clip_poly = [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]

    def in_rect(x, y):
        return xmin - EPS <= x <= xmax + EPS and ymin - EPS <= y <= ymax + EPS

    def seg_inter(a, b, c, d):
        rx, ry = b[0] - a[0], b[1] - a[1]
        sx, sy = d[0] - c[0], d[1] - c[1]
        denom = rx * sy - ry * sx
        if abs(denom) < 1e-11:
            return None
        u = ((c[0] - a[0]) * ry - (c[1] - a[1]) * rx) / denom
        t = ((c[0] - a[0]) * sy - (c[1] - a[1]) * sx) / denom
        if 0.0 < t < 1.0 and 0.0 < u < 1.0:
            return (a[0] + t * rx, a[1] + t * ry, t, u)
        return None

    perturbed_contours = []
    for c_idx, contour in enumerate(contours):
        p_cont = [
            (px + (1.3e-5 * ((i + c_idx) % 5 + 1)), py + (1.7e-5 * ((i + c_idx) % 7 + 1)))
            for i, (px, py) in enumerate(contour)
        ]
        perturbed_contours.append(p_cont)

    clip_nodes = [{'x': p[0], 'y': p[1], 'inter': False, 'vis': False, 'next': None, 'jump': None} for p in clip_poly]
    for i in range(4):
        clip_nodes[i]['next'] = clip_nodes[(i + 1) % 4]

    subj_lists = []
    clip_inserts = [[], [], [], []]
    contour_has_inter = []

    for contour in perturbed_contours:
        s_nodes = []
        n = len(contour)
        c_inter = False
        for i in range(n):
            p1, p2 = contour[i], contour[(i + 1) % n]
            s_nodes.append({'x': p1[0], 'y': p1[1], 'inter': False, 'ent': False, 'vis': False, 'next': None, 'jump': None})
            edge_inters = []
            for j in range(4):
                c1, c2 = clip_poly[j], clip_poly[(j + 1) % 4]
                hit = seg_inter(p1, p2, c1, c2)
                if hit:
                    c_inter = True
                    cross = (c2[0] - c1[0]) * (p2[1] - p1[1]) - (c2[1] - c1[1]) * (p2[0] - p1[0])
                    entering = cross > 0
                    sn = {'x': hit[0], 'y': hit[1], 'inter': True, 'ent': entering, 'vis': False, 'next': None, 'jump': None, 't': hit[2]}
                    cn = {'x': hit[0], 'y': hit[1], 'inter': True, 'ent': entering, 'vis': False, 'next': None, 'jump': sn, 'u': hit[3]}
                    sn['jump'] = cn
                    edge_inters.append(sn)
                    clip_inserts[j].append(cn)
            edge_inters.sort(key=lambda item: item['t'])
            s_nodes.extend(edge_inters)

        for i in range(len(s_nodes)):
            s_nodes[i]['next'] = s_nodes[(i + 1) % len(s_nodes)]
        subj_lists.append(s_nodes)
        contour_has_inter.append(c_inter)

    for j in range(4):
        if not clip_inserts[j]:
            continue
        clip_inserts[j].sort(key=lambda item: item['u'])
        curr = clip_nodes[j]
        nxt_orig = clip_nodes[(j + 1) % 4]
        for ins in clip_inserts[j]:
            curr['next'] = ins
            curr = ins
        curr['next'] = nxt_orig

    res_polys = []

    for s_nodes in subj_lists:
        for start in s_nodes:
            if start['inter'] and start['ent'] and not start['vis']:
                poly = []
                curr = start
                on_subj = True
                for _ in range(1000):
                    curr['vis'] = True
                    if curr['jump']:
                        curr['jump']['vis'] = True
                    poly.append((curr['x'], curr['y']))
                    if curr['inter']:
                        if on_subj and not curr['ent']:
                            curr = curr['jump']['next']
                            on_subj = False
                        elif not on_subj and curr['ent']:
                            curr = curr['jump']['next']
                            on_subj = True
                        else:
                            curr = curr['next']
                    else:
                        curr = curr['next']
                    if curr is start or curr['jump'] is start:
                        break
                if len(poly) >= 3:
                    res_polys.append(poly)

    for idx, contour in enumerate(contours):
        if not contour_has_inter[idx] and contour:
            if in_rect(contour[0][0], contour[0][1]):
                res_polys.append(contour)

    if not res_polys and not any(contour_has_inter):
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        if _point_in_contours(cx, cy, contours):
            res_polys.append(clip_poly)

    return res_polys
