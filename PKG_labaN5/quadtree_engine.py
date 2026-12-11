import numpy as np
from numba import njit


@njit(fastmath=True)
def _build_flat_quadtree_jit(seg_data, width, height, max_depth, capacity):
    n = seg_data.shape[0]
    max_nodes = 40000
    bounds = np.zeros((max_nodes, 4), dtype=np.float32)
    children = np.full((max_nodes, 4), -1, dtype=np.int32)
    counts = np.zeros(max_nodes, dtype=np.int32)

    bounds[0, 0] = 0.0
    bounds[0, 1] = 0.0
    bounds[0, 2] = width
    bounds[0, 3] = height
    num_nodes = 1

    sxmin = np.minimum(seg_data[:, 0], seg_data[:, 2])
    sxmax = np.maximum(seg_data[:, 0], seg_data[:, 2])
    symin = np.minimum(seg_data[:, 1], seg_data[:, 3])
    symax = np.maximum(seg_data[:, 1], seg_data[:, 3])

    level_nodes = np.empty(max_nodes, dtype=np.int32)
    level_nodes[0] = 0
    level_count = 1

    curr_seg_ids = np.arange(n, dtype=np.int32)
    curr_node_ids = np.zeros(n, dtype=np.int32)
    pair_count = n

    leaf_ranges = np.zeros((max_nodes, 2), dtype=np.int32)
    flat_indices = np.empty(n * 8, dtype=np.int32)
    flat_ptr = 0

    for d in range(max_depth + 1):
        for i in range(pair_count):
            counts[curr_node_ids[i]] += 1

        for i in range(level_count):
            nid = level_nodes[i]
            if counts[nid] > capacity and d < max_depth and num_nodes + 4 < max_nodes:
                bx0 = bounds[nid, 0]
                by0 = bounds[nid, 1]
                bx1 = bounds[nid, 2]
                by1 = bounds[nid, 3]
                mx = np.float32(0.5 * (bx0 + bx1))
                my = np.float32(0.5 * (by0 + by1))
                c0 = num_nodes

                bounds[c0, 0] = bx0
                bounds[c0, 1] = by0
                bounds[c0, 2] = mx
                bounds[c0, 3] = my

                bounds[c0 + 1, 0] = mx
                bounds[c0 + 1, 1] = by0
                bounds[c0 + 1, 2] = bx1
                bounds[c0 + 1, 3] = my

                bounds[c0 + 2, 0] = bx0
                bounds[c0 + 2, 1] = my
                bounds[c0 + 2, 2] = mx
                bounds[c0 + 2, 3] = by1

                bounds[c0 + 3, 0] = mx
                bounds[c0 + 3, 1] = my
                bounds[c0 + 3, 2] = bx1
                bounds[c0 + 3, 3] = by1

                children[nid, 0] = c0
                children[nid, 1] = c0 + 1
                children[nid, 2] = c0 + 2
                children[nid, 3] = c0 + 3
                num_nodes += 4

        next_seg_ids = np.empty(pair_count * 4, dtype=np.int32)
        next_node_ids = np.empty(pair_count * 4, dtype=np.int32)
        next_pair_count = 0

        for i in range(level_count):
            nid = level_nodes[i]
            if children[nid, 0] == -1 and counts[nid] > 0:
                leaf_ranges[nid, 0] = flat_ptr
                leaf_ranges[nid, 1] = 0
                flat_ptr += counts[nid]

        for i in range(pair_count):
            nid = curr_node_ids[i]
            sid = curr_seg_ids[i]
            c0 = children[nid, 0]
            if c0 == -1:
                pos = leaf_ranges[nid, 0] + leaf_ranges[nid, 1]
                flat_indices[pos] = sid
                leaf_ranges[nid, 1] += 1
            else:
                x0 = sxmin[sid]
                y0 = symin[sid]
                x1 = sxmax[sid]
                y1 = symax[sid]
                for c in range(4):
                    cid = c0 + c
                    if not (x1 < bounds[cid, 0] or x0 > bounds[cid, 2] or y1 < bounds[cid, 1] or y0 > bounds[cid, 3]):
                        next_seg_ids[next_pair_count] = sid
                        next_node_ids[next_pair_count] = cid
                        next_pair_count += 1

        next_level_count = 0
        for i in range(level_count):
            nid = level_nodes[i]
            c0 = children[nid, 0]
            if c0 != -1:
                for c in range(4):
                    level_nodes[next_level_count] = c0 + c
                    next_level_count += 1

        if next_level_count == 0:
            break

        level_count = next_level_count
        curr_seg_ids = next_seg_ids
        curr_node_ids = next_node_ids
        pair_count = next_pair_count

    return bounds[:num_nodes], children[:num_nodes], leaf_ranges[:num_nodes], flat_indices[:flat_ptr]


class FlatQuadtree:
    def __init__(self, width, height, max_depth=7, capacity=96):
        self.width = float(width)
        self.height = float(height)
        self.max_depth = max_depth
        self.capacity = capacity
        self.bounds_arr = np.empty((0, 4), dtype=np.float32)
        self.children_arr = np.empty((0, 4), dtype=np.int32)
        self.leaf_ranges = np.empty((0, 2), dtype=np.int32)
        self.flat_indices = np.empty(0, dtype=np.int32)

    def build(self, seg_data):
        self.bounds_arr, self.children_arr, self.leaf_ranges, self.flat_indices = _build_flat_quadtree_jit(
            seg_data, self.width, self.height, self.max_depth, self.capacity
        )


@njit(fastmath=True)
def query_flat_quadtree(bounds_arr, children_arr, leaf_ranges, flat_indices, qx0, qy0, qx1, qy1, stamp, visited, out_cands):
    stack = np.empty(256, dtype=np.int32)
    sp = 0
    stack[sp] = 0
    sp += 1
    cand_count = 0

    while sp > 0:
        sp -= 1
        nid = stack[sp]
        if qx1 < bounds_arr[nid, 0] or qx0 > bounds_arr[nid, 2] or qy1 < bounds_arr[nid, 1] or qy0 > bounds_arr[nid, 3]:
            continue

        c0 = children_arr[nid, 0]
        if c0 == -1:
            start = leaf_ranges[nid, 0]
            cnt = leaf_ranges[nid, 1]
            for i in range(start, start + cnt):
                sid = flat_indices[i]
                if visited[sid] != stamp:
                    visited[sid] = stamp
                    out_cands[cand_count] = sid
                    cand_count += 1
        else:
            stack[sp] = c0
            stack[sp + 1] = children_arr[nid, 1]
            stack[sp + 2] = children_arr[nid, 2]
            stack[sp + 3] = children_arr[nid, 3]
            sp += 4

    return cand_count
