"""Line diagnostics from Continuous Line Art v2."""

import numpy as np


def retrace_fraction(pts: np.ndarray) -> float:
    """Fraction of path samples that revisit a 2u cell first inked at least 16 samples earlier."""
    gx = np.clip((pts[:, 0] / 2.0).astype(np.int32), 0, 127)
    gy = np.clip((pts[:, 1] / 2.0).astype(np.int32), 0, 127)
    first_seen: dict[int, int] = {}
    retrace = 0
    for idx in range(len(pts)):
        cell = int(gy[idx]) * 128 + int(gx[idx])
        prev = first_seen.get(cell)
        if prev is None:
            first_seen[cell] = idx
        elif idx - prev >= 16:
            retrace += 1
    return retrace / max(1, len(pts))


def count_self_crossings(pts: np.ndarray, step_u: float = 2.5, min_gap: int = 4, max_pts: int = 900) -> int:
    """Count proper intersections between non-adjacent pieces of the path.

    The path is resampled every `step_u` (at most `max_pts` samples) so the count reflects knots
    in the drawing rather than how densely the spline happened to be sampled.
    """
    if len(pts) < min_gap + 3:
        return 0
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    total = float(cum[-1])
    if total < step_u * (min_gap + 2):
        return 0
    n_samp = int(min(max_pts, max(4, round(total / step_u) + 1)))
    target_s = np.linspace(0.0, total, n_samp)
    sub = np.stack([np.interp(target_s, cum, pts[:, 0]), np.interp(target_s, cum, pts[:, 1])], axis=1).astype(
        np.float32
    )
    m = len(sub) - 1
    if m < min_gap + 2:
        return 0
    a, b = sub[:-1], sub[1:]
    min_x, max_x = np.minimum(a[:, 0], b[:, 0]), np.maximum(a[:, 0], b[:, 0])
    min_y, max_y = np.minimum(a[:, 1], b[:, 1]), np.maximum(a[:, 1], b[:, 1])
    crossings = 0
    for i in range(0, m - min_gap):
        j0 = i + min_gap
        boxes_overlap = (
            (max_x[i] >= min_x[j0:]) & (min_x[i] <= max_x[j0:]) & (max_y[i] >= min_y[j0:]) & (min_y[i] <= max_y[j0:])
        )
        if not np.any(boxes_overlap):
            continue
        js = np.nonzero(boxes_overlap)[0] + j0
        ax, ay = a[i, 0], a[i, 1]
        bx, by = b[i, 0], b[i, 1]
        cx, cy = a[js, 0], a[js, 1]
        dx, dy = b[js, 0], b[js, 1]
        abx, aby = bx - ax, by - ay
        cdx, cdy = dx - cx, dy - cy
        o1 = abx * (cy - ay) - aby * (cx - ax)
        o2 = abx * (dy - ay) - aby * (dx - ax)
        o3 = cdx * (ay - cy) - cdy * (ax - cx)
        o4 = cdx * (by - cy) - cdy * (bx - cx)
        crossings += int(np.sum(((o1 * o2) < 0.0) & ((o3 * o4) < 0.0)))
    return crossings
