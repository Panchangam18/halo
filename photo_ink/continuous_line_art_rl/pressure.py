"""Continuous, round-nib ink. The centerline and model's commands are never edited."""

import math

import numpy as np
from PIL import Image

from ._pen_core import CANVAS_SIZE, MAX_WEIGHT, MIN_WEIGHT, SingleLinePen

# Measure pressure response in canvas units, independent of export size or curve sampling density.
_SIGMA = 6.0
_STEP = 0.5
_OFFSETS = np.arange(-4 * _SIGMA, 4 * _SIGMA + _STEP, _STEP)
_FILTER = np.exp(-0.5 * (_OFFSETS / _SIGMA) ** 2)
_FILTER /= _FILTER.sum()


def profile(pen: SingleLinePen, base_px: float = 3.2) -> tuple[np.ndarray, np.ndarray]:
    """Return centers and smoothly varying radii in 512-unit canvas coordinates."""
    points = np.asarray(pen._points, dtype=float).reshape(-1, 2)
    radii = np.clip(pen._weights, MIN_WEIGHT, MAX_WEIGHT) * (0.5 * base_px)
    if len(points) < 2:
        return points, radii
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    # At a stationary pressure change use the last command. Never lift the nib.
    keep = np.r_[np.diff(distance) > 1e-7, True]
    points, radii, distance = points[keep], radii[keep], distance[keep]
    if len(points) < 2 or np.ptp(radii) == 0:
        return points, radii

    # Extend endpoint pressures beyond the stroke so caps don't taper towards zero.
    grid = np.arange(0, distance[-1] + _STEP, _STEP)
    raw = np.interp(grid, distance, radii)
    smooth = np.convolve(np.pad(raw, len(_FILTER) // 2, mode="edge"), _FILTER, mode="valid")
    return points, np.interp(distance, grid, smooth)


def _sweeps(points, radii):
    """Each segment is the union of disks between its endpoints. Both formats use the same tangent."""
    for start, end, r0, r1 in zip(points, points[1:], radii, radii[1:], strict=False):
        delta = end - start
        length = math.hypot(*delta)
        slope = (r1 - r0) / length
        if abs(slope) >= 1:  # A custom oversized nib can completely enclose the smaller disk.
            start = end if slope > 0 else start
            end = start.copy()
            r0 = r1 = max(r0, r1)
            length, slope, delta = 0, 0, np.array([1.0, 0.0])
        yield start, end, r0, r1, length, delta / (length or 1), slope, math.sqrt(1 - slope * slope)


def raster(pen: SingleLinePen, size: int, supersample: int, base_px: float) -> Image.Image:
    """Antialias a union of fractional-width strokes, without darkening overlaps at joins."""
    points, radii = profile(pen, base_px)
    n = size * supersample
    scale = n / CANVAS_SIZE
    ink = np.zeros((n, n), dtype=np.float32)
    for p, q, a, b, length, (tx, ty), slope, normal in _sweeps(points * scale, radii * scale):
        margin = max(a, b) + 1
        x0, y0 = np.maximum(0, np.floor(np.minimum(p, q) - margin).astype(int))
        x1, y1 = np.minimum(n, np.ceil(np.maximum(p, q) + margin).astype(int))
        if x0 >= x1 or y0 >= y1:
            continue
        x = np.arange(x0, x1) + 0.5 - p[0]
        y = np.arange(y0, y1)[:, None] + 0.5 - p[1]
        along, side = x * tx + y * ty, np.abs(y * tx - x * ty)
        # The closest point on a tapered envelope is offset toward its wider end.
        u = np.clip(along + side * (slope / normal), 0, length)
        coverage = 0.5 + a + slope * u - np.hypot(along - u, side)
        region = ink[y0:y1, x0:x1]
        np.maximum(region, np.minimum(coverage, 1), out=region)
    if supersample > 1:
        ink = ink.reshape(size, supersample, size, supersample).mean(axis=(1, 3))
    return Image.fromarray(np.rint(255 - 237 * ink).astype(np.uint8)).convert("RGB")


def vector(pen: SingleLinePen, size: int, base_px: float) -> str:
    """Fill all sweeps together so the viewer never antialiases seams between subpaths."""

    def xy(point):
        return f"{point[0]:.4f} {point[1]:.4f}"

    paths = []
    for p, q, a, b, _, tangent, slope, normal in _sweeps(*profile(pen, base_px)):
        offset = normal * np.array([-tangent[1], tangent[0]])
        top, bottom = -slope * tangent - offset, -slope * tangent + offset
        paths.append(
            f"M{xy(p + a * top)} L{xy(q + b * top)} A{b:.4f} {b:.4f} 0 {int(slope > 0)} 1 {xy(q + b * bottom)} "
            f"L{xy(p + a * bottom)} A{a:.4f} {a:.4f} 0 {int(slope < 0)} 1 {xy(p + a * top)} Z"
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {CANVAS_SIZE} {CANVAS_SIZE}" '
        f'width="{size}" height="{size}">\n<rect width="100%" height="100%" fill="white"/>\n'
        f'<path fill="#121212" fill-rule="nonzero" d="{" ".join(paths)}"/>\n</svg>\n'
    )
