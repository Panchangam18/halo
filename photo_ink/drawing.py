"""Photo grid and path from Continuous Line Art v2."""

import math

import cv2
import numpy as np

BGR = tuple[int, int, int]

FONT = cv2.FONT_HERSHEY_SIMPLEX
PANEL_HEADER_PX = 22
PANEL_GAP_PX = 4
PANEL_BG = 244
TITLE_COLOR: BGR = (25, 30, 38)
TICK_COLOR: BGR = (70, 76, 86)
PEN_COLOR: BGR = (220, 20, 230)  # magenta pen tip, referred to by name in the system prompts
START_COLOR: BGR = (40, 175, 50)
FOVEA_BOX_COLOR: BGR = (45, 195, 65)
# Photo grids: teal major / slate minor lines blended over the photo, readable on dark and light images.
PHOTO_GRID_MAJOR: BGR = (135, 95, 25)
PHOTO_GRID_MINOR: BGR = (165, 145, 115)


# Prompt grids: pale lines on white paper.
def _to_px(u: float, u_min: float, u_max: float, extent_px: int) -> int:
    return int(round((u - u_min) * ((extent_px - 1) / max(u_max - u_min, 1e-5))))


def _grid_values(lo: float, hi: float, step: float) -> list[float]:
    vals = []
    v = math.ceil(lo / step) * step
    while v <= hi + 1e-4:
        vals.append(v)
        v += step
    return vals


def _draw_grid(
    img: np.ndarray,
    view: tuple[float, float, float, float],
    major_step: float,
    colors: tuple[BGR, BGR],
    alpha: float | None,
    skip_edge_lines: bool,
) -> None:
    """Major and half-step minor grid lines over the view `(u_min, u_max, v_min, v_max)`.

    With `alpha`, lines are drawn on a copy and blended in so the photo stays visible.
    """
    u_min, u_max, v_min, v_max = view
    H, W = img.shape[:2]
    layer = img.copy() if alpha is not None else img
    for vertical, lo, hi, extent in ((True, u_min, u_max, W), (False, v_min, v_max, H)):
        for val in _grid_values(lo, hi, major_step / 2.0):
            px = _to_px(val, lo, hi, extent)
            if skip_edge_lines and not (1 <= px <= extent - 2):
                continue
            is_major = abs((val / major_step) - round(val / major_step)) < 1e-3
            color = colors[0] if is_major else colors[1]
            if vertical:
                cv2.line(layer, (px, 0), (px, H - 1), color, 1)
            else:
                cv2.line(layer, (0, px), (W - 1, px), color, 1)
    if alpha is not None:
        cv2.addWeighted(layer, alpha, img, 1.0 - alpha, 0, dst=img)


def _draw_border_ticks(
    img: np.ndarray, view: tuple[float, float, float, float], step_u: float, tick_len: int = 5
) -> None:
    """Small coordinate ticks and labels on all four borders."""
    u_min, u_max, v_min, v_max = view
    H, W = img.shape[:2]
    fs = 0.29

    def label(text: str, org: tuple[int, int]) -> None:
        cv2.putText(img, text, org, FONT, fs, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, text, org, FONT, fs, TICK_COLOR, 1, cv2.LINE_AA)

    def to_px(val: float, lo: float, hi: float, extent: int) -> int:
        # Divides before scaling, unlike `_to_px`; kept so labels land on the same pixels as in training.
        return int(round((val - lo) / max(hi - lo, 1e-5) * (extent - 1)))

    for u in _grid_values(u_min, u_max, step_u):
        x = to_px(u, u_min, u_max, W)
        if 12 <= x <= W - 18:
            cv2.line(img, (x, 0), (x, tick_len), TICK_COLOR, 1)
            cv2.line(img, (x, H - 1 - tick_len), (x, H - 1), TICK_COLOR, 1)
            label(f"{int(round(u))}", (x - 7, 13))
            label(f"{int(round(u))}", (x - 7, H - 5))
    for v in _grid_values(v_min, v_max, step_u):
        y = to_px(v, v_min, v_max, H)
        if 18 <= y <= H - 14:
            cv2.line(img, (0, y), (tick_len, y), TICK_COLOR, 1)
            cv2.line(img, (W - 1 - tick_len, y), (W - 1, y), TICK_COLOR, 1)
            label(f"{int(round(v))}", (3, y + 3))
            label(f"{int(round(v))}", (W - 22, y + 3))


def _draw_route(img: np.ndarray, pts: np.ndarray, view: tuple[float, float, float, float], thickness: int) -> None:
    """The path so far, navy at the start to bright blue at the pen, with a green start dot and magenta pen crosshair."""
    if len(pts) == 0:
        return
    u_min, u_max, v_min, v_max = view
    H, W = img.shape[:2]
    px = np.round((pts[:, 0] - u_min) * ((W - 1) / max(u_max - u_min, 1e-5))).astype(np.int32)
    py = np.round((pts[:, 1] - v_min) * ((H - 1) / max(v_max - v_min, 1e-5))).astype(np.int32)

    n = len(pts)
    if n >= 2:
        # A faint white halo keeps the thin route visible on dark photos.
        halo = img.copy()
        cv2.polylines(
            halo,
            [np.stack([px, py], axis=1).reshape(-1, 1, 2)],
            False,
            (255, 255, 255),
            thickness=thickness + 2,
            lineType=cv2.LINE_AA,
        )
        cv2.addWeighted(halo, 0.42, img, 0.58, 0, dst=img)
        chunk = max(1, n // 24)
        for i in range(0, n - 1, chunk):
            j = min(n, i + chunk + 1)
            t = i / max(1, n - 1)
            color = (int(190 + 65 * t), int(75 + 85 * t), int(20 - 10 * t))
            cv2.polylines(
                img,
                [np.stack([px[i:j], py[i:j]], axis=1).reshape(-1, 1, 2)],
                False,
                color,
                thickness=thickness,
                lineType=cv2.LINE_AA,
            )

    x0, y0 = int(px[0]), int(py[0])
    if 0 <= x0 < W and 0 <= y0 < H:
        cv2.circle(img, (x0, y0), 3, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (x0, y0), 2, START_COLOR, -1, cv2.LINE_AA)
    xe, ye = int(px[-1]), int(py[-1])
    if 0 <= xe < W and 0 <= ye < H:
        cv2.line(img, (xe - 7, ye), (xe + 7, ye), (255, 255, 255), 2, cv2.LINE_AA)
        cv2.line(img, (xe, ye - 7), (xe, ye + 7), (255, 255, 255), 2, cv2.LINE_AA)
        cv2.line(img, (xe - 6, ye), (xe + 6, ye), PEN_COLOR, 1, cv2.LINE_AA)
        cv2.line(img, (xe, ye - 6), (xe, ye + 6), PEN_COLOR, 1, cv2.LINE_AA)
        cv2.circle(img, (xe, ye), 3, PEN_COLOR, -1, cv2.LINE_AA)
