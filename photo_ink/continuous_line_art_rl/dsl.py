"""Sandboxed Single-Line Continuous Ink DSL, Renderer, and Geometry Guardrails.

Execution runs inside an isolated pure-Python child subprocess (`_sandbox_worker.py`)
with stripped environment variables (zero access to OPENAI_API_KEY or Trajectory secrets),
CPU/memory limits, bounded range(), and hard wall-clock timeout.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import cv2
except ImportError:
    cv2 = None  # Only needed when rendering, never for evaluating the path.
import numpy as np
from PIL import Image

from continuous_line_art_rl._pen_core import (
    CANVAS_SIZE,
    MAX_COMMANDS,
    MAX_SAMPLED_POINTS,
    MAX_WEIGHT,
    MIN_WEIGHT,
    SingleLinePen,
    SingleLineViolation,
    validate_ast,
)

__all__ = [
    "CANVAS_SIZE",
    "ExecutionResult",
    "MAX_COMMANDS",
    "MAX_SAMPLED_POINTS",
    "MAX_WEIGHT",
    "MIN_WEIGHT",
    "SingleLinePen",
    "SingleLineViolation",
    "analyze_geometry",
    "execute_single_line_code",
    "extract_python_code",
    "render_inspection_sheet",
    "render_png",
    "render_svg",
    "validate_ast",
]

_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n([\s\S]*?)```", re.IGNORECASE)


def extract_python_code(text: str, fenced_only: bool = False) -> str | None:
    """Extract the last fenced Python block (or raw code containing pen.start when allowed)."""
    if not text or not text.strip():
        return None
    matches = _FENCE_RE.findall(text)
    if matches:
        for blk in reversed(matches):
            if "pen." in blk:
                return blk.strip()
        return matches[-1].strip()
    if not fenced_only and "pen.start" in text:
        return text.strip()
    return None


@dataclass
class ExecutionResult:
    ok: bool
    code: str
    pen: SingleLinePen | None = None
    error: str | None = None
    geometry: dict[str, Any] = field(default_factory=dict)


def _child_env() -> dict[str, str]:
    """Minimal stripped environment for the sandbox child — zero API keys or secrets."""
    src_root = str(Path(__file__).resolve().parents[1])
    existing_pp = os.environ.get("PYTHONPATH", "")
    pp = f"{src_root}:{existing_pp}" if existing_pp else src_root
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "PYTHONPATH": pp,
        "PYTHONDONTWRITEBYTECODE": "1",
        "SANDBOX_CPU_LIMIT": "3",
        "SANDBOX_MEM_MB": "512",
    }
    if "HOME" in os.environ:
        env["HOME"] = "/tmp"
    return env


def execute_single_line_code(code: str, timeout_seconds: float = 3.5) -> ExecutionResult:
    """Safely execute a SingleLinePen script inside a short-lived isolated child process."""
    try:
        validate_ast(code)
    except SingleLineViolation as exc:
        return ExecutionResult(ok=False, code=code, error=str(exc))

    try:
        proc = subprocess.run(
            [sys.executable, "-m", "continuous_line_art_rl._sandbox_worker"],
            input=code,
            capture_output=True,
            text=True,
            timeout=float(timeout_seconds),
            env=_child_env(),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return ExecutionResult(
            ok=False,
            code=code,
            error=f"TimeoutError: Sketch execution exceeded {timeout_seconds:.1f}s limit.",
        )
    except Exception as exc:
        return ExecutionResult(ok=False, code=code, error=f"SandboxLaunchError: {type(exc).__name__}")

    if proc.returncode != 0 and not proc.stdout.strip():
        return ExecutionResult(
            ok=False,
            code=code,
            error=f"SandboxExitError: Sketch process terminated (code {proc.returncode}; possible memory/CPU limit).",
        )

    try:
        payload = json.loads(proc.stdout)
    except Exception:
        return ExecutionResult(
            ok=False,
            code=code,
            error=f"SandboxProtocolError: Invalid worker output (code {proc.returncode}).",
        )

    if not payload.get("ok"):
        return ExecutionResult(ok=False, code=code, error=str(payload.get("error") or "Execution failed"))

    pts_list = payload.get("points") or []
    ws_list = payload.get("weights") or []
    if len(pts_list) < 3 or len(pts_list) != len(ws_list):
        return ExecutionResult(
            ok=False,
            code=code,
            error="Sketch produced fewer than 3 points — call pen.start() and draw curves.",
        )

    pen = SingleLinePen.from_samples(pts_list, ws_list, n_commands=int(payload.get("n_commands", 0)))
    geom = analyze_geometry(pen)
    if geom["visible_length_px"] < 120.0:
        return ExecutionResult(
            ok=False,
            code=code,
            pen=pen,
            error=f"Visible continuous line too short ({geom['visible_length_px']:.1f}px < 120px minimum).",
            geometry=geom,
        )
    if geom["off_canvas_splits"] > 0:
        return ExecutionResult(
            ok=False,
            code=code,
            pen=pen,
            error="Continuous line exited the [0..512] canvas and re-entered (disconnected visible strokes).",
            geometry=geom,
        )

    return ExecutionResult(ok=True, code=code, pen=pen, geometry=geom)


def _pen_arrays(pen: SingleLinePen) -> tuple[np.ndarray, np.ndarray]:
    if not pen._points:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return (
        np.asarray(pen._points, dtype=np.float32),
        np.asarray(pen._weights, dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# Rendering: Pure PNG, 2-Panel Inspection Sheet, and Editable SVG
# ---------------------------------------------------------------------------


def render_png(
    pen: SingleLinePen,
    size: int = 512,
    supersample: int = 2,
    base_px: float = 3.2,
) -> Image.Image:
    """Render the continuous line as crisp supersampled black ink on pure white paper."""
    pts, ws = _pen_arrays(pen)
    hi = int(size * supersample)
    canvas = np.full((hi, hi), 255, dtype=np.uint8)
    if len(pts) >= 2:
        scale = (hi - 1) / CANVAS_SIZE
        px = np.round(pts * scale).astype(np.int32)
        for i in range(len(px) - 1):
            w_seg = 0.5 * (float(ws[i]) + float(ws[i + 1]))
            thick = max(1, int(round(base_px * supersample * w_seg)))
            cv2.line(
                canvas,
                (int(px[i, 0]), int(px[i, 1])),
                (int(px[i + 1, 0]), int(px[i + 1, 1])),
                18,
                thickness=thick,
                lineType=cv2.LINE_AA,
            )
    if supersample > 1:
        canvas = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    rgb = np.stack([canvas, canvas, canvas], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def render_inspection_sheet(pen: SingleLinePen, panel_size: int = 384) -> Image.Image:
    """Render 2-panel feedback image for Inkling's visual self-critique turn."""
    S = int(panel_size)
    pts, _ = _pen_arrays(pen)
    scale = (S - 1) / CANVAS_SIZE

    p1 = np.full((S, S, 3), 255, dtype=np.uint8)
    for g in range(32, 512, 32):
        pos = int(round(g * scale))
        is_major = g % 64 == 0
        col = (210, 218, 232) if is_major else (238, 241, 246)
        cv2.line(p1, (pos, 0), (pos, S - 1), col, 1)
        cv2.line(p1, (0, pos), (S - 1, pos), col, 1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    for g in range(64, 512, 64):
        pos = int(round(g * scale))
        cv2.putText(p1, str(g), (max(2, pos - 10), 11), font, 0.30, (90, 100, 118), 1, cv2.LINE_AA)
        cv2.putText(p1, str(g), (2, min(S - 3, pos + 4)), font, 0.30, (90, 100, 118), 1, cv2.LINE_AA)

    if len(pts) >= 2:
        px = np.round(pts * scale).astype(np.int32)
        n = len(px) - 1
        for i in range(n):
            frac = i / max(1, n - 1)
            b = int(round(205 - 35 * frac))
            g_col = int(round(170 * (1.0 - frac) + 30 * frac))
            r = int(round(20 * (1.0 - frac) + 180 * frac))
            cv2.line(
                p1,
                (int(px[i, 0]), int(px[i, 1])),
                (int(px[i + 1, 0]), int(px[i + 1, 1])),
                (b, g_col, r),
                thickness=2,
                lineType=cv2.LINE_AA,
            )
        cv2.circle(p1, (int(px[0, 0]), int(px[0, 1])), 5, (40, 185, 65), -1, cv2.LINE_AA)
        cv2.circle(p1, (int(px[-1, 0]), int(px[-1, 1])), 5, (190, 30, 220), -1, cv2.LINE_AA)

    pure = np.array(render_png(pen, size=S, supersample=2, base_px=2.8))
    p2 = cv2.cvtColor(pure, cv2.COLOR_RGB2BGR)

    hdr = 24
    gap = 6
    out = np.full((S + hdr, 2 * S + gap, 3), 242, dtype=np.uint8)
    out[hdr:, 0:S] = p1
    out[hdr:, S + gap : 2 * S + gap] = p2
    cv2.putText(
        out,
        "1. GRID [0..512] (GREEN=START, MAGENTA=END)",
        (8, 16),
        font,
        0.37,
        (28, 32, 40),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        "2. PURE CONTINUOUS-LINE ART (JUDGE VIEW)",
        (S + gap + 8, 16),
        font,
        0.37,
        (28, 32, 40),
        1,
        cv2.LINE_AA,
    )
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), mode="RGB")


def render_svg(pen: SingleLinePen, size: int = 512) -> str:
    """Export an editable SVG preserving the full centerline and variable-width runs."""
    pts, ws = _pen_arrays(pen)
    if len(pts) < 2:
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}"></svg>'
    scale = size / CANVAS_SIZE
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" width="{size}" height="{size}">',
        '  <rect width="100%" height="100%" fill="#ffffff"/>',
        '  <g fill="none" stroke="#141418" stroke-linecap="round" stroke-linejoin="round">',
    ]
    run_start = 0
    cur_w = round(float(ws[0]) * 3.0 * scale / 0.25) * 0.25
    for i in range(1, len(pts)):
        w_q = round(float(ws[i]) * 3.0 * scale / 0.25) * 0.25
        is_last = i == len(pts) - 1
        if w_q != cur_w or is_last:
            segs = [f"M {pts[run_start, 0] * scale:.2f} {pts[run_start, 1] * scale:.2f}"]
            for j in range(run_start + 1, i + 1):
                segs.append(f"L {pts[j, 0] * scale:.2f} {pts[j, 1] * scale:.2f}")
            lines.append(f'    <path d="{" ".join(segs)}" stroke-width="{max(0.75, cur_w):.2f}"/>')
            run_start = i
            cur_w = w_q
    lines.append("  </g>")
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Uniform Arc-Length Resampling & Deterministic Physics Guardrails
# ---------------------------------------------------------------------------


def _resample_uniform(pts: np.ndarray, step_px: float = 2.0) -> np.ndarray:
    if len(pts) < 2:
        return pts
    diffs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total < 1e-4:
        return pts[:1]
    n_samples = max(2, min(10_000, int(math.ceil(total / step_px)) + 1))
    target_s = np.linspace(0.0, total, n_samples)
    rx = np.interp(target_s, cum, pts[:, 0])
    ry = np.interp(target_s, cum, pts[:, 1])
    return np.stack([rx, ry], axis=1).astype(np.float32)


def analyze_geometry(pen: SingleLinePen) -> dict[str, Any]:
    """Compute uniform arc-length deterministic continuous-line geometry & anti-cheat metrics."""
    pts, ws = _pen_arrays(pen)
    if len(pts) < 3:
        return {
            "length_px": 0.0,
            "visible_length_px": 0.0,
            "off_canvas_splits": 0,
            "bbox": [0.0, 0.0, 0.0, 0.0],
            "max_span": 0.0,
            "oob_frac": 1.0,
            "framing": 0.0,
            "retrace_frac": 0.0,
            "overdraw_pen": 0.0,
            "len_pen": 1.0,
            "oob_pen": 1.0,
            "guardrails_score": 0.0,
            "n_points": len(pts),
            "n_commands": pen._command_count,
        }

    u_pts = _resample_uniform(pts, step_px=2.0)
    diffs = np.diff(u_pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    length_px = float(seg_lens.sum())

    in_canvas = (
        (u_pts[:, 0] >= 0.0) & (u_pts[:, 0] <= CANVAS_SIZE) & (u_pts[:, 1] >= 0.0) & (u_pts[:, 1] <= CANVAS_SIZE)
    )
    mid_in = in_canvas[:-1] & in_canvas[1:]
    visible_length_px = float(seg_lens[mid_in].sum())

    seen_in = False
    left_after_in = False
    off_canvas_splits = 0
    for flag in in_canvas:
        if flag:
            if left_after_in:
                off_canvas_splits += 1
                left_after_in = False
            seen_in = True
        else:
            if seen_in:
                left_after_in = True

    vis_pts = u_pts[in_canvas] if np.any(in_canvas) else u_pts
    x0, y0 = float(vis_pts[:, 0].min()), float(vis_pts[:, 1].min())
    x1, y1 = float(vis_pts[:, 0].max()), float(vis_pts[:, 1].max())
    span_x, span_y = x1 - x0, y1 - y0
    max_span = max(span_x, span_y)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    in_margin = (
        (u_pts[:, 0] >= 12.0)
        & (u_pts[:, 0] <= CANVAS_SIZE - 12.0)
        & (u_pts[:, 1] >= 12.0)
        & (u_pts[:, 1] <= CANVAS_SIZE - 12.0)
    )
    oob_frac = float(1.0 - in_margin.mean())
    oob_pen = float(np.clip((oob_frac - 0.01) / 0.12, 0.0, 1.0))

    cent_err = math.hypot(cx - 256.0, cy - 256.0)
    cent_ok = max(0.0, 1.0 - max(0.0, cent_err - 24.0) / 140.0)
    span_lo = float(np.clip((max_span - 110.0) / 130.0, 0.0, 1.0))
    span_hi = float(np.clip((504.0 - max_span) / 48.0, 0.35, 1.0))
    aspect_ratio = min(span_x, span_y) / max(max_span, 1.0)
    aspect_ok = float(np.clip((aspect_ratio - 0.18) / 0.27, 0.0, 1.0))
    framing = 0.45 * cent_ok + 0.40 * (span_lo * span_hi) + 0.15 * aspect_ok

    gx = np.clip((u_pts[:, 0] / 4.0).astype(np.int32), 0, 127)
    gy = np.clip((u_pts[:, 1] / 4.0).astype(np.int32), 0, 127)
    first_seen: dict[int, int] = {}
    retrace = 0
    for idx in range(len(u_pts)):
        key = int(gy[idx]) * 128 + int(gx[idx])
        prev = first_seen.get(key)
        if prev is None:
            first_seen[key] = idx
        elif idx - prev >= 20:
            retrace += 1
    retrace_frac = retrace / max(1, len(u_pts))
    overdraw_pen = float(np.clip((retrace_frac - 0.14) / 0.28, 0.0, 1.0))

    short_pen = float(np.clip((520.0 - visible_length_px) / 360.0, 0.0, 1.0))
    long_pen = float(np.clip((visible_length_px - 3200.0) / 1600.0, 0.0, 1.0))
    len_pen = max(short_pen, long_pen)

    guardrails_score = float(
        np.clip(
            0.55 * framing + 0.45 * (1.0 - len_pen) - 0.40 * overdraw_pen - 0.35 * oob_pen,
            0.0,
            1.0,
        )
    )

    return {
        "length_px": round(length_px, 1),
        "visible_length_px": round(visible_length_px, 1),
        "off_canvas_splits": int(off_canvas_splits),
        "bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
        "max_span": round(max_span, 1),
        "oob_frac": round(oob_frac, 4),
        "framing": round(framing, 4),
        "retrace_frac": round(retrace_frac, 4),
        "overdraw_pen": round(overdraw_pen, 4),
        "len_pen": round(len_pen, 4),
        "oob_pen": round(oob_pen, 4),
        "guardrails_score": round(guardrails_score, 4),
        "mean_weight": round(float(ws.mean()), 3),
        "n_points": int(len(pts)),
        "n_commands": int(pen._command_count),
    }
