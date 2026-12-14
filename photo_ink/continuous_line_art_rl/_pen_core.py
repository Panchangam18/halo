"""Pure-Python SingleLinePen & AST validator (zero numpy/cv2/PIL imports).

Kept dependency-free so the isolated sandbox subprocess starts in ~15ms using <30MB
virtual memory, allowing strict RLIMIT_AS/RLIMIT_CPU enforcement on Linux containers.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Iterable
from typing import Any

CANVAS_SIZE = 512.0
MIN_WEIGHT = 0.45
MAX_WEIGHT = 2.20
MAX_COMMANDS = 400
MAX_SAMPLED_POINTS = 14_000
MIN_COORD_ALLOW = -16.0
MAX_COORD_ALLOW = 528.0

SAFE_MATH_NAMES = frozenset(
    {
        "pi",
        "tau",
        "e",
        "sin",
        "cos",
        "tan",
        "atan2",
        "hypot",
        "sqrt",
        "fabs",
        "floor",
        "ceil",
        "radians",
        "degrees",
        "exp",
        "log",
    }
)


class SingleLineViolation(ValueError):
    """Raised when generated code breaks the single-line or safety contract."""


def _validate_point(pt: Any, label: str = "point") -> tuple[float, float]:
    if not isinstance(pt, (tuple, list)) or len(pt) != 2:
        raise SingleLineViolation(f"{label} must be a 2-tuple/list (x, y), got {type(pt).__name__}")
    x, y = float(pt[0]), float(pt[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        raise SingleLineViolation(f"{label} contains NaN or Inf")
    if x < MIN_COORD_ALLOW or x > MAX_COORD_ALLOW or y < MIN_COORD_ALLOW or y > MAX_COORD_ALLOW:
        raise SingleLineViolation(f"{label} coordinate ({x:.1f}, {y:.1f}) outside allowed canvas bounds [0..512]")
    return (x, y)


def _clamp_weight(w: float) -> float:
    wf = float(w)
    if not math.isfinite(wf):
        raise SingleLineViolation("weight must be finite")
    return max(MIN_WEIGHT, min(MAX_WEIGHT, wf))


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _turn_angle_deg(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
) -> float:
    v1x, v1y = b[0] - a[0], b[1] - a[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-5 or n2 < 1e-5:
        return 0.0
    cos_ang = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
    return math.degrees(math.acos(cos_ang))


def _catmull_rom_segment(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    n_steps: int,
    alpha: float = 0.5,
) -> list[tuple[float, float]]:
    """Pure-Python Centripetal Catmull-Rom spline from p1 to p2."""

    def _tj(ti: float, pi: tuple[float, float], pj: tuple[float, float]) -> float:
        return ti + max(_dist(pi, pj), 1e-4) ** alpha

    t0 = 0.0
    t1 = _tj(t0, p0, p1)
    t2 = _tj(t1, p1, p2)
    t3 = _tj(t2, p2, p3)
    steps = max(2, n_steps)

    def _lerp(
        a: tuple[float, float],
        b: tuple[float, float],
        ta: float,
        tb: float,
        t: float,
    ) -> tuple[float, float]:
        denom = max(tb - ta, 1e-6)
        wa = (tb - t) / denom
        wb = (t - ta) / denom
        return (wa * a[0] + wb * b[0], wa * a[1] + wb * b[1])

    out: list[tuple[float, float]] = []
    for k in range(steps):
        frac = k / (steps - 1)
        t = t1 + frac * (t2 - t1)
        a1 = _lerp(p0, p1, t0, t1, t)
        a2 = _lerp(p1, p2, t1, t2, t)
        a3 = _lerp(p2, p3, t2, t3, t)
        b1 = _lerp(a1, a2, t0, t2, t)
        b2 = _lerp(a2, a3, t1, t3, t)
        out.append(_lerp(b1, b2, t1, t2, t))
    return out


class SingleLinePen:
    """Continuous-line drawing API injected into sandboxed Python code."""

    def __init__(self, width: float = CANVAS_SIZE, height: float = CANVAS_SIZE) -> None:
        self.width = float(width)
        self.height = float(height)
        self._started = False
        self._weight = 1.0
        self._points: list[tuple[float, float]] = []
        self._weights: list[float] = []
        self._command_count = 0

    @classmethod
    def from_samples(
        cls,
        points: list[list[float]] | list[tuple[float, float]],
        weights: list[float],
        n_commands: int = 0,
    ) -> SingleLinePen:
        pen = cls()
        pen._started = bool(points)
        pen._points = [(float(p[0]), float(p[1])) for p in points]
        pen._weights = [float(w) for w in weights]
        pen._weight = pen._weights[-1] if pen._weights else 1.0
        pen._command_count = int(n_commands)
        return pen

    @property
    def x(self) -> float:
        self._require_started()
        return self._points[-1][0]

    @property
    def y(self) -> float:
        self._require_started()
        return self._points[-1][1]

    @property
    def pos(self) -> tuple[float, float]:
        self._require_started()
        return self._points[-1]

    def _require_started(self) -> None:
        if not self._started:
            raise SingleLineViolation("Must call pen.start(x, y) before drawing")

    def _bump_command(self) -> None:
        self._command_count += 1
        if self._command_count > MAX_COMMANDS:
            raise SingleLineViolation(f"Exceeded max command limit ({MAX_COMMANDS})")

    def _append_samples(self, pts: list[tuple[float, float]], w_start: float, w_end: float) -> None:
        if len(pts) < 2:
            return
        n_new = len(pts) - 1
        if len(self._points) + n_new > MAX_SAMPLED_POINTS:
            raise SingleLineViolation(f"Exceeded max sampled path points ({MAX_SAMPLED_POINTS})")
        denom = max(1, len(pts) - 1)
        for idx in range(1, len(pts)):
            frac = idx / denom
            self._points.append((float(pts[idx][0]), float(pts[idx][1])))
            self._weights.append(float(w_start + frac * (w_end - w_start)))

    def weight(self, w: float) -> SingleLinePen:
        self._bump_command()
        self._weight = _clamp_weight(w)
        return self

    def start(self, x: float, y: float, w: float = 1.0) -> SingleLinePen:
        self._bump_command()
        if self._started:
            raise SingleLineViolation("pen.start() can only be called ONCE — continuous line art never lifts the pen")
        px, py = _validate_point((x, y), "start")
        self._weight = _clamp_weight(w)
        self._started = True
        self._points.append((px, py))
        self._weights.append(self._weight)
        return self

    def line_to(
        self,
        x: float,
        y: float,
        w: float | None = None,
        corner: bool = False,
    ) -> SingleLinePen:
        del corner
        self._bump_command()
        self._require_started()
        p1 = _validate_point((x, y), "line_to")
        w0 = self._weight
        w1 = _clamp_weight(w) if w is not None else w0
        p0 = self._points[-1]
        d = _dist(p0, p1)
        if d < 1e-4:
            self._weight = w1
            return self
        n_steps = max(2, min(400, int(math.ceil(d / 2.0)) + 1))
        pts = [
            (
                p0[0] + (k / (n_steps - 1)) * (p1[0] - p0[0]),
                p0[1] + (k / (n_steps - 1)) * (p1[1] - p0[1]),
            )
            for k in range(n_steps)
        ]
        self._append_samples(pts, w0, w1)
        self._weight = w1
        return self

    def quad_to(
        self,
        ctrl: tuple[float, float],
        end: tuple[float, float],
        w: float | None = None,
        corner: bool = False,
    ) -> SingleLinePen:
        del corner
        self._bump_command()
        self._require_started()
        c = _validate_point(ctrl, "ctrl")
        e = _validate_point(end, "end")
        p0 = self._points[-1]
        w0 = self._weight
        w1 = _clamp_weight(w) if w is not None else w0
        approx_len = _dist(p0, c) + _dist(c, e)
        n_steps = max(4, min(400, int(math.ceil(approx_len / 2.0)) + 1))
        pts = []
        for k in range(n_steps):
            t = k / (n_steps - 1)
            u = 1.0 - t
            pts.append(
                (
                    u * u * p0[0] + 2.0 * u * t * c[0] + t * t * e[0],
                    u * u * p0[1] + 2.0 * u * t * c[1] + t * t * e[1],
                )
            )
        self._append_samples(pts, w0, w1)
        self._weight = w1
        return self

    def cubic_to(
        self,
        c1: tuple[float, float],
        c2: tuple[float, float],
        end: tuple[float, float],
        w: float | None = None,
        corner: bool = False,
    ) -> SingleLinePen:
        del corner
        self._bump_command()
        self._require_started()
        p0 = self._points[-1]
        p1 = _validate_point(c1, "c1")
        p2 = _validate_point(c2, "c2")
        p3 = _validate_point(end, "end")
        w0 = self._weight
        w1 = _clamp_weight(w) if w is not None else w0
        approx_len = _dist(p0, p1) + _dist(p1, p2) + _dist(p2, p3)
        n_steps = max(6, min(500, int(math.ceil(approx_len / 2.0)) + 1))
        pts = []
        for k in range(n_steps):
            t = k / (n_steps - 1)
            u = 1.0 - t
            u2, u3 = u * u, u * u * u
            t2, t3 = t * t, t * t * t
            pts.append(
                (
                    u3 * p0[0] + 3.0 * u2 * t * p1[0] + 3.0 * u * t2 * p2[0] + t3 * p3[0],
                    u3 * p0[1] + 3.0 * u2 * t * p1[1] + 3.0 * u * t2 * p2[1] + t3 * p3[1],
                )
            )
        self._append_samples(pts, w0, w1)
        self._weight = w1
        return self

    def curve_to(
        self,
        pts: Iterable[tuple[float, float]],
        endpoint: tuple[float, float] | list | float | None = None,
        corner: bool = False,
        *,
        w: float | None = None,
    ) -> SingleLinePen:
        self._bump_command()
        self._require_started()
        raw = [_validate_point(p, f"pts[{i}]") for i, p in enumerate(pts)]
        # Accept a final waypoint separately, with pressure still specified by w.
        # A numeric second argument retains the original positional width API.
        if isinstance(endpoint, (list, tuple)):
            point = endpoint[0] if len(endpoint) == 1 else endpoint
            raw.append(_validate_point(point, "endpoint"))
        elif endpoint is not None:
            if w is not None:
                raise SingleLineViolation("Specify width once with w=...")
            w = endpoint
        if not raw:
            raise SingleLineViolation("curve_to requires at least 1 waypoint")
        if len(raw) > 64:
            raise SingleLineViolation("curve_to accepts at most 64 waypoints per call")

        w0 = self._weight
        w1 = _clamp_weight(w) if w is not None else w0

        seq: list[tuple[float, float]] = [self._points[-1]]
        for pt in raw:
            if _dist(pt, seq[-1]) > 1e-3:
                seq.append(pt)
        if len(seq) < 2:
            self._weight = w1
            return self
        if len(seq) == 2:
            return self.line_to(seq[1][0], seq[1][1], w=w1, corner=corner)

        chains: list[list[tuple[float, float]]] = [[seq[0], seq[1]]]
        for i in range(2, len(seq)):
            ang = _turn_angle_deg(seq[i - 2], seq[i - 1], seq[i])
            if ang >= 105.0 or (corner and i == 2):
                chains.append([seq[i - 1], seq[i]])
            else:
                chains[-1].append(seq[i])

        sampled_parts: list[tuple[float, float]] = []
        for ci, chain in enumerate(chains):
            if len(chain) == 2:
                d = _dist(chain[0], chain[1])
                n_steps = max(2, min(200, int(math.ceil(d / 2.0)) + 1))
                seg_pts = [
                    (
                        chain[0][0] + (k / (n_steps - 1)) * (chain[1][0] - chain[0][0]),
                        chain[0][1] + (k / (n_steps - 1)) * (chain[1][1] - chain[0][1]),
                    )
                    for k in range(n_steps)
                ]
                sampled_parts.extend(seg_pts if (ci == 0 and not sampled_parts) else seg_pts[1:])
                continue

            p_start = (2.0 * chain[0][0] - chain[1][0], 2.0 * chain[0][1] - chain[1][1])
            p_end = (2.0 * chain[-1][0] - chain[-2][0], 2.0 * chain[-1][1] - chain[-2][1])
            ext = [p_start, *chain, p_end]
            for j in range(len(chain) - 1):
                p0, p1, p2, p3 = ext[j], ext[j + 1], ext[j + 2], ext[j + 3]
                d = _dist(p1, p2)
                n_steps = max(3, min(200, int(math.ceil(d / 2.0)) + 1))
                seg_pts = _catmull_rom_segment(p0, p1, p2, p3, n_steps=n_steps)
                if sampled_parts:
                    sampled_parts.extend(seg_pts[1:])
                else:
                    sampled_parts.extend(seg_pts)

        self._append_samples(sampled_parts, w0, w1)
        self._weight = w1
        return self

    def loop_to(
        self,
        cx: float,
        cy: float,
        r: float,
        w: float | None = None,
        clockwise: bool = True,
        turns: float = 1.0,
    ) -> SingleLinePen:
        self._bump_command()
        self._require_started()
        cx, cy = _validate_point((cx, cy), "loop center")
        rf = float(r)
        if not math.isfinite(rf) or rf <= 0.5 or rf > 120.0:
            raise SingleLineViolation("loop_to radius r must be in (0.5, 120]")
        tf = float(turns)
        if not math.isfinite(tf) or tf <= 0.1 or tf > 2.5:
            raise SingleLineViolation("loop_to turns must be in (0.1, 2.5]")

        w0 = self._weight
        w1 = _clamp_weight(w) if w is not None else w0
        cur = self._points[-1]
        vx, vy = cur[0] - cx, cur[1] - cy
        d = math.hypot(vx, vy)
        entry_angle = math.atan2(vy, vx) if d > 1e-3 else -math.pi / 2.0
        entry_pt = (cx + math.cos(entry_angle) * rf, cy + math.sin(entry_angle) * rf)

        if _dist(entry_pt, cur) > 1.0:
            self.line_to(entry_pt[0], entry_pt[1], w=w1)

        direction = 1.0 if clockwise else -1.0
        n_steps = max(12, min(180, int(math.ceil(2.0 * math.pi * rf * tf / 2.0)) + 1))
        pts = []
        for k in range(n_steps):
            ang = entry_angle + direction * (k / (n_steps - 1)) * 2.0 * math.pi * tf
            pts.append((cx + rf * math.cos(ang), cy + rf * math.sin(ang)))
        self._append_samples(pts, w1, w1)
        self._weight = w1
        return self


_FORBIDDEN_NODES = (
    ast.AsyncFunctionDef,
    ast.AsyncFor,
    ast.AsyncWith,
    ast.With,
    ast.While,
    ast.Global,
    ast.Nonlocal,
    ast.Delete,
    ast.Try,
    ast.Raise,
    ast.ClassDef,
    ast.Lambda,
    ast.Yield,
    ast.YieldFrom,
    ast.Await,
)

_FORBIDDEN_NAMES = {
    "__import__",
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "type",
    "object",
    "breakpoint",
    "memoryview",
    "format",
    "__builtins__",
}

_FORBIDDEN_ATTRS = {"format", "format_map"}


def validate_ast(code: str) -> ast.Module:
    """Validate AST and rewrite harmless `import math` / `from math import ...` cleanly."""
    if len(code) > 40_000:
        raise SingleLineViolation("Code exceeds 40,000 character limit")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise SingleLineViolation(f"SyntaxError at line {exc.lineno}: {exc.msg}") from exc

    # Allow harmless `import math` and `from math import <safe_name>` by rewriting to safe binds
    class _MathImportRewriter(ast.NodeTransformer):
        def visit_Import(self, node: ast.Import) -> ast.AST:
            for alias in node.names:
                if alias.name != "math":
                    raise SingleLineViolation(f"Disallowed import: {alias.name}")
            stmts: list[ast.stmt] = []
            for alias in node.names:
                if alias.asname and alias.asname != "math":
                    stmts.append(
                        ast.Assign(
                            targets=[ast.Name(id=alias.asname, ctx=ast.Store())],
                            value=ast.Name(id="math", ctx=ast.Load()),
                        )
                    )
            return stmts if stmts else ast.Pass()

        def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.AST:
            if node.level != 0 or node.module != "math":
                raise SingleLineViolation(f"Disallowed import from: {node.module}")
            stmts: list[ast.stmt] = []
            for alias in node.names:
                if alias.name == "*":
                    for nm in sorted(SAFE_MATH_NAMES):
                        stmts.append(
                            ast.Assign(
                                targets=[ast.Name(id=nm, ctx=ast.Store())],
                                value=ast.Attribute(
                                    value=ast.Name(id="math", ctx=ast.Load()),
                                    attr=nm,
                                    ctx=ast.Load(),
                                ),
                            )
                        )
                elif alias.name in SAFE_MATH_NAMES:
                    target_name = alias.asname or alias.name
                    stmts.append(
                        ast.Assign(
                            targets=[ast.Name(id=target_name, ctx=ast.Store())],
                            value=ast.Attribute(
                                value=ast.Name(id="math", ctx=ast.Load()),
                                attr=alias.name,
                                ctx=ast.Load(),
                            ),
                        )
                    )
                else:
                    raise SingleLineViolation(f"Disallowed math symbol: {alias.name}")
            return stmts if stmts else ast.Pass()

    tree = _MathImportRewriter().visit(tree)
    ast.fix_missing_locations(tree)

    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_NODES):
            raise SingleLineViolation(f"Disallowed Python construct: {type(node).__name__}")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in _FORBIDDEN_ATTRS:
                raise SingleLineViolation(f"Disallowed attribute access: {node.attr}")
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                raise SingleLineViolation(f"Mutating attributes is disallowed: {node.attr}")
        if isinstance(node, ast.Name) and (node.id in _FORBIDDEN_NAMES or node.id.startswith("__")):
            raise SingleLineViolation(f"Disallowed identifier: {node.id}")
    return tree
