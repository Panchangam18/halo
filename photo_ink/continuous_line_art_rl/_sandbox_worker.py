"""Isolated child process worker for executing untrusted SingleLinePen code.

Zero numpy/cv2/PIL imports -> ~15ms startup and <30MB virtual memory, so RLIMIT_AS=512MB
and RLIMIT_CPU=3 work reliably on Linux containers while still blocking memory/CPU bombs.
"""

from __future__ import annotations

import json
import math
import os
import sys
from types import SimpleNamespace
from typing import Any

from continuous_line_art_rl._pen_core import (
    SingleLinePen,
    SingleLineViolation,
    validate_ast,
)

MAX_RANGE_ITEMS = 100_000


def _bounded_range(*args: int) -> range:
    r = range(*args)
    if len(r) > MAX_RANGE_ITEMS:
        raise SingleLineViolation(f"range() length {len(r)} exceeds maximum allowed ({MAX_RANGE_ITEMS})")
    return r


def _make_safe_builtins() -> dict[str, Any]:
    return {
        "range": _bounded_range,
        "len": len,
        "min": min,
        "max": max,
        "abs": abs,
        "round": round,
        "int": int,
        "float": float,
        "bool": bool,
        "sum": sum,
        "enumerate": enumerate,
        "zip": zip,
        "list": list,
        "tuple": tuple,
        "dict": dict,
        "sorted": sorted,
        "reversed": reversed,
        "pow": pow,
        "True": True,
        "False": False,
        "None": None,
    }


def _make_safe_math() -> SimpleNamespace:
    return SimpleNamespace(
        pi=math.pi,
        tau=math.tau,
        e=math.e,
        sin=math.sin,
        cos=math.cos,
        tan=math.tan,
        atan2=math.atan2,
        hypot=math.hypot,
        sqrt=math.sqrt,
        fabs=math.fabs,
        floor=math.floor,
        ceil=math.ceil,
        radians=math.radians,
        degrees=math.degrees,
        exp=math.exp,
        log=math.log,
    )


def _apply_resource_limits(cpu_seconds: int = 3, mem_mb: int = 512) -> None:
    try:
        import resource  # noqa: PLC0415 - optional platform limits

        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        if sys.platform.startswith("linux"):
            mem_bytes = int(mem_mb) * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    except Exception:
        pass


def main() -> None:
    _apply_resource_limits(
        cpu_seconds=int(os.environ.get("SANDBOX_CPU_LIMIT", "3")),
        mem_mb=int(os.environ.get("SANDBOX_MEM_MB", "512")),
    )
    code = sys.stdin.read()
    try:
        tree = validate_ast(code)
        pen = SingleLinePen()
        ns: dict[str, Any] = {
            "__builtins__": _make_safe_builtins(),
            "pen": pen,
            "math": _make_safe_math(),
        }
        compiled = compile(tree, filename="<single_line_sketch>", mode="exec")
        exec(compiled, ns, ns)
        out = {
            "ok": True,
            "points": [[round(x, 3), round(y, 3)] for x, y in pen._points],
            "weights": [round(w, 4) for w in pen._weights],
            "n_commands": int(pen._command_count),
        }
    except Exception as exc:
        out = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    sys.stdout.write(json.dumps(out))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
