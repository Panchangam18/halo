"""Shared parsing for training and the keyless review."""

import re

from continuous_line_art_rl import dsl


def unfence_label(text):
    # Some replies repeat the markdown language identifier on the first line of the block.
    return re.sub(r"(`{3}python[ \t]*\n)python[ \t]*\n", r"\1", text)


def execute(text):
    code = dsl.extract_python_code(unfence_label(text))
    return (
        dsl.execute_single_line_code(code)
        if code
        else dsl.ExecutionResult(ok=False, code="", error="No ```python ... ``` code block found.")
    )


def render(ex, *, recorded=False):
    renderer = dsl.render_recorded_png if recorded else dsl.render_png
    return renderer(ex.pen, size=512, supersample=2)


def final(first, text):
    code = dsl.extract_python_code(unfence_label(text), fenced_only=True)
    if code is None and re.search(r"\bKEEP_DRAWING\b", text, re.IGNORECASE) and first.ok:
        return first, "keep"
    second = (
        dsl.execute_single_line_code(code) if code else dsl.ExecutionResult(ok=False, code="", error="Missing edit")
    )
    if second.ok:
        return second, "refined"
    if first.ok:
        return first, "fallback"
    return second, "failed"
