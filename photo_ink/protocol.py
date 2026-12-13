"""Reference, inspection overlay, pen execution and Halo message conversion."""

import base64
import hashlib
import io
import json
import os
from pathlib import Path

import cv2
import numpy as np
from pen import execute, final, render, unfence_label
from PIL import Image

__all__ = ["execute", "final", "unfence_label", "render"]
from drawing import PHOTO_GRID_MAJOR, PHOTO_GRID_MINOR, _draw_border_ticks, _draw_grid, _draw_route

OUT = Path(os.environ.get("INK_RUN", "/tmp/photo-ink-keep"))
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
SONNET = "claude-sonnet-5-5"
LIMIT = 4096


def sample_hash(messages, seed):
    return hashlib.sha256(json.dumps([MODEL, messages, seed, LIMIT], sort_keys=True).encode()).hexdigest()


META = {r["key"]: r for r in json.loads(Path(__file__).with_name("sources.json").read_text())}
KEYS = [k for k, r in META.items() if r["split"] == "train"]
TEST = [k for k, r in META.items() if r["split"] == "test"]


def target(key):
    photo = OUT / "photos" / (key + ".jpg")
    mask = photo.with_suffix(".png")
    for path, field in [(photo, "rgb"), (mask, "mask")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != META[key][field]:
            raise ValueError(f"Unexpected pixels for {key}")
    return Image.open(photo).convert("RGB"), cv2.imread(str(mask), 0)


def check_ex(ex, *, recorded=False):
    if ex.ok:
        ink = np.array(render(ex, recorded=recorded))[:, :, 0]

        if cv2.connectedComponents((ink < 220).astype("uint8"), connectivity=8)[0] != 2:
            ex.ok = False
            ex.error = "Disconnected visible ink."
    return ex


SYSTEM = """Draw from the reference in a single flowing black line. Use Python on a square 512 by 512 canvas, origin top left, y increases down. Match the exact placement and pose. Ignore background, shading and fine texture. Connect the outline to the few internal shapes that identify this particular subject. Use graceful, economical curves. Avoid tangles, text and long straight connectors.
Only pen and math are available. No imports. Call pen.start(x,y,w=1.0) once. Every command continues the same path. Use pen.curve_to([(x,y),...],w=None,corner=False), pen.cubic_to((x1,y1),(x2,y2),(x,y),w=None), pen.quad_to((x1,y1),(x,y),w=None), pen.line_to(x,y,w=None), pen.loop_to(cx,cy,r,w=None,clockwise=True,turns=1.0), or pen.weight(w). Width ranges from 0.45 to 2.2. Keep the whole line on canvas.
Preserve bright open areas. Leave highlights and smooth pale surfaces free of scribbles. Start directly with pen.start, no imports or setup. Example of the syntax only: pen.start(82,100); pen.curve_to([(90,122),(140,170)]); pen.cubic_to((155,171),(177,153),(182,145)). Return a complete short script in a single fenced ```python block."""
PRESSURE = (
    "Treat w as pen pressure. Ease into firmer outlines and lighten fine details. "
    "A line or curve glides toward its final w, and leaving w out maintains pressure. "
    "Use subtle changes across whole curves."
)
ASK = "Draw the main subject in this photo. Match its proportions and distinctive features. The grid is spaced every 64 units with half steps."
VIEW = (0.0, 512.0, 0.0, 512.0)


def grid(photo, points=None):
    canvas = cv2.cvtColor(np.array(photo.resize((512, 512))), cv2.COLOR_RGB2BGR)
    _draw_grid(canvas, VIEW, 64, (PHOTO_GRID_MAJOR, PHOTO_GRID_MINOR), 0.23, True)
    _draw_border_ticks(canvas, VIEW, 64)
    if points is not None:
        _draw_route(canvas, np.array(points), VIEW, 3)
    return Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))


def sheet(photo, points, ink, overlay):
    left = grid(photo if overlay else Image.new("RGB", photo.size, "white"), points)
    sheet = Image.new("RGB", (1032, 512), "#d7dce0")
    sheet.paste(left)
    sheet.paste(ink.resize((512, 512)), (520, 0))
    return sheet


def prompt(photo, draft_text=None, draft=None, overlay=True, *, recorded=False):
    # Images and text are held separately so both renderer adapters see the same pixels.
    system = SYSTEM if recorded else SYSTEM + "\n" + PRESSURE
    history = [("system", system, None), ("user", ASK, grid(photo))]
    if draft_text is not None:
        history.append(("assistant", draft_text, None))
        if not draft.ok:
            history.append(
                (
                    "user",
                    f"The script failed: {draft.error}. Return a corrected full script for the original photo.",
                    None,
                )
            )
        else:
            g = draft.geometry
            note = (
                "Left is your path on a 64-unit grid. Green marks the start, magenta the end. Right is the finished ink. "
                f"Bounds {np.rint(g['bbox']).astype(int).tolist()}, retrace {g['retrace_frac']:.0%}. "
                "Compare to the original photo. Briefly critique the largest mismatch of outline, pose or interior landmarks. "
                "Replace your complete script in one fenced python block to improve it, or answer KEEP_DRAWING if already accurate and elegant."
            )
            history.append(("user", note, sheet(photo, draft.pen._points, render(draft, recorded=recorded), overlay)))
    return history


def as_messages(history, *, halo=False):
    out, images = [], []
    for role, text, image in history:
        parts = [{"type": "text", "text": text}]
        if image is not None:
            images.append(image)
            if halo:
                parts.append({"type": "image"})
            else:
                buf = io.BytesIO()
                image.save(buf, format="PNG")
                url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
                parts.append({"type": "image_url", "image_url": {"url": url}})
        out.append({"role": role, "content": parts if halo or image else text})
    return out, images


def group(history, completions, rewards):
    if len(completions) < 2 or len(rewards) != len(completions):
        raise ValueError("Need multiple samples of one identical prompt")
    messages, images = as_messages(history, halo=True)
    return {
        "prompt": messages,
        "images": images,
        "completions": [[{"role": "assistant", "content": c}] for c in completions],
        "rewards": rewards,
    }


def first_valid(samples, *, recorded=False):
    for j, s in sorted(enumerate(samples), key=lambda item: unfence_label(item[1]["text"]) != item[1]["text"]):
        if s["clean"]:
            ex = check_ex(execute(s["text"]), recorded=recorded)
            if ex.ok:
                return j, ex
    return None, None
