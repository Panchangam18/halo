"""Shared training and keyless evaluation path for the two-turn pen policy."""

import time
from functools import partial

import numpy as np
import torch
from pen import final, render
from PIL import Image, ImageDraw
from scipy.ndimage import label

from halo.data.pipeline.vlm_rows import build_vlm_history
from halo.data.vlm_render import render_vlm_text, run_vlm_processor

log_line = partial(print, flush=True)
COMPACT_SYSTEM = (
    "Draw the main subject as one flowing black line on a 512 by 512 canvas. Origin top left, y increases down. "
    "Capture the entire silhouette and its most distinctive inner feature. Leave bright open areas clean. "
    "Use the existing pen. No imports, setup, labels, comments or pen lifts. Return one fenced python block. "
    "Use only these two commands. Begin once with pen.start(x,y,w=1.0). Continue with "
    "pen.curve_to([(x1,y1),(x2,y2),(x3,y3)],w=1.3). All points including the endpoint go in one list. "
    "Use numeric coordinates from 0 to 512. Pressure w eases smoothly from the preceding width. "
    "Use 0.45 to 2.2, lighter for details. Keep the entire line on the canvas."
)
SHORT = (
    " Use pen.start then at most 5 short pen.curve_to calls, 2 or 3 points each. "
    "Example syntax: pen.curve_to([(92,120),(140,170),(200,160)],w=1.2). Finish the code fence."
)


def checked(ex):
    if ex.ok:
        points = np.asarray(ex.pen._points)
        if not np.isfinite(points).all() or points.min() < 0 or points.max() > 512:
            ex.ok, ex.error = False, "The path left the canvas."
        elif label(np.asarray(render(ex))[:, :, 0] < 220, structure=np.ones((3, 3)))[1] != 1:
            ex.ok, ex.error = False, "Disconnected visible ink."
    return ex


def start(grid, system, ask, *, compact=True):
    return [("system", COMPACT_SYSTEM if compact else system, None), ("user", ask + SHORT if compact else ask, grid)]


def inspection(grid, first):
    # The grid is the input image. Never pass a target edge map or mask to the policy.
    image = grid.copy()
    draw = ImageDraw.Draw(image, "RGBA")
    points = [tuple(map(int, p)) for p in np.rint(np.asarray(first.pen._points) * 511 / 512)]
    draw.line(points, fill=(255, 255, 255, 112), width=5)
    step = max(1, len(points) // 24)
    for i in range(0, len(points) - 1, step):
        t = i / len(points)
        draw.line(points[i : i + step + 1], fill=(int(20 - 10 * t), int(75 + 85 * t), int(190 + 65 * t)), width=3)
    for (x, y), color in [(points[0], (50, 175, 40)), (points[-1], (230, 20, 220))]:
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color, outline="white")
    sheet = Image.new("RGB", (1032, 512), "#d7dce0")
    sheet.paste(image)
    sheet.paste(render(first), (520, 0))
    return sheet


def original_inspection(grid, first):
    """Draw the original route on the already gridded photo without loading any labels."""
    import cv2  # noqa: PLC0415 - keep compact evaluation OpenCV-free
    from drawing import _draw_route  # noqa: PLC0415 - depends on OpenCV

    canvas = cv2.cvtColor(np.asarray(grid), cv2.COLOR_RGB2BGR)
    _draw_route(canvas, np.asarray(first.pen._points), (0.0, 512.0, 0.0, 512.0), 3)
    sheet = Image.new("RGB", (1032, 512), "#d7dce0")
    sheet.paste(Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)))
    sheet.paste(render(first), (520, 0))
    return sheet


def revise(history, reply, first, *, compact=True, original=False, clean_revision=False):
    if first.ok:
        g = first.geometry
        note = (
            "Left is your path on a 64-unit grid. Green marks the start, magenta the end. Right is the finished ink. "
            f"Bounds {np.rint(g['bbox']).astype(int).tolist()}, retrace {g['retrace_frac']:.0%}. "
        )
        if clean_revision:
            note += (
                "Check the overlay for hatching or zigzags across bright areas. "
                "Remove any that don't follow a visible contour. "
            )
        note += (
            "Compare to the original photo. Answer KEEP_DRAWING if there is no clear improvement. "
            "Otherwise fix the largest mismatch in one complete fenced python script." + SHORT
            if compact
            else "Compare to the original photo. Briefly critique the largest mismatch of outline, pose or interior landmarks. "
            "Replace your complete script in one fenced python block to improve it, or answer KEEP_DRAWING if already accurate and elegant."
        )
        image = (original_inspection if original else inspection)(history[1][2], first)
    else:
        note = f"The script failed: {first.error}. Return a corrected full script for the original photo." + (
            SHORT if compact else ""
        )
        image = None
    return [*history, ("assistant", reply, None), ("user", note, image)]


def outcome(first, turns):
    ex, action = final(first, turns[1]["text"])
    if not checked(ex).ok:
        ex, action = (first, "fallback") if first.ok else (ex, "failed")
    truncated = any(not t["complete"] for t in turns)
    return ex, action, truncated


def inputs(proc, history, *, open_response=False):
    messages, images = [], []
    for role, text, image in history:
        parts = [{"type": "text", "text": text}]
        if image is not None:
            parts.append({"type": "image"})
            images.append(image)
        messages.append({"role": role, "content": parts})
    template, _ = build_vlm_history(messages, images)
    text = render_vlm_text(proc, template, reasoning_effort=0.1)
    if not open_response:
        text += "<|message_model|><|content_text|>"
    return text, images


def visible_reply(tok, tokens):
    """Return only the visible text of complete Inkling assistant messages."""
    model, thinking, text, end, stop = (
        tok.convert_tokens_to_ids(f"<|{name}|>")
        for name in ("message_model", "content_thinking", "content_text", "end_message", "content_model_end_sampling")
    )
    parts = []
    i = 0
    while i < len(tokens) - 1:
        if tokens[i] != model or tokens[i + 1] not in (thinking, text):
            return ""
        try:
            j = tokens.index(end, i + 2)
        except ValueError:
            return ""
        if tokens[i + 1] == text:
            parts.append(tok.decode(tokens[i + 2 : j], skip_special_tokens=True))
        i = j + 1
    return "\n".join(parts) if tokens[i:] == [stop] else ""


def pen_prefix(history, cfg):
    # Only drafts and repairs require a new drawing. An inspection may return KEEP_DRAWING.
    if getattr(cfg, "prefill_start", False) and (len(history) == 2 or history[-1][2] is None):
        return "```python\npen.start("
    return ""


@torch.no_grad()
def sample(model, proc, histories, cfg):
    model.eval()
    start = time.monotonic()
    open_response = getattr(cfg, "open_response", False)
    if open_response and getattr(cfg, "prefill_start", False):
        raise ValueError("An open response cannot prefill a pen command")
    texts, images = zip(*(inputs(proc, h, open_response=open_response) for h in histories), strict=True)
    prefills = [pen_prefix(h, cfg) for h in histories]
    texts = [text + prefill for text, prefill in zip(texts, prefills, strict=True)]
    batch = run_vlm_processor(proc, list(texts), list(images), padding=True)
    width = batch["input_ids"].size(1)
    if width > cfg.max_prompt_length or not batch["attention_mask"][:, -1].all():
        raise ValueError("Require untruncated left-padded vision prompts")
    tok = proc.tokenizer
    stop = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
    log_line("Sampling", len(histories), "width", width, "fields", list(batch))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = model.generate(
            **{k: v.cuda() for k, v in batch.items()},
            use_cache=True,
            max_new_tokens=cfg.max_completion_length,
            do_sample=True,
            top_k=0,
            top_p=1.0,
            temperature=1.0,
            eos_token_id=stop,
            pad_token_id=tok.pad_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )
    suffix = result.sequences[:, width:]
    logps = torch.stack(
        [v.float().log_softmax(-1).gather(1, suffix[:, i : i + 1]).squeeze(1) for i, v in enumerate(result.scores)],
        dim=1,
    ).cpu()
    rows = []
    for i, tokens in enumerate(suffix.tolist()):
        complete = stop in tokens
        if complete:
            tokens = tokens[: tokens.index(stop) + 1]
        prefix = batch["input_ids"][i][batch["attention_mask"][i].bool()].tolist()
        rows.append(
            {
                "prompt_text": texts[i],
                "images": images[i],
                "prompt_input_ids": prefix,
                "completion_input_ids": tokens,
                "old_logps": logps[i, : len(tokens)].tolist(),
                "prefill": prefills[i],
                "text": visible_reply(tok, tokens)
                if open_response
                else prefills[i] + tok.decode(tokens, skip_special_tokens=True),
                "complete": complete,
            }
        )
    log_line(
        "Sample lengths",
        [len(r["completion_input_ids"]) for r in rows],
        "seconds",
        round(time.monotonic() - start, 2),
    )
    return rows
