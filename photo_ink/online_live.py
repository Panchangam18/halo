"""Two-turn photo episodes. Only the live collector uses a judge or OpenCV."""

import json
import os
from functools import partial

from judge import ask
from pen_prompt import ASK, SYSTEM
from photo_turns import checked, outcome, revise, sample, start
from PIL import Image
from protocol import KEYS, execute, grid, prompt, render, target
from score import Target

log_line = partial(print, flush=True)


def grade(scorer, photo, first, turns, directory, *, cached_only=False):
    ex, action, truncated = outcome(first, turns)
    record = {"action": action, "valid": ex.ok, "truncated": truncated, "reward": 0.0, "error": ex.error}
    if ex.ok:
        ink = render(ex)
        ink.save(directory / "final.png")
        parts = scorer.score(ex.pen._points)
        record["deterministic"] = parts
        if not truncated:
            answer = ask(
                [im.resize((448, 448), Image.Resampling.LANCZOS) for im in (photo, ink)], cached_only=cached_only
            )
            judge = sum(answer[k] for k in ("likeness", "details", "craft")) / 300
            reward = (
                0 if answer["text"] else max(0, 0.7 * parts["score"] + 0.3 * judge - 0.15 * (action == "fallback"))
            )
            record.update(sonnet=answer, judge=judge, reward=reward)
    return record


def save_turn(row, directory, name):
    names = []
    for i, image in enumerate(row["images"]):
        filename = f"{name}-{i}.png"
        image.save(directory / filename)
        names.append(filename)
    (directory / f"{name}.json").write_text(json.dumps({**row, "images": names}, allow_nan=False))


def collect(model, proc, cfg, key, folder, n):
    if key not in KEYS:
        raise ValueError("Training split only")
    photo, mask = target(key)
    scorer = Target(photo, mask)
    dirs = [folder / f"try-{i}" for i in range(n)]
    compact = getattr(cfg, "compact", os.environ.get("PHOTO_COMPACT") == "1")
    original = getattr(cfg, "open_response", False)
    history = start(grid(photo), SYSTEM, ASK, compact=compact) if compact or original else prompt(photo)
    drafts = sample(model, proc, [history] * n, cfg)
    firsts = []
    for directory, draft in zip(dirs, drafts, strict=True):
        directory.mkdir()
        save_turn(draft, directory, "draft")
        first = checked(execute(draft["text"]))
        firsts.append(first)
        if first.ok:
            render(first).save(directory / "initial.png")
    log_line("Drafts valid", [f.ok for f in firsts])
    observations = [
        revise(
            history,
            d["text"],
            f,
            compact=compact,
            original=original,
            clean_revision=getattr(cfg, "clean_revision", False),
        )
        if compact or original
        else prompt(photo, d["text"], f)
        for d, f in zip(drafts, firsts, strict=True)
    ]
    edits = sample(model, proc, observations, cfg)
    episodes = []
    for directory, first, draft, edit in zip(dirs, firsts, drafts, edits, strict=True):
        save_turn(edit, directory, "edit")
        record = grade(scorer, photo, first, [draft, edit], directory)
        (directory / "grade.json").write_text(json.dumps(record, indent=2, allow_nan=False))
        log_line(directory.name, record["action"], record["truncated"], round(record["reward"], 4))
        episodes.append((record["reward"], [draft, edit]))
    return episodes
