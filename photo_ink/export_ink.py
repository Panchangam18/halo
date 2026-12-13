"""Render successful held-out replies using the same pen as the live inspection sheet."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from continuous_line_art_rl import dsl, pressure
from datasets import Dataset
from pen import execute, final


def export(replies, data, model, destination, size):
    drafts = {row["key"]: execute(row["draft"]) for row in Dataset.from_parquet(str(data))}
    destination.mkdir(exist_ok=True, parents=True)
    records = []
    for line in replies.read_text().splitlines():
        r = json.loads(line)
        if r["model"] != model or r["action"] not in ("keep", "refined"):
            continue
        key = r["photo"]
        if not re.fullmatch(r"[\w-]+", key):
            raise ValueError("Unexpected photo key")
        ex, action = final(drafts[key], r["reply"])
        if not ex.ok or action != r["action"]:
            raise ValueError(f"Could not replay {key}")
        points, radii = pressure.profile(ex.pen)
        if np.any((points < 0) | (points > dsl.CANVAS_SIZE)):
            raise ValueError("Off-canvas path")
        name = f"{key}-{int(r['seed'])}"
        dsl.render_png(ex.pen, size=size).save(destination / (name + ".png"))
        (destination / (name + ".svg")).write_text(dsl.render_svg(ex.pen, size=size))
        # This is untrusted model output for the pen sandbox, never a Python entrypoint.
        (destination / (name + ".txt")).write_text(ex.code)
        records.append(
            {
                "name": name,
                "model": model,
                "action": action,
                "score": r["score"],
                "weight_range": [float(min(ex.pen._weights)), float(max(ex.pen._weights))],
                "width_at_512_px": [float(2 * radii.min()), float(2 * radii.max())],
            }
        )
    (destination / "drawings.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replies", type=Path, default=Path("/tmp/photo-ink-keep/paired.jsonl"))
    parser.add_argument("--data", type=Path, default=Path("/tmp/photo-ink-keep/eval.parquet"))
    parser.add_argument("--model", default="step30")
    parser.add_argument("--destination", type=Path, default=Path("/tmp/photo-ink-keep/drawings"))
    parser.add_argument("--size", type=int, default=1024)
    args = parser.parse_args()
    export(args.replies, args.data, args.model, args.destination, args.size)
