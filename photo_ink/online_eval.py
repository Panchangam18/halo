"""Evaluate fresh draft and revision pairs without judge, serving stack or a model API."""

import argparse
import io
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import yaml
from peft import PeftModel
from pen import execute
from pen_prompt import ASK, PRESSURE, SYSTEM
from photo_turns import checked, outcome, revise, sample, start
from PIL import Image
from score import Target
from transformers import AutoProcessor, Inkling2LoopForConditionalGeneration, set_seed

log_line = partial(print, flush=True)
HERE = Path(__file__).parent


def load_tasks(path):
    # The previous revision benchmark also stored a model reply and its observation.
    # Select only the held-out grid and precomputed scoring features.
    rows = pq.read_table(path, columns=["key", "images", "target"]).to_pylist()
    keys = {r["key"] for r in json.loads((HERE / "sources.json").read_text()) if r["split"] == "test"}
    if len(rows) != len(keys) or {r["key"] for r in rows} != keys:
        raise ValueError("Expected each held-out object exactly once")
    return [
        (
            r["key"],
            Image.open(io.BytesIO(r["images"][0]["bytes"])).convert("RGB"),
            Target.from_archive(io.BytesIO(r["target"])),
        )
        for r in rows
    ]


def evaluate(model, proc, cfg, tasks, *, compact=False):
    original = getattr(cfg, "open_response", False)
    if original and compact:
        raise ValueError("The original harness cannot use the compact preset")
    system = SYSTEM if original else SYSTEM + "\n" + PRESSURE
    histories = [start(grid, system, ASK, compact=compact) for _, grid, _ in tasks]
    drafts = sample(model, proc, histories, cfg)
    firsts = [checked(execute(r["text"])) for r in drafts]
    edits = sample(
        model,
        proc,
        [
            revise(
                h,
                d["text"],
                f,
                compact=compact,
                original=original,
                clean_revision=getattr(cfg, "clean_revision", False),
            )
            for h, d, f in zip(histories, drafts, firsts, strict=True)
        ],
        cfg,
    )
    rows = []
    for (key, _, target), first, draft, edit in zip(tasks, firsts, drafts, edits, strict=True):
        ex, action, truncated = outcome(first, [draft, edit])
        # Count invalid edits and timeouts as zero, without credit for a silent fallback.
        valid = ex.ok and not truncated and action != "fallback"
        initial = target.score(first.pen._points)["score"] if first.ok and draft["complete"] else 0.0
        score = target.score(ex.pen._points)["score"] if valid else 0.0
        rows.append(
            {
                "key": key,
                "draft": draft["text"],
                "edit": edit["text"],
                "action": action,
                "valid": valid,
                "truncated": truncated,
                "draft_score": initial,
                "score": score,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="base or the adapter directory or public Hub ID")
    parser.add_argument("--base", help="local pinned snapshot, otherwise use the model from the recipe")
    parser.add_argument("--recipe", type=Path, help="training YAML, defaults to the recipe beside eval.parquet")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    native = args.data.parent / "native.yaml"
    recipe = args.recipe or (native if native.is_file() else HERE / "online.yaml")
    cfg = SimpleNamespace(**yaml.safe_load(recipe.read_text()))
    if args.compact:
        cfg.max_completion_length = 384
    tasks = load_tasks(args.data)
    base = args.base or cfg.model_name_or_path
    proc = AutoProcessor.from_pretrained(base, revision=cfg.model_revision, token=False)
    proc.tokenizer.pad_token = cfg.pad_token
    proc.tokenizer.padding_side = "left"
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        base, revision=cfg.model_revision, dtype="bfloat16", device_map={"": "cuda:0"}, token=False
    )
    if args.model != "base":
        model = PeftModel.from_pretrained(model, args.model, token=False)
    set_seed(args.seed)
    rows = evaluate(model, proc, cfg, tasks, compact=args.compact or getattr(cfg, "compact", False))
    report = {
        "model": args.model,
        "seed": args.seed,
        "mean": float(np.mean([r["score"] for r in rows])),
        "mean_draft": float(np.mean([r["draft_score"] for r in rows])),
    }
    log_line(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({**report, "examples": rows}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
