"""Generate revisions of frozen held-out Mini drafts. No judge, Tinker or OpenCV required."""

import argparse
import io
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from peft import PeftModel
from pen import execute, final
from score import Target
from transformers import AutoProcessor, Inkling2LoopForConditionalGeneration, set_seed

log_line = partial(print, flush=True)

BASE = "thinkingmachines/Inkling-2-Mini"
REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"


def prepare(proc, row):
    messages = row["prompt"]
    images = iter(row["images"])
    for message in messages:
        for part in message["content"]:
            if part["type"] == "image":
                part["image"] = next(images)
    return proc.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort=0.1,
        return_dict=True,
        return_tensors="pt",
    )


def measure(row, reply):
    first = execute(row["draft"])
    if not first.ok:
        raise RuntimeError(first.error)
    ex, action = final(first, reply)
    if action == "fallback" or not ex.ok:
        return {"action": "invalid", "score": 0.0}
    # No disconnected paths via off-canvas pen travel.
    points = np.asarray(ex.pen._points)
    if np.any((points < 0) | (points > 512)):
        return {"action": "off_canvas", "score": 0.0}
    t = Target.from_archive(io.BytesIO(row["target"]))
    return {"action": action, **t.score(points)}


def decode(proc, ids):
    if not len(ids) or ids[-1] != proc.tokenizer.convert_tokens_to_ids("<|content_model_end_sampling|>"):
        return ""
    raw = proc.decode(ids, skip_special_tokens=False)
    if "<|content_text|>" not in raw:
        return ""
    return raw.rsplit("<|content_text|>", 1)[1].split("<|end_message|>", 1)[0]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="base or the LoRA path or Hub ID")
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--data", default="/tmp/photo-ink-keep/eval.parquet")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, default=Path("/tmp/photo-ink-keep/results"))
    args = parser.parse_args()
    rows = Dataset.from_parquet(args.data)
    proc = AutoProcessor.from_pretrained(args.base, revision=REV)
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        args.base, revision=REV, dtype=torch.bfloat16, device_map={"": "cuda:0"}
    )
    if args.model != "base":
        model = PeftModel.from_pretrained(model, args.model)
    model.eval()
    res = []
    for i, row in enumerate(rows):
        set_seed(args.seed + i)
        inputs = prepare(proc, row).to("cuda:0")
        outputs = model.generate(**inputs, do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=4096)
        ids = outputs[0, inputs["input_ids"].shape[1] :].tolist()
        text = decode(proc, ids)
        item = {"key": row["key"], "seed": args.seed, "reply": text, "tokens": len(ids), **measure(row, text)}
        res.append(item)
    report = {
        "model": args.model,
        "seed": args.seed,
        "mean": float(np.mean([r["score"] for r in res])),
        "examples": res,
    }
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / f"{Path(args.model).name}-{args.seed}.json").write_text(json.dumps(report, indent=2))
    log_line(json.dumps({k: v for k, v in report.items() if k != "examples"}))


if __name__ == "__main__":
    main()
