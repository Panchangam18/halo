"""Score both policies through a local Inkling vLLM process on identical fixed revision tasks."""

import argparse
import base64
import concurrent.futures
import io
import json
import statistics
import sys
import urllib.request
from pathlib import Path

from datasets import Dataset
from evaluate import measure

SEEDS = (12121980, 12122080, 12122180)


def messages(row):
    history = row["prompt"]
    photos = iter(row["images"])
    for m in history:
        for part in m["content"]:
            if part["type"] == "image":
                buf = io.BytesIO()
                next(photos).save(buf, format="PNG")
                part.clear()
                part.update(
                    type="image_url",
                    image_url={"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()},
                )
            elif part.get("text") is None:
                raise ValueError("Missing prompt text")
    return history


def generate(job):
    name, seed, index, row = job
    body = {
        "model": name,
        "messages": messages(row),
        "seed": seed + index,
        "max_tokens": 4096,
        "temperature": 1.0,
        "top_p": 1.0,
        "chat_template_kwargs": {"reasoning_effort": "minimal"},
    }
    req = urllib.request.Request(
        "http://127.0.0.1:8000/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=180) as response:
        output = json.load(response)
    choice = output["choices"][0]
    reply = (choice["message"].get("content") or "") if choice["finish_reason"] == "stop" else ""
    result = measure(row, reply)
    return {
        "model": name,
        "seed": seed,
        "photo": row["key"],
        "finish": choice["finish_reason"],
        "tokens": output["usage"]["completion_tokens"],
        "reply": reply,
        **result,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--seed", type=int, action="append", help="Defaults to all three pilot seeds")
    parser.add_argument("--data", default="/tmp/photo-ink-keep/eval.parquet")
    parser.add_argument("--output", type=Path, default=Path("/tmp/photo-ink-keep/paired.jsonl"))
    args = parser.parse_args()
    data = Dataset.from_parquet(args.data)
    selected = args.seed or SEEDS
    rows = []
    jobs = [(m, s, i, data[i]) for s in selected for i in range(len(data)) for m in args.model]
    with args.output.open("x") as f, concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
        for future in concurrent.futures.as_completed([pool.submit(generate, j) for j in jobs]):
            row = future.result()
            f.write(json.dumps(row) + "\n")
            f.flush()
            rows.append(row)
    summary = {}
    for model in args.model:
        scores = [r for r in rows if r["model"] == model]
        summary[model] = {
            "per_seed": [statistics.mean(r["score"] for r in scores if r["seed"] == seed) for seed in selected],
            "mean": statistics.mean(r["score"] for r in scores),
            "valid": sum(r["action"] in ("refined", "keep") for r in scores),
            "total": len(scores),
        }
    sys.stdout.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
