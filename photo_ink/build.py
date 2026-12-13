"""Score actual Mini completions. Export one prompt and all its siblings per Halo row."""

import argparse
import concurrent.futures
import hashlib
import json
from functools import partial

from datasets import Dataset, List
from datasets import Image as ImageFeature
from judge import ask, db
from PIL import Image
from protocol import KEYS, OUT, check_ex, execute, final, first_valid, group, prompt, render, target
from score import Target

log_line = partial(print, flush=True)


def read(path):
    return json.loads(path.read_text())


def samples(key, stage):
    return [(f.parent, read(f)) for f in sorted((OUT / key).glob(f"{stage}*/sample.json"))]


def pick(drafts):
    # Prefer a strictly executable reply for the overlay, falling back to a repeated fence label.
    idx, first = first_valid([r for d, r in drafts[:3]])
    if first is None:
        idx, first = first_valid([r for d, r in drafts])
    return idx, first


def score_one(key, partial):
    photo, mask = target(key)
    scorer = Target(photo, mask)
    drafts = samples(key, "draft")
    if len(drafts) < 3:
        if partial:
            return [], []
        raise ValueError(f"incomplete {key}")
    idx, first = pick(drafts)
    groups = []
    records = []
    for stage in ("draft", "edit"):
        if stage == "edit" and first is None:
            continue
        rows = samples(key, stage)
        if not partial and len(rows) < 3:
            raise ValueError(f"incomplete {key}/{stage}")
        history = prompt(photo) if stage == "draft" else prompt(photo, drafts[idx][1]["text"], first)
        texts, rewards = [], []
        for directory, s in rows:
            if not s["clean"]:
                records.append({"key": key, "sample": directory.name, "action": "truncated"})
                continue
            if Image.open(directory / "observation.png").convert("RGB").tobytes() != history[-1][2].tobytes():
                raise ValueError(f"mismatched observation {directory}")
            text = s["text"]
            if stage == "draft":
                ex, action = execute(text), "draft"
            else:
                ex, action = final(first, text)
            if not check_ex(ex).ok and stage == "edit":
                ex, action = first, "fallback"
            rec = {
                "key": key,
                "sample": directory.name,
                "action": action,
                "valid": ex.ok,
                "error": ex.error,
                "seed": s["seed"],
                "tokens": s["out_tokens"],
                "reward": 0.0,
            }
            if ex.ok:
                ink = render(ex)
                ink.save(directory / "ink.png")
                parts = scorer.score(ex.pen._points)
                answer = ask([im.resize((448, 448), Image.Resampling.LANCZOS) for im in (photo, ink)])
                j = sum(answer[k] for k in ("likeness", "details", "craft")) / 300
                reward = (
                    0 if answer["text"] else max(0, 0.7 * parts["score"] + 0.3 * j - 0.15 * (action == "fallback"))
                )
                rec.update(deterministic=parts, sonnet=answer, judge=j, reward=reward)
            (directory / "grade.json").write_text(json.dumps(rec, indent=2))
            records.append(rec)
            texts.append(text)
            rewards.append(rec["reward"])
        if len(set(rewards)) > 1:
            groups.append(group(history, texts, rewards))
        log_line(key, stage, [round(r, 4) for r in rewards], flush=True)
    return groups, records


def build(partial=False):
    groups = []
    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for rows, rs in pool.map(lambda k: score_one(k, partial), KEYS):
            groups.extend(rows)
            records.extend(rs)
    with db() as c:
        count, cost = c.execute("SELECT count(*),sum(cost) FROM calls").fetchone()
    log_line("calls", count, "reserved or charged USD", (cost or 0) / 1e6)
    if partial:
        return
    n = sum(len(g["rewards"]) for g in groups)
    if n < 40 or not any(len(g["images"]) == 2 for g in groups):
        raise ValueError(f"insufficient data {n}")
    ds = Dataset.from_list(groups).cast_column("images", List(ImageFeature()))
    output = OUT / "train.parquet"
    ds.to_parquet(str(output))
    info = {
        "groups": len(groups),
        "candidates": n,
        "overlays": sum(len(g["images"]) == 2 for g in groups),
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "records": records,
    }
    (OUT / "grades.json").write_text(json.dumps(info, indent=2))
    log_line({k: v for k, v in info.items() if k != "records"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    build(parser.parse_args().partial)
