"""Group sampled Mini responses with the explicitly scored option of keeping each draft."""

import argparse
import concurrent.futures
import hashlib
import json
from functools import partial

from datasets import Dataset, List
from datasets import Image as ImageFeature
from judge import ask, db
from PIL import Image
from protocol import (
    KEYS,
    OUT,
    as_messages,
    check_ex,
    execute,
    final,
    first_valid,
    group,
    prompt,
    render,
    sample_hash,
    target,
)
from score import Target

log_line = partial(print, flush=True)


def read(path):
    return json.loads(path.read_text())


def samples(key, stage):
    return [(f.parent, read(f)) for f in sorted((OUT / key).glob(f"{stage}*/sample.json"))]


def pick(drafts, *, recorded=False):
    # Prefer a strictly executable reply for the overlay, falling back to a repeated fence label.
    idx, first = first_valid([r for d, r in drafts[:3]], recorded=recorded)
    if first is None:
        idx, first = first_valid([r for d, r in drafts], recorded=recorded)
    return idx, first


def add_keep(texts, rewards, draft):
    """Offer the unmodified drawing with exactly its cached label, even for a single finished edit."""
    if not draft["valid"] or draft["action"] != "draft":
        raise ValueError("A keep requires a valid starting draft")
    if "KEEP_DRAWING" in texts:
        if rewards[texts.index("KEEP_DRAWING")] != draft["reward"]:
            raise ValueError("Sampled keep has inconsistent reward")
        return None
    texts.append("KEEP_DRAWING")
    rewards.append(draft["reward"])
    return {
        "key": draft["key"],
        "sample": "keep",
        "source": draft["sample"],
        "action": "keep",
        "origin": "explicit",
        "valid": True,
        "reward": draft["reward"],
        "deterministic": draft["deterministic"],
        "judge": draft["judge"],
        "sonnet": draft["sonnet"],
    }


def score_one(key, partial, cached_only, recorded):
    photo, mask = target(key)
    scorer = Target(photo, mask)
    drafts = samples(key, "draft")
    if len(drafts) < 3:
        if partial:
            return [], []
        raise ValueError(f"incomplete {key}")
    idx, first = pick(drafts, recorded=recorded)
    groups = []
    records = []
    for stage in ("draft", "edit"):
        if stage == "edit" and first is None:
            continue
        rows = samples(key, stage)
        if not partial and len(rows) < 3:
            raise ValueError(f"incomplete {key}/{stage}")
        history = (
            prompt(photo, recorded=recorded)
            if stage == "draft"
            else prompt(photo, drafts[idx][1]["text"], first, recorded=recorded)
        )
        messages, _ = as_messages(history)
        texts, rewards = [], []
        for directory, s in rows:
            if sample_hash(messages, s["seed"]) != s["hash"]:
                raise ValueError(f"Unexpected sampling context for {directory}. Check --recorded-ink for frozen data.")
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
            if not check_ex(ex, recorded=recorded).ok and stage == "edit":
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
                ink = render(ex, recorded=recorded)
                ink.save(directory / "ink.png")
                parts = scorer.score(ex.pen._points)
                answer = ask(
                    [im.resize((448, 448), Image.Resampling.LANCZOS) for im in (photo, ink)], cached_only=cached_only
                )
                j = sum(answer[k] for k in ("likeness", "details", "craft")) / 300
                reward = (
                    0 if answer["text"] else max(0, 0.7 * parts["score"] + 0.3 * j - 0.15 * (action == "fallback"))
                )
                rec.update(deterministic=parts, sonnet=answer, judge=j, reward=reward)
            (directory / "grade.json").write_text(json.dumps(rec, indent=2))
            records.append(rec)
            texts.append(text)
            rewards.append(rec["reward"])
        if stage == "edit":
            source = next(r for r in records if r["sample"] == drafts[idx][0].name)
            keep = add_keep(texts, rewards, source)
            if keep is not None:
                records.append(keep)
        if len(set(rewards)) > 1:
            groups.append(group(history, texts, rewards))
        log_line(key, stage, [round(r, 4) for r in rewards], flush=True)
    return groups, records


def build(partial=False, cached_only=False, recorded=False):
    groups = []
    records = []
    with db() as c:
        before = c.execute("SELECT count(*) FROM calls").fetchone()[0]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for rows, rs in pool.map(lambda k: score_one(k, partial, cached_only, recorded), KEYS):
            groups.extend(rows)
            records.extend(rs)
    with db() as c:
        count, cost = c.execute("SELECT count(*),sum(cost) FROM calls").fetchone()
    log_line("new calls", count - before, "cumulative calls", count, "cumulative ledger USD", (cost or 0) / 1e6)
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
    parser.add_argument("--cached-only", action="store_true", help="Abort on any missing Sonnet label")
    parser.add_argument("--recorded-ink", action="store_true", help="Replay the original pre-pressure training images")
    opts = parser.parse_args()
    build(opts.partial, opts.cached_only, opts.recorded_ink)
