"""Run the same visual tokenizer and collator as Halo on the exported training artifact."""

import json
import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from datasets import Dataset
from transformers import AutoProcessor

from halo.data.collators.offline_grpo import OfflineGRPOVLMDataCollatorWithPadding
from halo.trainers.grpo.offline.group_rows import tokenize_offline_splits

log_line = partial(print, flush=True)


def main():
    root = Path(os.environ.get("INK_RUN", "/tmp/photo-ink-keep"))
    cfg = yaml.safe_load(Path(__file__).with_name("mini.yaml").read_text())
    proc = AutoProcessor.from_pretrained(
        os.environ.get("INK_MODEL", cfg["model_name_or_path"]), revision=cfg["model_revision"]
    )
    proc.tokenizer.pad_token = cfg["pad_token"]
    collate = OfflineGRPOVLMDataCollatorWithPadding(pad_token_id=proc.tokenizer.pad_token_id, processor=proc)
    groups = Dataset.from_parquet(str(root / "train.parquet"))
    drafts = {}
    keeps = []
    for g in groups:
        replies = [r[0]["content"] for r in g["completions"]]
        if len(g["images"]) == 1:
            assert "KEEP_DRAWING" not in replies
            for text, reward in zip(replies, g["rewards"], strict=True):
                drafts[(g["images"][0].tobytes(), text)] = reward
        else:
            assert len(g["images"]) == 2 and replies.count("KEEP_DRAWING") == 1
            current = g["prompt"][2]["content"][0]["text"]
            reward = drafts[(g["images"][0].tobytes(), current)]
            i = replies.index("KEEP_DRAWING")
            assert reward == g["rewards"][i]
            keeps.append(reward > max(v for j, v in enumerate(g["rewards"]) if i != j))
    assert len(keeps) == 12
    log_line("keep beats all sampled alternatives", sum(keeps), "of", len(keeps))
    args = SimpleNamespace(**cfg, best_completion_emphasis=0.0)
    data, _ = tokenize_offline_splits(groups, None, args, proc, None, None, is_vlm=True)
    assert len(data) == sum(len(g["rewards"]) for g in groups)
    rows = []
    for i, r in enumerate(data):
        g = groups[r["group_id"]]
        j = i - sum(len(x) for x in groups["rewards"][: r["group_id"]])
        assert r["group_size"] == len(g["rewards"])
        assert np.sign(g["rewards"][j] - np.mean(g["rewards"])) == np.sign(r["advantage"])
        assert len(r["images"]) == len(g["images"])
        batch = collate([r])
        n = r["prompt_input_ids"].count(proc.image_token_id)
        assert n == int(batch["vision_inputs"]["image_grid_thw"].prod(-1).sum()) > 0
        assert g["completions"][j][0]["content"] in proc.tokenizer.decode(r["completion_input_ids"])
        rows.append(
            [
                r["group_id"],
                len(r["images"]),
                len(r["prompt_input_ids"]),
                len(r["completion_input_ids"]),
                r["advantage"],
            ]
        )
    (root / "preflight.json").write_text(json.dumps(rows))
    log_line(
        "verified groups, candidates, max prompt, max completion", len(groups), len(rows), *np.max(rows, axis=0)[2:4]
    )


if __name__ == "__main__":
    main()
