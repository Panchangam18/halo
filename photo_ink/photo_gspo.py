"""GSPO loss, adapter fingerprint and offline reading of recorded two-turn groups."""

import hashlib
import json

import torch
from PIL import Image


def replay(folder, n, key):
    metadata = json.loads((folder / "start.json").read_text())
    if metadata["key"] != key:
        raise ValueError("Wrong photo order")
    episodes = []
    for i in range(n):
        directory = folder / f"try-{i}"
        turns = []
        for name in ("draft", "edit"):
            row = json.loads((directory / f"{name}.json").read_text())
            row["images"] = [Image.open(directory / p).convert("RGB") for p in row["images"]]
            turns.append(row)
        episodes.append((json.loads((directory / "grade.json").read_text())["reward"], turns))
    return episodes


def digest(params):
    data = hashlib.sha256()
    for name, p in params.items():
        data.update(name.encode())
        data.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return data.hexdigest()


def gspo(current, old, advantage, epsilon=0.005):
    # One importance weight per turn, with an equal share of the episode loss.
    if not current.numel() or current.ndim != 1 or current.shape != old.shape:
        raise ValueError("Expected one behavior log probability per sampled token")
    ratio = (current - old).mean().exp()
    loss = -torch.minimum(ratio * advantage, ratio.clamp(1 - epsilon, 1 + epsilon) * advantage)
    return loss, ratio.detach()
