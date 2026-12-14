"""Recover a preempted long run from a complete Halo checkpoint on the same volume."""

import json
import time


def verify_updates(output, keys, count):
    previous = None
    for step in range(1, count + 1):
        result = json.loads((output / f"step-{step}" / "result.json").read_text())
        if result["key"] != keys[(step - 1) % len(keys)] or result["step"] != step or result["mode"] != "online":
            raise RuntimeError(f"Unexpected training group at step {step}")
        if (previous and result["before"] != previous) or result["before"] == result["after"]:
            raise RuntimeError(f"Broken checkpoint history at step {step}")
        previous = result["after"]
    return previous


def recover(dest, keys, steps):
    """Only move aside uncommitted work. A completed but inconsistent save requires inspection."""
    output = dest / "output"
    if not output.exists():
        return 0, None
    saved = 0
    for step in range(1, steps + 1):
        checkpoint = output / f"checkpoint-{step}"
        marker = checkpoint / "trainer_state.json"
        if not marker.is_file():
            continue
        state = json.loads(marker.read_text())
        if step != saved + 1 or state["global_step"] != step or state["max_steps"] != steps:
            raise RuntimeError(f"Inconsistent trainer state at step {step}")
        saved = step
    previous = verify_updates(output, keys, saved)
    if saved:
        checkpoint = output / f"checkpoint-{saved}"
        for filename in ("adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth"):
            if not (checkpoint / filename).stat().st_size:
                raise RuntimeError(f"Empty checkpoint file {filename}")
    pending = [output] if not saved else [output / f"{name}-{saved + 1}" for name in ("step", "checkpoint")]
    interrupted = dest / "interrupted" / str(time.time_ns())
    for item in pending:
        if item.exists():
            interrupted.mkdir(parents=True, exist_ok=True)
            item.rename(interrupted / item.name)
    return saved, previous
