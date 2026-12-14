"""The long launch cycles through ten photographs, keeping only complete training updates on restart."""

import json

import pytest
from run_state import recover, verify_updates


def test_full_series(tmp_path):
    keys = list(range(10))
    for i in range(1, 51):
        d = tmp_path / f"step-{i}"
        d.mkdir()
        row = {"key": (i - 1) % 10, "mode": "online", "step": i, "before": str(i - 1), "after": str(i)}
        (d / "result.json").write_text(json.dumps(row))
    assert verify_updates(tmp_path, keys, 50) == "50"
    (d / "result.json").write_text(json.dumps({**row, "before": "wrong"}))
    with pytest.raises(RuntimeError, match="history at step 50"):
        verify_updates(tmp_path, keys, 50)


def test_partial_step_survives_restart(tmp_path):
    output = tmp_path / "output"
    step = output / "step-1"
    step.mkdir(parents=True)
    row = {"key": "train", "mode": "online", "step": 1, "before": "base", "after": "updated"}
    (step / "result.json").write_text(json.dumps(row))
    checkpoint = output / "checkpoint-1"
    checkpoint.mkdir()
    (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 1, "max_steps": 50}))
    for name in ("adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth"):
        (checkpoint / name).write_bytes(b"ok")
    (output / "step-2").mkdir()
    (output / "step-2" / "draft.json").write_text("preserved")
    (output / "checkpoint-2").mkdir()
    with pytest.raises(RuntimeError, match="trainer state"):
        recover(tmp_path, ["train"], 10)
    assert recover(tmp_path, ["train"], 50) == (1, "updated")
    assert not (output / "step-2").exists() and not (output / "checkpoint-2").exists()
    assert next((tmp_path / "interrupted").glob("*/step-2/draft.json")).read_text() == "preserved"
    assert recover(tmp_path, ["train"], 50) == (1, "updated")


def test_interruption_before_first_save(tmp_path):
    (tmp_path / "output" / "step-1").mkdir(parents=True)
    assert recover(tmp_path, ["train"], 50) == (0, None)
    assert not (tmp_path / "output").exists()
    assert next((tmp_path / "interrupted").glob("*/output/step-1")).is_dir()
