"""Held-out evaluation only. Both policies share the same worker per seed."""

import hashlib
import json
import os
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import modal

log_line = partial(print, flush=True)

ROOT = Path(__file__).resolve().parent / "source"
app = modal.App("halo-photo-eval40")
weights = modal.Volume.from_name("halo-line-art-weights")
runs = modal.Volume.from_name("halo-line-art-runs")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.1")
    .entrypoint([])
    .run_commands("uv pip install --system --no-deps opencv-python-headless==4.13.0.92")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/tmp/photo-ink-keep/hf",
            "HF_HUB_OFFLINE": "1",
            "WANDB_MODE": "disabled",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(ROOT / "halo", "/workspace/halo", ignore=["**/__pycache__/**"])
    .add_local_dir(ROOT / "scripts", "/workspace/scripts", ignore=["**/__pycache__/**"])
    .add_local_dir(
        ROOT / "photo_ink", "/workspace/photo_ink", ignore=["**/__pycache__/**"]
    )
    .add_local_file(ROOT / "pyproject.toml", "/workspace/pyproject.toml")
)
snapshot = "/mnt/weights/inkling-mini-fcd43a42"
mounts = {"/mnt/weights": weights, "/mnt/runs": runs}

SEEDS = (12121980, 12122080, 12122180)
PAIR_SECONDS = 4800


@app.function(
    image=image,
    volumes=mounts,
    gpu="B200",
    cpu=6,
    memory=65536,
    timeout=PAIR_SECONDS + 90,
    retries=0,
    scaledown_window=2,
    max_containers=3,
)
def evaluate_pair(seed: int, data: bytes, info: dict):
    """Run both policies on the same GPU and seed, with no judge or API credentials."""
    run, steps = info["run"], info["checkpoint"]
    if run != "photo-native-1797148204" or steps != 40 or seed not in SEEDS:
        raise ValueError("Unexpected evaluation")
    os.chdir("/workspace")
    if any(os.getenv(k) for k in ("ANTHROPIC_API_KEY", "TINKER_API_KEY", "HF_TOKEN")):
        raise RuntimeError("Expected a keyless evaluation worker")
    runs.reload()
    weights.reload()
    dest = Path("/mnt/runs") / run
    recipe = dest / "native.yaml"
    adapter = dest / "output" / f"checkpoint-{steps}"
    if json.loads((adapter / "trainer_state.json").read_text())["global_step"] != steps:
        raise RuntimeError("Incomplete training checkpoint")
    if (
        Path(snapshot, ".line-art-revision").read_text().strip()
        != info["model_revision"]
    ):
        raise ValueError("Wrong base revision")
    if hashlib.sha256(data).hexdigest() != info["eval_sha256"]:
        raise ValueError("Unexpected evaluation data")
    for path, key in (
        (recipe, "recipe_sha256"),
        (adapter / "adapter_model.safetensors", "adapter_sha256"),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != info[key]:
            raise ValueError(f"Unexpected data for {key}")
    tasks = Path("/tmp/eval.parquet")
    tasks.write_bytes(data)
    output = Path("/mnt/runs") / info["outputs"] / str(seed)
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    end = time.time() + PAIR_SECONDS
    if steps == 40:
        deadline_file = output / "deadline.json"
        if deadline_file.exists():
            end = json.loads(deadline_file.read_text())
        else:
            deadline_file.write_text(json.dumps(end))
            runs.commit()
    for label, model in (("base", "base"), (f"step{steps}", str(adapter))):
        report = output / f"{label}.json"
        if report.is_file():
            result = json.loads(report.read_text())
            if (
                result["model"] != model
                or result["seed"] != seed
                or len(result["examples"]) != 4
            ):
                raise RuntimeError("Mismatched evaluation report")
            results[label] = result["mean"]
            continue
        if time.time() >= end:
            raise TimeoutError("Evaluation window expired")
        log_line(
            "Evaluating", label, seed, "checkpoint verified", info["adapter_sha256"]
        )
        subprocess.run(
            [
                sys.executable,
                "-u",
                "photo_ink/online_eval.py",
                "--model",
                model,
                "--base",
                snapshot,
                "--recipe",
                str(recipe),
                "--seed",
                str(seed),
                "--data",
                str(tasks),
                "--output",
                str(report.with_suffix(".partial")),
            ],
            check=True,
            timeout=max(1, end - time.time()),
        )
        report.with_suffix(".partial").replace(report)
        result = json.loads(report.read_text())
        if len(result["examples"]) != 4 or result["seed"] != seed:
            raise RuntimeError("Incomplete evaluation")
        if result["model"] != model or {r["key"] for r in result["examples"]} != set(
            info["held_out"]
        ):
            raise ValueError("Unexpected evaluation output")
        results[label] = result["mean"]
        runs.commit()
        log_line(
            "Saved arm",
            seed,
            label,
            result["mean"],
            sum(x["valid"] for x in result["examples"]),
        )
    log_line("Held-out pair", seed, results)
    return results


@app.function(
    image=image, cpu=0.125, memory=512, timeout=5400, retries=0, scaledown_window=2
)
def evaluate_all(data: bytes, info: dict):
    answers = list(
        evaluate_pair.starmap(
            [(seed, data, info) for seed in SEEDS], return_exceptions=True
        )
    )
    for seed, result in zip(SEEDS, answers, strict=True):
        if isinstance(result, Exception):
            log_line("Failed pair", seed, repr(result))
    if not all(isinstance(r, dict) and set(r) == {"base", "step40"} for r in answers):
        raise RuntimeError("Incomplete paired evaluation. Retain successful reports.")
    return answers


@app.local_entrypoint()
def main(launch: bool = False):
    if not launch:
        raise ValueError("Require --launch")
    here = ROOT.parent
    info = json.loads((here / "preflight.json").read_text())
    data = (here / "eval.parquet").read_bytes()
    assert (
        tuple(info["seeds"]) == SEEDS
        and info["eval_pair_seconds_limit"] == PAIR_SECONDS
    )
    assert info["outputs"] == "photo-native-1797148204-eval40"
    assert hashlib.sha256(data).hexdigest() == info["eval_sha256"]
    log_line(
        "Evaluating checkpoint",
        info["checkpoint"],
        "on",
        info["held_out"],
        "seeds",
        SEEDS,
    )
    log_line("Completed paired evaluations", evaluate_all.remote(data, info))
