"""Held-out eval of earlier checkpoints of the submitted run, for the writeup's learning curve.

Same code path, recipe, data and seed blocks as the step-40 eval (photo_ink/online_eval.py, unchanged), so the
numbers sit beside the base and step-40 ones. One B200 per (checkpoint, seed).

    DATA=<published dataset> modal run --detach photo_ink/eval_curve/curve_modal.py --steps 10,20,30
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
RUN = "photo-native-1797148204"
SEEDS = (12121980, 12122080, 12122180)
EVAL_SHA = "d89a312385300fa1b27005c486ea8cf40ae7523dd2333d0b6d454e2d1f0e23bd"

app = modal.App("halo-photo-curve-eval")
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
    .add_local_dir(ROOT / "photo_ink", "/workspace/photo_ink", ignore=["**/__pycache__/**"])
    .add_local_file(ROOT / "pyproject.toml", "/workspace/pyproject.toml")
)
snapshot = "/mnt/weights/inkling-mini-fcd43a42"


@app.function(
    image=image,
    volumes={"/mnt/weights": weights.read_only(), "/mnt/runs": runs.read_only()},
    gpu="B200",
    cpu=6,
    memory=65536,
    timeout=28 * 60,
    retries=0,
    scaledown_window=2,
    max_containers=9,
)
def evaluate(step: int, seed: int, data: bytes):
    os.chdir("/workspace")
    if any(os.getenv(k) for k in ("ANTHROPIC_API_KEY", "TINKER_API_KEY", "HF_TOKEN")):
        raise RuntimeError("Expected a keyless evaluation worker")
    if hashlib.sha256(data).hexdigest() != EVAL_SHA or seed not in SEEDS:
        raise ValueError("Unexpected evaluation")
    dest = Path("/mnt/runs") / RUN
    adapter = dest / "output" / f"checkpoint-{step}"
    if json.loads((adapter / "trainer_state.json").read_text())["global_step"] != step:
        raise RuntimeError("Incomplete checkpoint")
    tasks = Path("/tmp/eval.parquet")
    tasks.write_bytes(data)
    report = Path(f"/tmp/step{step}-{seed}.json")
    subprocess.run(
        [sys.executable, "-u", "photo_ink/online_eval.py", "--model", str(adapter), "--base", snapshot, "--recipe",
         str(dest / "native.yaml"), "--seed", str(seed), "--data", str(tasks), "--output", str(report)],
        check=True,
        timeout=25 * 60,
    )
    result = json.loads(report.read_text())
    result["step"] = step
    result["adapter_sha256"] = hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
    return result


@app.local_entrypoint()
def main(steps: str = "10,20,30"):
    data = Path(os.environ["DATA"], "eval.parquet").read_bytes()
    jobs = [(int(s), seed, data) for s in steps.split(",") for seed in SEEDS]
    out = HERE / "reports"
    out.mkdir(exist_ok=True)
    print("jobs", [(j[0], j[1]) for j in jobs], flush=True)
    for (step, seed, _), result in zip(jobs, evaluate.starmap(jobs, return_exceptions=True), strict=True):
        if isinstance(result, Exception):
            print("failed", step, seed, repr(result)[:300], flush=True)
            continue
        (out / f"step{step}-{seed}.json").write_text(json.dumps(result, indent=1))
        print("done", step, seed, round(result["mean"], 4), sum(e["valid"] for e in result["examples"]), flush=True)
    print("finished", time.strftime("%H:%M:%S"), flush=True)
