"""Bounded, single-GPU Halo launch on Modal. Mount code, data and weights separately."""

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

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("halo-photo-mini-30-keep")
weights = modal.Volume.from_name("halo-line-art-weights")
runs = modal.Volume.from_name("halo-line-art-runs")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.1")
    .entrypoint([])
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
mounts = {"/mnt/weights": weights, "/mnt/runs": runs}


@app.function(image=image, volumes=mounts, cpu=2, memory=8192, timeout=300, retries=0, scaledown_window=2)
def check():
    os.chdir("/workspace")
    log_line("Weights", Path(snapshot, ".line-art-revision").read_text()[:80])
    subprocess.run(
        [
            sys.executable,
            "-c",
            """import transformers, torch, importlib.util
print(torch.__version__,transformers.__version__,{m:bool(importlib.util.find_spec(m)) for m in ['cv2','pytest','ruff','halo']})
from scripts.training.grpo.offline import OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments
from halo.entrypoints.script import HaloArgumentParser
p=HaloArgumentParser((OfflineGRPOScriptArguments,OfflineGRPOConfig,ModelArguments,ParallelismArguments))
a,b,c,d=p.parse_dict(p.load_values())
print('config',b.max_steps, b.loss_type,c.lora_r,a.dataset)
""",
            "photo_ink/mini.yaml",
            "--use_cpu=true",
            "--bf16=false",
        ],
        check=True,
    )


@app.function(
    image=image,
    volumes=mounts,
    gpu="B200",
    cpu=6,
    memory=65536,
    timeout=900,
    retries=0,
    scaledown_window=2,
    max_containers=1,
)
def train(parquet: bytes, run: str):
    os.chdir("/workspace")
    weights.reload()
    plan = Path("photo_ink/mini.yaml").read_text()
    if Path(snapshot, ".line-art-revision").read_text().strip() != "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9":
        raise RuntimeError("Wrong snapshot")
    tmp = Path("/tmp/photo-ink-keep")
    tmp.mkdir(exist_ok=True)
    (tmp / "train.parquet").write_bytes(parquet)
    dest = Path("/mnt/runs") / run
    dest.mkdir(exist_ok=False)
    (dest / "mini.yaml").write_text(plan)
    (dest / "train.parquet").write_bytes(parquet)
    cmd = [
        sys.executable,
        "-u",
        "scripts/training/grpo/offline.py",
        "photo_ink/mini.yaml",
        f"--model_name_or_path={snapshot}",
        f"--output_dir={dest}/output",
    ]
    (dest / "command.json").write_text(json.dumps(cmd))
    log_line("Training", cmd, flush=True)
    started = time.monotonic()
    try:
        subprocess.run(["df", "-h", "/tmp", "/mnt/runs"], check=True)
        subprocess.run(["free", "-h"], check=True)
        subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv"], check=True)
        subprocess.run(cmd, check=True, timeout=840)
        states = list(dest.glob("output/**/trainer_state.json"))
        adapters = list(dest.glob("output/**/adapter_model.safetensors"))
        if not adapters or not any(json.loads(p.read_text())["global_step"] == 30 for p in states):
            raise RuntimeError("Check export and trainer state")
        summary = {"run": run, "seconds": time.monotonic() - started, "adapters": [str(a) for a in adapters]}
        (dest / "done.json").write_text(json.dumps(summary))
        return summary
    finally:
        runs.commit()


@app.local_entrypoint()
def main(launch: bool = False):
    if not launch:
        check.remote()
        return
    folder = Path(os.environ.get("INK_RUN", "/tmp/photo-ink-keep"))
    rows = json.loads((folder / "preflight.json").read_text())
    parquet = (folder / "train.parquet").read_bytes()
    if hashlib.sha256(parquet).hexdigest() != "3d65546c2e04c4a2e7227c22dbd9a75cdf36f4673e3c3e10b164cb21d2b29967":
        raise RuntimeError("Expected the frozen 30-step keep dataset")
    if len(rows) != 72:
        raise RuntimeError("Run validate.py on the frozen pilot")
    run = f"photo-ink-30-keep-{int(time.time())}"
    log_line("Volume path", run, flush=True)
    (folder / "run-id").write_text(run)
    log_line(train.remote(parquet, run))
