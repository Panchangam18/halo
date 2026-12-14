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
app = modal.App("halo-photo-online")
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
mounts = {"/mnt/weights": weights, "/mnt/runs": runs}

TRAIN_KEYS = (
    "met_029",
    "met_043",
    "met_007",
    "met_033",
    "met_008",
    "met_037",
    "met_006",
    "met_069",
    "met_090",
    "met_094",
)
SEEDS = (12121980, 12122080, 12122180)
TRAIN_SECONDS = 78000
PAIR_SECONDS = 4800


@app.function(
    image=image,
    volumes=mounts,
    gpu="B200",
    cpu=6,
    memory=65536,
    secrets=[modal.Secret.from_name("anthropic-judge", required_keys=["ANTHROPIC_API_KEY"])],
    timeout=TRAIN_SECONDS + 180,
    retries=0,
    scaledown_window=2,
    max_containers=1,
)
def train(photos: dict, run: str, compact: bool, native: bool, steps: int, prefill: bool, original: bool = False):
    import yaml  # noqa: PLC0415 - only needed in the training container

    from photo_ink.run_state import recover, verify_updates  # noqa: PLC0415 - mounted source

    os.chdir("/workspace")
    weights.reload()
    if Path(snapshot, ".line-art-revision").read_text().strip() != "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9":
        raise RuntimeError("Wrong snapshot")
    dest = Path("/mnt/runs") / run
    long_run = original and steps == 50
    if long_run:
        runs.reload()
    resume = long_run and dest.exists()
    dest.mkdir(exist_ok=resume)
    (dest / "photos").mkdir(exist_ok=resume)
    keys = TRAIN_KEYS[:steps]
    for key in keys:
        for ext in ("jpg", "png"):
            name = f"{key}.{ext}"
            path = dest / "photos" / name
            if resume and path.read_bytes() != photos[name]:
                raise RuntimeError("Changed training inputs")
            if not resume:
                path.write_bytes(photos[name])
    recipe = "native" if native else "online"
    settings = yaml.safe_load(Path(f"photo_ink/{recipe}.yaml").read_text())
    if compact:
        settings["max_completion_length"] = 384
    if original:
        if not native or compact or prefill or steps not in (1, 10, 50):
            raise ValueError("Use the original harness for one, ten or fifty native steps")
        settings.update(open_response=True, max_completion_length=6144 if long_run else 4096)
        if steps in (10, 50):
            settings.update(clean_revision=True, retry_tied_group=True)
    if native:
        settings["compact"] = compact
        settings["prefill_start"] = prefill
        settings["photo_keys"] = list(keys)
        settings["max_steps"] = steps
        settings["save_total_limit"] = steps
    config = dest / f"{recipe}.yaml"
    cmd = [
        sys.executable,
        "-u",
        f"photo_ink/{recipe}.py",
        str(config),
        f"--model_name_or_path={snapshot}",
        f"--output_dir={dest}/output",
    ]
    command = dest / "command.json"
    saved, previous = 0, None
    if resume:
        if yaml.safe_load(config.read_text()) != settings or json.loads(command.read_text()) != cmd:
            raise RuntimeError("Cannot resume a different experiment")
        saved, previous = recover(dest, keys, steps)
        if saved == steps:
            log_line("All updates already saved", saved)
            return
        if saved:
            cmd.append(f"--resume_from_checkpoint={dest}/output/checkpoint-{saved}")
        log_line("Recovering after", saved, "complete updates")
    else:
        config.write_text(yaml.safe_dump(settings, sort_keys=False))
        command.write_text(json.dumps(cmd))
    if long_run:
        runs.commit()
    started = time.monotonic()
    log_line("Training", cmd)
    try:
        for check in [
            ["df", "-h", "/tmp", "/mnt/runs"],
            ["free", "-h"],
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv"],
        ]:
            subprocess.run(check, check=True)
        deadline = 20850 if original and steps == 10 else (2330 if original else (2300 if steps == 10 else 800))
        if long_run:
            deadline = int(run.rsplit("-", 1)[1]) + TRAIN_SECONDS - time.time()
            if deadline <= 0:
                raise TimeoutError("Training window expired")
        cap = {1: 100000, 10: 250000, 50: 1000000}[steps] if original else 1000000
        subprocess.run(
            cmd,
            check=True,
            timeout=deadline,
            env=dict(
                os.environ,
                INK_RUN=str(dest),
                PHOTO_LIVE="1",
                PHOTO_COMPACT=str(int(compact)),
                PHOTO_JUDGE_CAP=str(cap),
                PHOTO_RESUME_DIGEST=previous or "",
            ),
        )
        pattern = "checkpoint-*" if native else "step-*/adapter"
        if len(list(dest.glob(f"output/{pattern}/adapter_model.safetensors"))) != steps:
            raise RuntimeError(f"Expected {steps} saved updates")
        if native:
            verify_updates(dest / "output", keys, steps)
    finally:
        elapsed = round(time.monotonic() - started, 1)
        if long_run:
            elapsed = round(time.time() - int(run.rsplit("-", 1)[1]), 1)
        log_line("Elapsed seconds", elapsed)
        (dest / "elapsed.json").write_text(json.dumps(elapsed))
        runs.commit()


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
def evaluate_pair(run: str, seed: int, data: bytes, steps: int):
    """Run both policies on the same GPU and seed, with no judge or API credentials."""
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
    tasks = Path("/tmp/eval.parquet")
    tasks.write_bytes(data)
    output = dest / "heldout" / str(seed)
    output.mkdir(parents=True, exist_ok=steps == 50)
    results = {}
    end = time.time() + (PAIR_SECONDS if steps == 50 else 3630)
    if steps == 50:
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
            if result["model"] != model or result["seed"] != seed or len(result["examples"]) != 4:
                raise RuntimeError("Mismatched evaluation report")
            results[label] = result["mean"]
            continue
        if time.time() >= end:
            raise TimeoutError("Evaluation window expired")
        log_line("Evaluating", label, seed)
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
                str(report),
            ],
            check=True,
            timeout=max(1, end - time.time()),
        )
        result = json.loads(report.read_text())
        if len(result["examples"]) != 4 or result["seed"] != seed:
            raise RuntimeError("Incomplete evaluation")
        results[label] = result["mean"]
        runs.commit()
    log_line("Held-out pair", seed, results)
    return results


@app.function(image=image, cpu=0.125, memory=512, timeout=84600, retries=0, scaledown_window=2)
def full_experiment(photos: dict, run: str, data: bytes, steps: int):
    """Keep the train-then-evaluate sequence alive after the local client disconnects."""
    train.remote(photos, run, False, True, steps, False, True)
    return list(evaluate_pair.starmap([(run, seed, data, steps) for seed in SEEDS]))


@app.local_entrypoint()
def main(
    launch: bool = False,
    compact: bool = False,
    native: bool = False,
    steps: int = 2,
    prefill: bool = False,
    original: bool = False,
    eval_file: str = "",
):
    if not launch:
        raise ValueError("Use --launch to authorize the live probe")
    if original:
        if not native or compact or prefill or steps not in (1, 10, 50):
            raise ValueError("Use --original --native with one, ten or fifty steps")
    elif steps not in (2, 10) or ((steps == 10 or prefill) and not (native and compact)):
        raise ValueError("Use two steps, or --native --compact --steps 10")
    run = ("photo-native-" if native else "photo-online-") + str(int(time.time()))
    source = Path(os.environ["INK_RUN"]) / "photos"
    keys = TRAIN_KEYS[:steps]
    sources = json.loads((ROOT / "photo_ink/sources.json").read_text())
    training = {row["key"]: row for row in sources if row["split"] == "train"}
    photos = {f"{k}.{ext}": (source / f"{k}.{ext}").read_bytes() for k in keys for ext in ("jpg", "png")}
    for key in keys:
        for ext, field in (("jpg", "rgb"), ("png", "mask")):
            if hashlib.sha256(photos[f"{key}.{ext}"]).hexdigest() != training[key][field]:
                raise ValueError(f"Unexpected {field} for {key}")
    if original and steps in (10, 50):
        if not eval_file:
            raise ValueError("Provide the held-out evaluation parquet with --eval-file")
        data = Path(eval_file).read_bytes()
        log_line("RUN", run, "held-out file sha256", hashlib.sha256(data).hexdigest())
        log_line("Completed paired evaluations", full_experiment.remote(photos, run, data, steps))
    else:
        log_line("RUN", run)
        train.remote(photos, run, compact, native, steps, prefill, original)
