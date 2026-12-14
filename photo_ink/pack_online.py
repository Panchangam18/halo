"""Build a private, portable review bundle. Copy only training examples and public-facing files."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from photo_gspo import replay

HERE = Path(__file__).parent


def read(path):
    return json.loads(path.read_text())


def pack(run, heldout, dest):
    recipe = run / "native.yaml" if (run / "native.yaml").exists() else run / "online.yaml"
    cfg = yaml.safe_load(recipe.read_text())
    sources = {r["key"]: r for r in read(HERE / "sources.json")}
    data = dest / "dataset"
    data.mkdir(parents=True, exist_ok=False)
    (data / "photos").mkdir()
    shutil.copyfile(recipe, data / recipe.name)
    previous = None
    for step in range(1, cfg["max_steps"] + 1):
        source = run / "output" / f"step-{step}"
        result = read(source / "result.json")
        if (
            result["mode"] != "online"
            or (previous and previous != result["before"])
            or result["before"] == result["after"]
        ):
            raise ValueError("Broken online checkpoint history")
        previous = result["after"]
        key = result["key"]
        if sources[key]["split"] != "train":
            raise ValueError("Unexpected training photo")
        for ext, field in [("jpg", "rgb"), ("png", "mask")]:
            path = run / "photos" / f"{key}.{ext}"
            if hashlib.sha256(path.read_bytes()).hexdigest() != sources[key][field]:
                raise ValueError("Unexpected training pixels")
            shutil.copyfile(path, data / "photos" / path.name)
        target = data / "trace" / source.name
        target.mkdir(parents=True)
        for name in ("start.json", "result.json"):
            shutil.copyfile(source / name, target / name)
        for i, (reward, turns) in enumerate(replay(source, cfg["gradient_accumulation_steps"] // 2, key)):
            sub = f"try-{i}"
            if reward != result["rewards"][i]:
                raise ValueError("Grade does not match optimizer input")
            (target / sub).mkdir()
            files = ["grade.json"]
            for name, turn in zip(("draft", "edit"), turns, strict=True):
                files.append(name + ".json")
                files.extend(f"{name}-{j}.png" for j in range(len(turn["images"])))
            for name in files:
                shutil.copyfile(source / sub / name, target / sub / name)
    # Never distribute the prior experiment's draft, answer or revision observation as evaluation data.
    rows = pq.read_table(heldout, columns=["key", "images", "target"]).to_pylist()
    test = {k for k, s in sources.items() if s["split"] == "test"}
    if {r["key"] for r in rows} != test or len(rows) != len(test):
        raise ValueError("Invalid evaluation split")
    for row in rows:
        row["images"] = [{"bytes": row["images"][0]["bytes"]}]
    pq.write_table(pa.Table.from_pylist(rows), data / "eval.parquet")
    adapter = dest / "adapter"
    adapter.mkdir()
    if recipe.name == "native.yaml":
        final = run / "output" / f"checkpoint-{cfg['max_steps']}"
        if read(final / "trainer_state.json")["global_step"] != cfg["max_steps"]:
            raise ValueError("Incomplete native checkpoint")
    else:
        final = run / "output" / f"step-{cfg['max_steps']}" / "adapter"
    shutil.copyfile(final / "adapter_model.safetensors", adapter / "adapter_model.safetensors")
    config = read(final / "adapter_config.json")
    config.update(base_model_name_or_path=cfg["model_name_or_path"], revision=cfg["model_revision"])
    (adapter / "adapter_config.json").write_text(json.dumps(config, indent=2))
    manifest = {
        str(p.relative_to(dest)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(dest.rglob("*"))
        if p.is_file()
    }
    (dest / "sha256.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("heldout", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    pack(args.run, args.heldout, args.destination)
