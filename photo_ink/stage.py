"""Stage the two pinned Parquets locally or download them from a public dataset with no credentials."""

import argparse
import hashlib
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

DIGESTS = {
    "train.parquet": "3d65546c2e04c4a2e7227c22dbd9a75cdf36f4673e3c3e10b164cb21d2b29967",
    "eval.parquet": "d8821d465df11ce7e308f8abbf832cb43c852c921a03c22a73426a3641b5d92a",
}


def stage(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for name, digest in DIGESTS.items():
        f = (
            Path(source) / name
            if Path(source).is_dir()
            else Path(hf_hub_download(source, name, repo_type="dataset", token=False))
        )
        if hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected content of {name}")
        target = destination / name
        if f.resolve() != target.resolve():
            if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise FileExistsError(target)
            if not target.exists():
                shutil.copyfile(f, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="Local data directory or public HF dataset ID")
    parser.add_argument("--destination", type=Path, default=Path("/tmp/photo-ink-keep"))
    opts = parser.parse_args()
    stage(opts.source, opts.destination)
