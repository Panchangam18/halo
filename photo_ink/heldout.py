"""Freeze one valid draft and a paired revision task per held-out object."""

import asyncio
import hashlib
import io
from functools import partial

import numpy as np
import tinker
from datasets import Dataset
from protocol import MODEL, OUT, TEST, as_messages, check_ex, execute, prompt, target
from sample import generate
from score import Target
from tinker_cookbook import model_info, renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

log_line = partial(print, flush=True)


async def run():
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(MODEL), get_tokenizer(MODEL))

    async def collect(i, key):
        photo, mask = target(key)
        for j in range(6):
            sample = await generate(
                sampler, renderer, OUT / "heldout" / key / f"draft{j}", prompt(photo), 12125980 + 100 * i + j
            )
            if not sample["clean"]:
                continue
            ex = check_ex(execute(sample["text"]))
            if ex.ok:
                break
        else:
            raise ValueError(f"no valid draft {key}")
        history = prompt(photo, sample["text"], ex)
        messages, images = as_messages(history, halo=True)
        scorer = Target(photo, mask)
        buf = io.BytesIO()
        np.savez_compressed(
            buf, **{k: getattr(scorer, k) for k in ("points", "tangent", "inner", "weight", "protected")}
        )
        log_line(key, j, flush=True)
        return {
            "key": key,
            "prompt": messages,
            "images": images,
            "target": buf.getvalue(),
            "draft": sample["text"],
            "seed": sample["seed"],
        }

    rows = await asyncio.gather(*(collect(i, k) for i, k in enumerate(TEST)))
    path = OUT / "eval.parquet"
    Dataset.from_list(rows).to_parquet(str(path))
    log_line(hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    asyncio.run(run())
