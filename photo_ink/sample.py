"""Collect groups from a frozen sampler. All training happens separately in Halo."""

import asyncio
import hashlib
import json
import os
from functools import partial

import tinker
from protocol import KEYS, MODEL, OUT, as_messages, first_valid, prompt, target
from tinker import types
from tinker_cookbook import model_info, renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

log_line = partial(print, flush=True)

LIMIT = 4096
SEED = 12121980
N = 3


def _assistant_text(message: renderers.Message) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    return "\n".join(part["text"] for part in content or [] if part["type"] == "text")


async def generate(sampler, renderer, directory, history, seed):
    directory.mkdir(parents=True, exist_ok=True)
    messages, images = as_messages(history)
    prefix = renderer.build_generation_prompt(messages, effort=0.1)
    assert sum(isinstance(c, types.ImageChunk) for c in prefix.chunks) == len(images)
    assert prefix.length + LIMIT < 65536
    fp = hashlib.sha256(json.dumps([MODEL, messages, seed, LIMIT], sort_keys=True).encode()).hexdigest()
    file = directory / "sample.json"
    if file.exists():
        data = json.loads(file.read_text())
        assert data["hash"] == fp
        return data
    images[-1].save(directory / "observation.png")
    result = await sampler.sample(
        prompt=prefix,
        num_samples=1,
        sampling_params=types.SamplingParams(
            max_tokens=LIMIT,
            temperature=1.0,
            seed=seed,
            stop=renderer.get_stop_sequences(),
        ),
    )
    seq = result.sequences[0]
    msg, status = renderer.parse_response(seq.tokens)
    clean = bool(status.is_clean and seq.stop_reason != "length" and seq.tokens)
    data = {
        "model": MODEL,
        "hash": fp,
        "seed": seed,
        "images": len(images),
        "in_tokens": prefix.length,
        "out_tokens": len(seq.tokens),
        "stop": seq.stop_reason,
        "clean": clean,
        "text": _assistant_text(msg),
    }
    temp = file.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(file)
    return data


async def run():
    if not os.environ.get("TINKER_API_KEY"):
        raise ValueError("Set TINKER_API_KEY")
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(MODEL), get_tokenizer(MODEL))
    sem = asyncio.Semaphore(5)

    async def one(k, stage, j, history, seed):
        async with sem:
            if (OUT / "STOP").exists():
                raise RuntimeError("Stopped")
            sample = await generate(sampler, renderer, OUT / k / f"{stage}{j}", history, seed)
            log_line(k, stage, j, sample["out_tokens"], sample["clean"], flush=True)
            return sample

    async def collect(i, k):
        if os.environ.get("ONLY_KEYS") and k not in os.environ["ONLY_KEYS"].split(","):
            return
        photo, _ = target(k)
        base = SEED + i * 100
        drafts = await asyncio.gather(*(one(k, "draft", j, prompt(photo), base + j) for j in range(N)))
        if sum(s["clean"] for s in drafts) < 2:
            drafts.extend(
                await asyncio.gather(*(one(k, "draft", j, prompt(photo), base + j) for j in range(N, N + 2)))
            )
        idx, ex = first_valid(drafts[:N])
        if ex is None:
            idx, ex = first_valid(drafts)
        if ex is None:
            log_line(k, "no valid draft", flush=True)
            return
        history = prompt(photo, drafts[idx]["text"], ex)
        await asyncio.gather(*(one(k, "edit", j, history, base + 10 + j) for j in range(N)))

    await asyncio.gather(*(collect(i, k) for i, k in enumerate(KEYS)))


if __name__ == "__main__":
    asyncio.run(run())
