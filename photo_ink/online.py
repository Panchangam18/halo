"""Synchronous, single-device Mini GSPO on fresh photo episodes or a saved trace."""

import json
import os
from functools import partial
from pathlib import Path

import torch
from photo_gspo import digest, gspo, replay
from PIL import Image

from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.collators.offline_grpo import OfflineGRPOVLMDataCollatorWithPadding
from halo.entrypoints.data_setup import apply_vision_options
from halo.entrypoints.model_setup import (
    apply_prompt_completion_window,
    default_padded_attn_implementation,
    install_resolved_tokenizer,
    load_policy_model,
)
from halo.entrypoints.script import init_training_script, parse_script_args, with_distributed_teardown
from halo.model_loading.parallel.peft_setup import configure_adapter_training, prepare_policy_model
from halo.optimizers.adamw_bf16 import adamw_bf16_optimizer_from_args
from halo.trainers.grpo.objective.advantages import compute_group_advantages
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer

log_line = partial(print, flush=True)

KEYS = ("met_029", "met_043")


def setup():
    args, cfg, mc, dist = parse_script_args(
        OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments
    )
    context = init_training_script(args, cfg, mc, dist, script_prefix="photo-gspo", trainer_cls=OfflineGRPOTrainer)
    if cfg.world_size != 1 or cfg.max_steps != len(KEYS) or cfg.gradient_accumulation_steps != 8 or cfg.kl_beta:
        raise ValueError("This probe supports two steps of four two-turn attempts each on one GPU")
    attn = default_padded_attn_implementation(mc, sinks_reset=args.reset_sinks, context_parallel=False)
    policy = load_policy_model(context, cfg, mc, args, vlm_run=True, attn_default=attn)
    model = policy.model
    tok, _ = apply_prompt_completion_window(
        args,
        model,
        policy.tokenizer,
        max_prompt_length=cfg.max_prompt_length,
        max_completion_length=cfg.max_completion_length,
    )
    proc = install_resolved_tokenizer(policy.processing_class, tok)
    adapter = configure_adapter_training(args, model, mc, "CAUSAL_LM")
    apply_vision_options(args, model, mc, proc, is_vlm=True)
    model, _ = prepare_policy_model(model, adapter, cfg, disable_dropout=True)
    model = model.to("cuda")
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=cfg.gradient_checkpointing_kwargs)
    proc.tokenizer.padding_side = "left"
    return model, proc, cfg


def logps(model, collator, row):
    batch = collator([row])
    ids = torch.cat([batch["prompt_input_ids"], batch["completion_input_ids"]], dim=1).cuda()
    mask = torch.cat([batch["prompt_attention_mask"], batch["completion_attention_mask"]], dim=1).cuda()
    target = batch["completion_input_ids"].cuda()
    vision = {k: v.cuda() for k, v in batch["vision_inputs"].items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=ids, attention_mask=mask, logits_to_keep=target.size(1) + 1, use_cache=False, **vision)
    logits = out.logits[:, -target.size(1) - 1 : -1]
    return logits.float().log_softmax(-1).gather(-1, target.unsqueeze(-1)).flatten()


def update(model, collator, episodes, step, optimizer, params):
    rewards = [r for r, _ in episodes]
    advantages = compute_group_advantages(rewards, "z_norm", 0.0)
    if not any(advantages):
        raise ValueError("All rewards tied. No update.")
    rows = [
        dict(row, group_id=step, group_size=len(episodes), advantage=adv)
        for adv, (_, turns) in zip(advantages, episodes, strict=True)
        for row in turns
    ]
    model.train()
    optimizer.zero_grad(set_to_none=True)
    ratios = []
    for i, row in enumerate(rows):
        current = logps(model, collator, row)
        old = current.new_tensor(row["old_logps"])
        loss, ratio = gspo(current, old, row["advantage"])
        (loss / len(rows)).backward()
        ratios.append(ratio.item())
        log_line("Backward", i, "ratio", round(ratios[-1], 6))
    norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True).item()
    if not norm:
        raise RuntimeError("No adapter gradient")
    model.eval()
    with torch.no_grad():
        baseline = logps(model, collator, rows[0])
        other = {**rows[0], "images": [Image.new("RGB", rows[0]["images"][0].size, "white")]}
        image_delta = (baseline - logps(model, collator, other)).abs().mean().item()
    if not image_delta > 0:
        raise RuntimeError("No response to image replacement")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        delta = (baseline - logps(model, collator, rows[0])).abs().mean().item()
    if not delta > 0:
        raise RuntimeError("No policy change on fixed tokens")
    return {
        "rewards": rewards,
        "advantages": advantages,
        "ratios": ratios,
        "grad_norm": norm,
        "image_logp_delta": image_delta,
        "update_logp_delta": delta,
    }


def main():
    model, proc, cfg = setup()
    replay_root = os.environ.get("PHOTO_REPLAY")
    if not replay_root and os.environ.get("PHOTO_LIVE") != "1":
        raise ValueError("Select PHOTO_REPLAY or explicitly opt in to a live collection")
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if not params or any("lora_" not in name for name in params):
        raise ValueError("Only LoRA should be trainable")
    log_line("Trainable", sum(p.numel() for p in params.values()))
    optimizer = adamw_bf16_optimizer_from_args(model, cfg, [])
    collator = OfflineGRPOVLMDataCollatorWithPadding(pad_token_id=proc.tokenizer.pad_token_id, processor=proc)
    previous = None
    for step, key in enumerate(KEYS, 1):
        folder = Path(cfg.output_dir) / f"step-{step}"
        folder.mkdir(parents=True, exist_ok=False)
        before = digest(params)
        if previous and before != previous:
            raise RuntimeError("Adapter changed between update and sampling")
        metadata = {"step": step, "key": key, "before": before, "mode": "replay" if replay_root else "online"}
        log_line("Start", metadata)
        (folder / "start.json").write_text(json.dumps(metadata))
        n = cfg.gradient_accumulation_steps // 2
        if replay_root:
            episodes = replay(Path(replay_root) / folder.name, n, key)
        else:
            from online_live import collect  # noqa: PLC0415 - keyless replay has no OpenCV

            episodes = collect(model, proc, cfg, key, folder, n)
        if before != digest(params):
            raise RuntimeError("Weights changed during collection")
        stats = update(model, collator, episodes, step, optimizer, params)
        previous = digest(params)
        if previous == before:
            raise RuntimeError("No adapter change")
        model.save_pretrained(folder / "adapter")
        result = {**metadata, **stats, "after": previous}
        log_line("Updated", result)
        (folder / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    with_distributed_teardown(main)()
