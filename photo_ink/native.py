"""Two-turn image GSPO using Halo's trainer lifecycle and TRL's sequence objective."""

import json
import logging
import math
import os
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import torch
from datasets import Dataset
from photo_gspo import digest, replay
from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer
from trl.trainer.utils import RepeatSampler

from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import CommonScriptArguments, ModelArguments, VisionTrainingArguments
from halo.data.collators.offline_grpo import OfflineGRPOVLMDataCollatorWithPadding
from halo.entrypoints.data_setup import apply_vision_options
from halo.entrypoints.model_setup import (
    apply_prompt_completion_window,
    default_padded_attn_implementation,
    install_resolved_tokenizer,
    load_policy_model,
)
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.parallel.peft_setup import configure_adapter_training, prepare_policy_model
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.grpo.objective.advantages import compute_group_advantages

logger = logging.getLogger(__name__)


@dataclass
class PhotoArguments(VisionTrainingArguments, CommonScriptArguments):
    PROJECT_NAME: ClassVar[str] = "photo-ink"
    photo_keys: list[str] = field(default_factory=list)


@dataclass
class PhotoConfig(GRPOConfig):
    max_prompt_length: int = 8192
    compact: bool = False
    prefill_start: bool = False
    replay_legacy_ratios: bool = False
    open_response: bool = False
    clean_revision: bool = False
    retry_tied_group: bool = False


def validate_recipe(args, cfg):
    """Require a full two-turn group per update and the unfiltered sampler used by the pen."""
    n = cfg.num_generations
    if cfg.open_response and (cfg.compact or cfg.prefill_start):
        raise ValueError("Open responses require the full pen prompt without prefilling")
    if cfg.clean_revision and not cfg.open_response:
        raise ValueError("The clean revision prompt requires the full pen harness")
    if (
        cfg.world_size != 1
        or cfg.per_device_train_batch_size != 1
        or n < 2
        or cfg.gradient_accumulation_steps != 2 * n
        or cfg.steps_per_generation != 2 * n
        or cfg.num_iterations != 1
        or cfg.shuffle_dataset
        or cfg.remove_unused_columns
    ):
        raise ValueError("Use one GPU, batch size one and two accumulation slots per attempt, in photo order")
    if (
        cfg.loss_type != "grpo"
        or cfg.importance_sampling_level != "sequence"
        or cfg.beta
        or cfg.use_vllm
        or cfg.use_liger_kernel
        or cfg.temperature != 1
        or cfg.top_p != 1
        or cfg.top_k not in (0, None)
        or cfg.mask_truncated_completions
        or cfg.top_entropy_quantile != 1
        or cfg.save_only_model
    ):
        raise ValueError("Require sequence GRPO, no extra filters, reference or server, and resumable checkpoints")
    sources = json.loads(Path(args.dataset).read_text())
    training = {r["key"] for r in sources if r["split"] == "train"}
    if not args.photo_keys or not set(args.photo_keys) <= training or cfg.max_steps < 1:
        raise ValueError("Specify a nonempty list of training photo keys and positive max_steps")


def trainable(model):
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if not params or any("lora_" not in k for k in params):
        raise ValueError("Only Mini LoRA weights should be trainable")
    return params


def likelihood_inputs(row, *, legacy):
    # With exactly one update per fresh group, TRL uses the current logps detached
    # as the previous policy. Cached batched decoding can differ numerically from
    # the training forward, enough to clip a turn before the first update.
    name = "old_per_token_logps" if legacy else "sampling_per_token_logps"
    return {name: torch.tensor([row["old_logps"]], dtype=torch.float32)}


def episode_rewards(*, episodes, **kwargs):
    """Collect one terminal score per trajectory, before expanding to individual turns."""
    rewards = [reward for reward, _ in episodes]
    if not all(math.isfinite(r) and 0 <= r <= 1 for r in rewards):
        raise ValueError("Invalid terminal reward")
    return rewards


def turn_rows(episodes, step, cfg):
    """Use one advantage per pair, preserving both turns' actual sampling distributions."""
    if len(episodes) != cfg.num_generations or any(len(turns) != 2 for _, turns in episodes):
        raise ValueError("Incomplete group of two-turn episodes")
    rewards = episode_rewards(episodes=episodes)
    advantages = compute_group_advantages(rewards, "z_norm", 0.0)
    if not any(advantages):
        raise ValueError("All rewards tied. No update.")
    rows = deque()
    for adv, (_, turns) in zip(advantages, episodes, strict=True):
        for turn in turns:
            n = len(turn["completion_input_ids"])
            if (
                not 0 < n <= cfg.max_completion_length
                or n != len(turn["old_logps"])
                or not all(math.isfinite(x) and x <= 0 for x in turn["old_logps"])
                or not 0 < len(turn["prompt_input_ids"]) <= cfg.max_prompt_length
                or not turn["images"]
            ):
                raise ValueError("Missing image, invalid behavior log probabilities or token budget mismatch")
            rows.append(dict(turn, advantage=adv, group_id=step, group_size=len(episodes)))
    return rows, rewards, advantages


class PhotoRound(TrainerCallback):
    """Collect once on the trainer process, then log only updates that changed the adapter."""

    def __init__(self, trace):
        self.trace = trace
        self.rows = deque()
        self.pending = None
        self.previous = os.environ.get("PHOTO_RESUME_DIGEST")

    def begin(self, step, key, model, proc, cfg):
        if self.pending is not None or self.rows:
            raise RuntimeError("The previous trajectory batch has not been consumed")
        folder = Path(cfg.output_dir) / f"step-{step}"
        folder.mkdir(parents=True, exist_ok=False)
        before = digest(trainable(model))
        if self.previous and self.previous != before:
            raise RuntimeError("Unexpected adapter change before collection")
        metadata = {
            "key": key,
            "step": step,
            "before": before,
            "mode": "replay" if self.trace else "online",
            "ratio_baseline": "sampler" if cfg.replay_legacy_ratios else "trainer",
        }
        (folder / "start.json").write_text(json.dumps(metadata))
        logger.info("Starting photo group %s", metadata)
        if self.trace:
            recorded = json.loads((self.trace / folder.name / "start.json").read_text())
            if not cfg.replay_legacy_ratios and recorded["before"] != before:
                raise ValueError("Off-policy trace. The sampling adapter differs from the current adapter")
            episodes = replay(self.trace / folder.name, cfg.num_generations, key)
        else:
            from online_live import collect  # noqa: PLC0415 - OpenCV is optional for keyless replay

            try:
                episodes = collect(model, proc, cfg, key, folder, cfg.num_generations)
                if cfg.retry_tied_group and len(set(episode_rewards(episodes=episodes))) == 1:
                    # A tied group has no gradient. Record it intact and retry once at the same weights.
                    tied = folder / "tied"
                    tied.mkdir()
                    for i in range(cfg.num_generations):
                        (folder / f"try-{i}").rename(tied / f"try-{i}")
                    logger.warning("Tied rewards on %s, drawing a fresh group at update %s", key, step)
                    episodes = collect(model, proc, cfg, key, folder, cfg.num_generations)
            finally:
                model.train()
        if before != digest(trainable(model)):
            raise RuntimeError("Weights changed while collecting trajectories")
        self.rows, rewards, advantages = turn_rows(episodes, step, cfg)
        self.pending = {**metadata, "rewards": rewards, "advantages": advantages}

    def on_step_end(self, args, state, control, model, **kwargs):
        if not self.pending or self.rows or state.global_step != self.pending["step"]:
            raise RuntimeError("Each optimizer step must consume exactly one complete photo group")
        self.previous = digest(trainable(model))
        if self.previous == self.pending["before"]:
            raise RuntimeError("Optimizer step did not change the adapter")
        result = {**self.pending, "after": self.previous}
        logger.info("Photo update %s", result)
        folder = Path(args.output_dir) / f"step-{state.global_step}"
        (folder / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        self.pending = None


class PhotoGRPOTrainer(DistributedTrainerMixin, GRPOTrainer):
    """Run one synchronous image group per optimizer step without a serving engine."""

    POLICY_GRADIENT_LOSS = True
    PP_REFUSAL = "In-process Mini sampling requires the entire model on one GPU"

    def __init__(self, *, rounds, **kwargs):
        self.rounds = rounds
        kwargs = self._init_distributed_config(kwargs, training_args=kwargs["args"])
        super().__init__(reward_funcs=[episode_rewards], **kwargs)
        self._configure_distributed_modes()
        self.collate_turn = OfflineGRPOVLMDataCollatorWithPadding(
            pad_token_id=self.processing_class.tokenizer.pad_token_id, processor=self.processing_class
        )
        self.add_callback(rounds)

    def _get_train_sampler(self, dataset=None):
        # TRL loads a generation batch at every microstep. All its slots belong to one photo.
        return RepeatSampler(
            self.train_dataset if dataset is None else dataset,
            mini_repeat_count=self.args.generation_batch_size,
            batch_size=1,
            repeat_count=self.args.steps_per_generation,
            shuffle=False,
            seed=self.args.seed,
        )

    def _prepare_inputs(self, generation_batch):
        if not self.model.training:
            raise ValueError("Use online_eval.py for held-out generation")
        key = generation_batch[0]["key"]
        if any(r["key"] != key for r in generation_batch):
            raise ValueError("Different photo keys in a generation batch")
        step = self.state.global_step + 1
        if self.rounds.pending is None:
            self.rounds.begin(step, key, self.model, self.processing_class, self.args)
            rewards = self.rounds.pending["rewards"]
            self._metrics["train"]["reward"].append(sum(rewards) / len(rewards))
        if self.rounds.pending["step"] != step or self.rounds.pending["key"] != key or not self.rounds.rows:
            raise RuntimeError("Photo group changed inside gradient accumulation")
        row = self.rounds.rows.popleft()
        batch = self.collate_turn([row])
        return self._prepare_input(
            {
                "prompt_ids": batch["prompt_input_ids"],
                "prompt_mask": batch["prompt_attention_mask"],
                "completion_ids": batch["completion_input_ids"],
                "completion_mask": batch["completion_attention_mask"],
                "advantages": batch["advantage"],
                **likelihood_inputs(row, legacy=self.args.replay_legacy_ratios),
                "num_images": [len(row["images"])],
                **batch["vision_inputs"],
            }
        )


def main():
    trace = os.environ.get("PHOTO_REPLAY")
    if bool(trace) == (os.environ.get("PHOTO_LIVE") == "1"):
        raise ValueError("Choose exactly one of PHOTO_REPLAY or PHOTO_LIVE=1")
    args, cfg, mc, dist = parse_script_args(PhotoArguments, PhotoConfig, ModelArguments, ParallelismArguments)
    if cfg.replay_legacy_ratios and not trace:
        raise ValueError("The historical sampler ratio is only available for replay")
    validate_recipe(args, cfg)
    context = init_training_script(args, cfg, mc, dist, script_prefix="photo-native", trainer_cls=PhotoGRPOTrainer)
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
    callbacks = configure_balancing_and_build_callbacks(args, cfg, model, context, multimodal_rows=True)
    model, _ = prepare_policy_model(model, adapter, cfg, disable_dropout=True)
    proc.tokenizer.padding_side = "left"
    trainer = PhotoGRPOTrainer(
        model=model,
        args=cfg,
        processing_class=proc,
        train_dataset=Dataset.from_dict({"key": args.photo_keys}),
        callbacks=callbacks,
        rounds=PhotoRound(Path(trace) if trace else None),
        **distributed_trainer_kwargs(args, context.parallelism_config, dataset_presharded=False),
    )
    run_trainer(trainer, context, method_name="Two-turn photo GSPO")
    if trainer.state.global_step != cfg.max_steps:
        raise RuntimeError("Training ended before the requested update count")


if __name__ == "__main__":
    with_distributed_teardown(main)()
