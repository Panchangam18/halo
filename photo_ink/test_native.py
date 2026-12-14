"""Regression checks for the photo bridge into the Halo and TRL trainer."""

from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch
from photo_gspo import gspo
from trl import GRPOTrainer


def loss_case(advantage, shift):
    # Opposing token shifts catch accidental token-level clipping. The third token is padding.
    old = torch.tensor([[-1.0, -2.0, -1.0]])
    logps = (old + torch.tensor([[0.2 + shift, -0.2 + shift, -1.0]])).requires_grad_()
    ids = torch.tensor([[1, 2, 0]])
    mask = torch.tensor([[1, 1, 0]])
    batch = {
        "prompt_ids": ids[:, :1],
        "prompt_mask": mask[:, :1],
        "completion_ids": ids,
        "completion_mask": mask,
        "advantages": torch.tensor([advantage]),
        "old_per_token_logps": old,
    }
    config = SimpleNamespace(
        args=SimpleNamespace(delta=None),
        model=SimpleNamespace(training=True),
        importance_sampling_level="sequence",
        loss_type="grpo",
        epsilon_low=0.005,
        epsilon_high=0.005,
        beta=0.0,
        aux_loss_enabled=False,
        top_entropy_quantile=1.0,
        use_vllm=False,
        off_policy_mask_threshold=None,
        current_gradient_accumulation_steps=8,
        _entropy_bonus_enabled=False,
        use_adaptive_entropy=False,
        _metrics={"train": defaultdict(list)},
        accelerator=SimpleNamespace(reduce=lambda x, **kwargs: x, gather=lambda x: x, num_processes=1),
        _get_per_token_logps_and_entropies=lambda *a, **kw: (logps, torch.zeros_like(logps), None),
    )
    return config, batch, logps


@pytest.mark.parametrize("advantage", [1.5, -0.5])
@pytest.mark.parametrize("shift", [0.04, 0.0, -0.04])
def test_trl_sequence_loss_and_gradient(advantage, shift):
    config, batch, logps = loss_case(advantage, shift)
    old = batch["old_per_token_logps"]
    actual = GRPOTrainer._compute_loss(config, None, batch)
    expected = gspo(logps[0, :2], old[0, :2], advantage)[0] / 8
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, logps)[0], torch.autograd.grad(expected, logps)[0])


@pytest.fixture
def bridge():
    pytest.importorskip("triton")
    import native  # noqa: PLC0415 - Halo distributed imports require the training image

    return native


@pytest.mark.parametrize(("advantage", "shift"), [(1.5, 0.04), (-0.5, -0.04)])
def test_on_policy_gradient_survives_sampler_drift(bridge, advantage, shift):
    config, batch, logps = loss_case(advantage, shift)
    row = {"old_logps": batch.pop("old_per_token_logps")[0].tolist()}
    historical = GRPOTrainer._compute_loss(config, None, {**batch, **bridge.likelihood_inputs(row, legacy=True)})
    assert torch.autograd.grad(historical, logps)[0].count_nonzero() == 0
    corrected = GRPOTrainer._compute_loss(config, None, {**batch, **bridge.likelihood_inputs(row, legacy=False)})
    expected = torch.tensor([[-advantage / 16, -advantage / 16, 0.0]])
    torch.testing.assert_close(torch.autograd.grad(corrected, logps)[0], expected)
    assert config._metrics["train"]["clip_ratio/region_mean"] == [1.0, 0.0]


def test_replay_rejects_stale_policy_before_loading_turns(bridge, tmp_path):
    trace = tmp_path / "trace"
    (trace / "step-2").mkdir(parents=True)
    (trace / "step-2" / "start.json").write_text('{"before":"different"}')
    model = torch.nn.Module()
    model.register_parameter("lora_A", torch.nn.Parameter(torch.ones(1)))
    cfg = SimpleNamespace(output_dir=tmp_path / "output", replay_legacy_ratios=False)
    with pytest.raises(ValueError, match="Off-policy trace"):
        bridge.PhotoRound(trace).begin(2, "met_043", model, None, cfg)


def trajectory(reward):
    def turn(token):
        return {"images": [object()], "completion_input_ids": [token], "old_logps": [-0.5], "prompt_input_ids": [4]}

    return reward, [turn(1), turn(2)]


def test_pair_advantages_and_rejected_groups(bridge):
    cfg = SimpleNamespace(num_generations=2, max_prompt_length=1, max_completion_length=1)
    episodes = [trajectory(0), trajectory(0.5)]
    rows, rewards, adv = bridge.turn_rows(episodes, 3, cfg)
    assert [r["advantage"] for r in rows] == [adv[0], adv[0], adv[1], adv[1]]
    assert [r["completion_input_ids"] for r in rows] == [[1], [2], [1], [2]]
    assert rewards == [0, 0.5] and adv[0] < 0 < adv[1]
    with pytest.raises(ValueError, match="tied"):
        bridge.turn_rows([trajectory(0)] * 2, 3, cfg)
    with pytest.raises(ValueError, match="Incomplete"):
        bridge.turn_rows(episodes[:1], 3, cfg)
    with pytest.raises(ValueError, match="Invalid terminal"):
        bridge.turn_rows([trajectory(float("nan")), trajectory(1)], 3, cfg)
    episodes[1][1][0]["old_logps"] = []
    with pytest.raises(ValueError, match="log probabilities"):
        bridge.turn_rows(episodes, 3, cfg)


def test_tied_group_retry_is_whole_and_on_policy(bridge, tmp_path, monkeypatch):
    import online_live  # noqa: PLC0415 - optional training image

    model = torch.nn.Module()
    model.register_parameter("lora_A", torch.nn.Parameter(torch.ones(1)))
    cfg = SimpleNamespace(
        output_dir=tmp_path,
        replay_legacy_ratios=False,
        num_generations=2,
        retry_tied_group=True,
        max_prompt_length=1,
        max_completion_length=1,
    )
    calls = []

    def collect(policy, proc, args, key, folder, n):
        calls.append((key, bridge.digest(bridge.trainable(policy))))
        for i in range(n):
            (folder / f"try-{i}").mkdir()
        return [trajectory(0.2), trajectory(0.2 if len(calls) == 1 else 0.4)]

    monkeypatch.setattr(online_live, "collect", collect)
    group = bridge.PhotoRound(None)
    group.begin(1, "met_029", model, None, cfg)
    assert len(calls) == 2 and calls[0] == calls[1]
    assert (tmp_path / "step-1/tied/try-1").is_dir()
    assert len(group.rows) == 4 and group.pending["rewards"] == [0.2, 0.4]


def test_one_photo_per_accumulation_window(bridge):
    cfg = SimpleNamespace(generation_batch_size=8, steps_per_generation=8, seed=123)
    trainer = SimpleNamespace(args=cfg, train_dataset=["a", "b"])
    indices = list(bridge.PhotoGRPOTrainer._get_train_sampler(trainer))
    assert indices == [0] * 64 + [1] * 64
