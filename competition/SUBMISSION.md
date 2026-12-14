# Drawing photographs in one continuous line

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini (revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9)
- Best-use tracks: modal
- Team lead: @Panchangam18
- Branch of the public fork that holds the final code: `submission` on [Panchangam18/halo](https://github.com/Panchangam18/halo/tree/submission)
- Writeup: https://huggingface.co/spaces/madpanch/photo-line-art · Adapter: https://huggingface.co/madpanch/inkling-2-mini-photo-line-art · Dataset: https://huggingface.co/datasets/madpanch/photo-line-art-met · Post: {{X_POST_URL}}

## What changed and why

Mini gets a gridded photograph and writes a pen program that draws it in a single continuous line. It then sees its own route overlaid on the photo beside the finished ink, and either keeps the draft (`KEEP_DRAWING`) or rewrites it. Two turns, one drawing.

`photo_ink/` adds a native online trainer on Halo and TRL (`photo_ink/native.py`, `photo_gspo.py`, `photo_turns.py`). For each update the current policy samples four fresh attempts on one training photo, the pen renders them, and the final drawing is rewarded 70% by a deterministic contour score against archived edge targets and 30% by a Sonnet grade of likeness, details and craft. The four rewards are normalized as a group, each attempt's advantage goes to both of its turns, and the loss uses a sequence-level ratio (GSPO). A rank-16 LoRA on the text attention is trained from base Mini, up to 6,144 tokens per turn, over ten Met Open Access photographs. `photo_ink/run_state.py` makes the long run resumable and checks the adapter fingerprint at every step; `photo_ink/online_modal.py` launches training and the keyless paired eval on Modal.

The 50-update run (`photo-native-1797148204`) hit its 78,000 s compute window after update 40, so the submitted adapter is checkpoint-40.

## Result

Mean contour score of the final drawing on four held-out photographs (met_003, met_031, met_064, met_085), base Mini vs the step-40 adapter, same GPU and seed for both. Each seed block is four episodes; invalid, fallback or token-limited episodes score 0. No judge or API key at eval.

| Seed block | Base Mini | Step 40 |
| --- | ---: | ---: |
| 12121980 | 0.4198 | 0.2923 |
| 12122080 | 0.3752 | 0.3317 |
| 12122180 | 0.3206 | 0.3998 |
| **Mean (12 episodes)** | **0.3719** | **0.3413** |

Valid final drawings: base 11/12, step 40 11/12. Paired by photo and seed, step 40 won 2, lost 10 and tied 0.

The adapter did not beat base Mini. It scored 0.031 lower on average and was ahead on one seed block of three. Its first drafts scored lower than base's (0.2701 against 0.3618) and the revision turn recovered most of that gap. With 12 episodes per arm this difference is within sampling noise, so the honest reading is no measured improvement. The per-seed reports and the paired summary are in `photo_ink/eval40/`.

An earlier offline-GRPO pilot (30 steps) scored 0.2955 against 0.3794 for base on the same photos and lost 7 of 12 pairs. That result led to training online on fresh samples instead.

## How to reproduce

From the root of this branch in the `halo:blackwell-1.3.1` image, with `opencv-python-headless` available and `$DATA` holding the published dataset:

```bash
# Evaluate one model on all three seeds (MODEL=base, or the adapter's Hub ID)
for SEED in 12121980 12122080 12122180; do PYTHONPATH="$PWD" python photo_ink/online_eval.py --recipe photo_ink/native_6144.yaml --data "$DATA/eval.parquet" --model "$MODEL" --seed "$SEED" --output "/tmp/photo-ink-eval/$(basename "$MODEL")-$SEED.json"; done

# Replay a recorded update without a judge (recomputes gradients from the saved trace)
PHOTO_REPLAY="$DATA/trace" PYTHONPATH="$PWD" python photo_ink/native.py "$DATA/native.yaml" --max_steps=1 --output_dir=/tmp/ink-replay
```

Live training reruns the whole online run: `modal run --detach photo_ink/online_modal.py --launch --native --original --steps 50 --eval-file "$DATA/eval.parquet"`. It needs a Modal account, the pinned Mini snapshot on a Modal Volume and an Anthropic key for the Sonnet share of the reward. [human-docs/photo-online.md](../human-docs/photo-online.md) has the details.

## What it builds on

[Continuous-Line Art](https://github.com/Panchangam18/continuous-line-art) and its Penguin pen harness, [The Met Open Access](https://www.metmuseum.org/about-the-met/policies-and-documents/open-access) images, torchvision DeepLabV3 foreground masks, [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and [GSPO](https://arxiv.org/abs/2507.18071). Training ran on Modal; Anthropic's Sonnet provided 30% of the training reward and none of the eval.

## Limits

Four held-out photographs and three seeds, one training run, no repeats: 12 episodes per arm cannot separate a small effect from sampling noise. The ten training photos are all museum objects. The eval score measures contour fidelity, not human preference, and does not include the Sonnet part of the training reward. The run stopped at update 40 of 50. With one update per fresh group the sequence ratio is 1, so this is effectively length-normalized policy gradient; no benefit over GRPO is claimed. No general-capability regression check was run.

## Acknowledgment

- Rules read and accepted by: @Panchangam18, 2026-12-05
