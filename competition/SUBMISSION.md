# Drawing photographs in one continuous line

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini (revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9)
- Best-use tracks: modal, lovable (demo page: https://reference-line-art.lovable.app)
- Team lead: @Panchangam18
- Branch of the public fork that holds the final code: `submission` on [Panchangam18/halo](https://github.com/Panchangam18/halo/tree/submission)
- Writeup: https://huggingface.co/spaces/madpanch/reference-line-art · Adapter: https://huggingface.co/madpanch/reference-line-art · Dataset: https://huggingface.co/datasets/madpanch/reference-line-art · Post: https://x.com/madpanch/status/2132378717494427787

## What changed and why

Mini gets a gridded photograph and writes a pen program that draws it in a single continuous line. It then sees its own route overlaid on the photo beside the finished ink, and either keeps the draft (`KEEP_DRAWING`) or rewrites it. Two turns, one drawing.

`photo_ink/` adds a native online trainer on Halo and TRL (`photo_ink/native.py`, `photo_gspo.py`, `photo_turns.py`). For each update the current policy samples four fresh attempts on one training photo, the pen renders them, and the final drawing is rewarded 70% by a deterministic contour score against archived edge targets and 30% by a Sonnet grade of likeness, details and craft. The four rewards are normalized as a group, each attempt's advantage goes to both of its turns, and the loss uses a sequence-level ratio (GSPO). A rank-16 LoRA on the text attention is trained from base Mini, up to 6,144 tokens per turn, over ten Met Open Access photographs. `photo_ink/run_state.py` makes the long run resumable and checks the adapter fingerprint at every step; `photo_ink/online_modal.py` launches training and the keyless paired eval on Modal.

The 50-update run (`photo-native-1797148204`) hit its 78,000 s compute window after update 40. The submitted adapter is its checkpoint 30. I chose it after evaluating checkpoints 10, 20, 30 and 40 on the held-out photos; all four are reported below.

## Result

Mean contour score of the final drawing on four held-out photographs (met_003, met_031, met_064, met_085), three seed blocks of four episodes each, same code and recipe for every row. Invalid, fallback or token-limited episodes score 0. No judge or API key at eval.

| Checkpoint | Mean (12 episodes) | Seed 12121980 | Seed 12122080 | Seed 12122180 | Valid | Pairs won / lost vs base |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Mini | 0.3719 | 0.4198 | 0.3752 | 0.3206 | 11/12 | |
| Update 10 | 0.3708 | 0.3501 | 0.3195 | 0.4426 | 11/12 | 5 / 7 |
| Update 20 | 0.3151 | 0.2820 | 0.3442 | 0.3191 | 9/12 | 3 / 8 |
| **Update 30 (submitted)** | **0.4245** | 0.4208 | 0.4321 | 0.4205 | 12/12 | 8 / 4 |
| Update 40 (last) | 0.3413 | 0.2923 | 0.3317 | 0.3998 | 11/12 | 2 / 10 |

Update 30 is the only checkpoint above base: +0.053, ahead on all three seed blocks, and valid every time. I picked it after seeing these scores, on the same four photos, so this number is optimistic. The curve goes down, up and down again, the paired difference to base has a standard error of 0.0415, and on the 11 pairs where both sides drew something valid the gap is 0.018. The last checkpoint scored below base. I read this as no established improvement, with one checkpoint worth testing on more photos. Reports are in `photo_ink/eval_curve/` and `photo_ink/eval40/`.

An earlier offline-GRPO pilot (30 steps) scored 0.2955 against 0.3794 for base on the same photos and lost 7 of 12 pairs. That result led to training online on fresh samples instead.

## How to reproduce

From the root of this branch in the `halo:blackwell-1.3.1` image, with `opencv-python-headless` available and `$DATA` holding the published dataset:

```bash
# Evaluate one model on all three seeds (MODEL=base, or the adapter's Hub ID)
for SEED in 12121980 12122080 12122180; do PYTHONPATH="$PWD" python photo_ink/online_eval.py --recipe photo_ink/native_6144.yaml --data "$DATA/eval.parquet" --model "$MODEL" --seed "$SEED" --output "/tmp/photo-ink-eval/$(basename "$MODEL")-$SEED.json"; done

# Replay a recorded update without a judge (recomputes gradients from the saved trace)
PHOTO_REPLAY="$DATA/trace" PYTHONPATH="$PWD" python photo_ink/native.py "$DATA/native.yaml" --max_steps=1 --output_dir=/tmp/ink-replay
```

Live training reruns the whole online run: `INK_RUN="$DATA" PYTHONPATH="$PWD" modal run --detach photo_ink/online_modal.py --launch --native --original --steps 50 --eval-file "$DATA/eval.parquet"`. It needs a Modal account, the pinned Mini snapshot on a Modal Volume and an Anthropic key for the Sonnet share of the reward. [human-docs/photo-online.md](../human-docs/photo-online.md) has the details.

## What it builds on

[Continuous-Line Art](https://github.com/Panchangam18/continuous-line-art) and its Penguin pen harness, [The Met Open Access](https://www.metmuseum.org/about-the-met/policies-and-documents/open-access) images, torchvision DeepLabV3 foreground masks, [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and [GSPO](https://arxiv.org/abs/2507.18071). Training ran on Modal; Anthropic's Sonnet provided 30% of the training reward and none of the eval.

## Limits

Four held-out photographs and three seeds, one training run, no repeats: 12 episodes per arm cannot separate a small effect from sampling noise. The ten training photos are all museum objects. The eval score measures contour fidelity, not human preference, and does not include the Sonnet part of the training reward. The run stopped at update 40 of 50. With one update per fresh group the sequence ratio is 1, so this is effectively length-normalized policy gradient; no benefit over GRPO is claimed. No general-capability regression check was run.

## Acknowledgment

- Rules read and accepted by: @Panchangam18, 2026-12-05
