# Drawing from photographs in a single continuous line

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: modal
- Team lead: @Panchangam18
- Branch of the public fork that holds the final code: pending. This pilot is private.

## What changed and why

The model first writes a continuous pen program from a gridded photograph. For revisions, it sees the route superimposed on that photograph beside the finished ink. Halo trains an attention adapter with offline GRPO. Each group contains candidates for one identical prompt. The deterministic score rewards alignment with salient contours and penalizes crowded strokes across bright, smooth surfaces. Sonnet grades likeness, defining features and craft.

## Result

On one Modal B200 the ten-step adapter scored 0.3185 against 0.3720 for base Mini. Keeping each shared draft scored 0.4264. The adapter won four of twelve matched revisions. It produced nine valid edits. Base produced twelve. Scores include all failures as zeros.

| Seed block | Base | Step 10 |
| --- | ---: | ---: |
| 12121980 | 0.3902 | 0.3323 |
| 12122080 | 0.3178 | 0.3836 |
| 12122180 | 0.4078 | 0.2395 |

## How to reproduce

Stage the frozen dataset with `python photo_ink/stage.py "$DATASET"` on the Halo image. The equivalent local-volume invocation is in the manifest.

```bash
python scripts/training/grpo/offline.py photo_ink/mini.yaml
```

Follow [the serving instructions](../human-docs/photo-ink.md) to load both arms, then run `python photo_ink/paired.py --model base --model step10`. The keyless comparison uses the same temperature, seed blocks, image prompts and token cap for both models.

## What it builds on

[Continuous-Line Art](https://github.com/Panchangam18/continuous-line-art), the Penguin pen harness, [The Met Open Access](https://www.metmuseum.org/about-the-met/policies-and-documents/open-access), torchvision DeepLabV3 masks and [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini). Tinker provided the samples and Anthropic provided training labels.

## Limits

This small object collection tests revision quality given a shared starting draft. It cannot establish general drawing ability or isolate the causal effect of the overlay.

## Acknowledgment

- Rules read and accepted by: @Panchangam18, 2026-12-05
