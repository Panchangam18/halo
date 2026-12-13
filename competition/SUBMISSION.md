# Drawing from photographs in a single continuous line

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: modal
- Team lead: @Panchangam18
- Branch of the public fork that holds the final code: pending. This pilot is private.

## What changed and why

The model first writes a continuous pen program from a gridded photograph. For revisions, it sees the route superimposed on that photograph beside the finished ink. Halo trains an attention adapter with offline GRPO. Each group contains candidates for one identical prompt. The deterministic score rewards alignment with salient contours and penalizes crowded strokes across bright, smooth surfaces. Sonnet grades likeness, defining features and craft.

The 30 updates start from base Mini. Each of the 12 revision groups includes an explicit KEEP_DRAWING completion with the original draft's exact score. Across both turns there are 72 scored responses in 24 groups. The mix is 70% deterministic and 30% Sonnet 5.5. No new judge calls were needed to add keeps.

## Result

The 30-step adapter scored 0.2955 against 0.3794 for base Mini. Keeping every draft scored 0.4264. The adapter won 5 of 12 matched comparisons, tied 0 and lost 7. It returned 9 valid replacement programs, 0 explicit keeps and 3 failed revisions. Base returned 12 valid responses. Invalid responses count as zero.

| Seed block | Base | Step 30 |
| --- | ---: | ---: |
| 12121980 | 0.3751 | 0.3190 |
| 12122080 | 0.3782 | 0.1844 |
| 12122180 | 0.3850 | 0.3831 |

## How to reproduce

Stage the frozen dataset with `python photo_ink/stage.py "$DATASET"` on the Halo image. The equivalent local-volume invocation is in the manifest.

```bash
python scripts/training/grpo/offline.py photo_ink/mini.yaml
```

Follow [the serving instructions](../human-docs/photo-ink.md) to load both arms, then run `python photo_ink/paired.py --model base --model step30`. The keyless comparison uses the same temperature, seed blocks, image prompts and token cap for both models.

## What it builds on

[Continuous-Line Art](https://github.com/Panchangam18/continuous-line-art), the Penguin pen harness, [The Met Open Access](https://www.metmuseum.org/about-the-met/policies-and-documents/open-access), torchvision DeepLabV3 masks and [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini). Tinker provided the samples and Anthropic provided training labels.

## Limits

This small object collection tests revision quality given a shared starting draft. It cannot establish general drawing ability or isolate the effects of the overlay, more steps or adding the keep option. The smooth pen renderer was introduced after grading. Pressure affects new renders, while the evaluation scores the original centerlines.

## Acknowledgment

- Rules read and accepted by: @Panchangam18, 2026-12-05
