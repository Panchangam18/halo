# Online two-turn continuous line art

This private experiment targets the Halo competition's Thinking Machines post-training track (`ft-inkling`). The competition manifest still describes the separate 30-step offline experiment. The pilot runs below test whether an image policy can learn from fresh drawings on one GPU.

## Native trainer

The entrypoint `photo_ink/native.py` extends Halo's `DistributedTrainerMixin` and TRL's `GRPOTrainer`. The same Inkling-2-Mini policy samples and trains. Halo loads the pinned model, prepares rank-16 LoRA, collates image prompts, normalizes rewards, builds AdamWBF16 and runs the trainer with resumable checkpoints. TRL computes the sequence-level importance ratios, loss, backward pass and clipping statistics. This entrypoint uses a custom image collector. It leaves Halo's standard online and environmental entrypoints unchanged. It uses neither a serving engine nor Tinker.

One accumulated step contains four attempts on one photo, in the order draft 1, edit 1, through draft 4, edit 4. The sampler repeats a photo key for each slot in TRL's generation batch. The trainer collects the four attempts together once at the beginning of the step. Image pixels, prompt and generated token IDs and sampled log probabilities are recorded before the first backward pass. Only completion tokens receive loss. The renderer and judge run outside the gradient calculation. Each group records the trainable parameter hash before sampling and after optimization. Training stops on missing log probabilities, malformed groups, a uniform reward or an unchanged adapter.

## Live training

Use the competition checkout on a single B200. The launcher expects the pinned weights, output volume and Anthropic secret named in the launcher. Provide the training JPEGs and masks from the photo dataset under `$INK_RUN/photos`. From the checkout root run

```bash
export INK_RUN=/path/to/dataset
modal run --detach photo_ink/online_modal.py --launch --native --compact --steps 10 --prefill
```

The first launch, `photo-native-1797141914`, was stopped during the second group. All eight drafts attempted imports and missed the inspection overlay. The `--prefill` option supplies the opening Python fence and `pen.start(` in the prompt for new drawings and syntax repairs. The policy chooses all coordinates and pressure values. A valid draft still gets an unconstrained choice to keep or replace it. The trace stores the supplied text in `prefill` and the full executable reply in `text`. Completion IDs, log probabilities and the training loss cover only the model-generated continuation. The evaluator gets the same setting from the saved recipe.

Replacement run `photo-native-1797142117` starts from the pinned base Mini and uses ten training photographs in a fixed order. It excludes the four evaluation keys and two of the training keys, including the other Century Vase. The launcher checks the file hashes for every JPEG and mask before it sends them. Each update gets a resumable checkpoint. Omitting `--steps 10` selects the two-update smoke test.

The corrected compact prompt shows only `pen.start` and `pen.curve_to`. The pen accepts an endpoint either in the waypoint list or as a separate pair, including a one-element list containing a pair. A numeric second argument still means pressure. All forms use the same interpolation and continuous pressure renderer. The expanded syntax and prompt change both training and evaluation. Re-evaluate base Mini under this version for a paired comparison. Use the archived code to reproduce earlier evaluation scores.

The live image uses the Halo 1.3.1 Blackwell image with OpenCV for training data preparation and scoring. Each update uses one training photograph and four independent attempts. The model gets a grid, draws, inspects its own overlay or error, and can keep or replace the script. The sampling prefix requests minimal effort and prefills the answer channel. Temperature is 1. The native pilots use `--compact`, which requests at most six pen commands and caps each response at 384 tokens. The launcher saves the effective recipe with the run. Omitting `--compact` uses the longer 768-token prompt condition. Omitting `--native` selects the original manual loop. These conditions must be reported separately.

Each complete valid final drawing is compared with its own photo. The reward is 70% geometry and 30% Sonnet 5.5. Geometry scores agreement in both position and direction with prominent inner and outer edges and discounts excess retracing, crossings, length and ink in bright open areas. The judge sees the final rendered ink and the reference and averages likeness, detail and craft. Written text, a failed episode or either turn hitting the cap earns zero. A failed edit that falls back to a valid draft incurs a 0.15 penalty, floored at zero. An explicit keep has no penalty. Duplicate requests can reuse the identical image pair's grade. A completely tied group stops the probe.

Halo normalizes four terminal rewards together. Each attempt assigns that advantage to both sampled turns. The sequence importance ratio is the exponential of the mean change in log probability across generated tokens, including the stop token when present. The native trainer takes exactly one update per fresh group. In this setting TRL uses its own detached forward probabilities as the denominator. The ratio is one before backward, so the 0.005 clipping margin should never bind. The gradient equals that of a length-normalized policy gradient on each turn. Generation log probabilities remain available for auditing. A replay now checks the adapter fingerprint against each group before applying this rule. Each turn contributes one eighth of the update. It uses no reference KL. The first turn's text in the second prompt carries no additional loss. See [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071). One update per batch gives little basis for claiming a benefit over GRPO.

## Fresh start with the original drawing instructions

To run the single-update comparison from the pinned base, use a new output directory and the first training photo, `met_029`, exactly as in the compact experiment. The Modal entrypoint creates the output directory. Supply the same training images through `INK_RUN`.

```bash
modal run --detach photo_ink/online_modal.py --launch --native --original --steps 1
```

The saved recipe sets `open_response: true`, `compact: false`, `prefill_start: false` and `max_completion_length: 4096`. It starts with a fresh rank-16 adapter and optimizer. Each of four attempts gets its own second turn. This keeps the online credit assignment even though the earlier data collection script chose a usable draft before sampling multiple edits.

The policy receives the original pen instructions and a gridded reference. It chooses when to begin the answer, using the same 0.1 effort setting and end-of-sampling token as the original sampler. The 4,096-token limit includes planning. Only complete visible messages reach the pen and the next turn. The trainer records all sampled IDs and their probabilities. A successful draft gets the original route overlay with the current smooth pressure rendering on the right. The same overlay requires `opencv-python-headless==4.13.0.92` for evaluation in the training image. Each fresh launch has its own training-only judge ledger. This probe limits Sonnet reservations to $0.10, the trainer process to 2,330 seconds and the Modal function to 2,400 seconds.

The sampled drawings in step one measure the base policy under the chosen harness. A claim about learning requires separate fresh evaluation of the base and adapter with the same harness.

The fresh probe (`photo-native-1797144882`) used the same initial adapter fingerprint and first training image as the compact ten-step run. All four drafts and all four edits completed. The draft batch took 496.22 seconds, the edits took 434.85 seconds and the training step took 959.02 seconds in total. The process including model setup ran for 989.8 seconds. The four Sonnet usage records totalled $0.00849. A separate CPU check in the training image reconstructed each overlay, final PNG, request digest and reward exactly without calling Sonnet again. On macOS, OpenCV 4.13.0.92 reproduced the final ink exactly but a few overlay channel values differed by one. Use the saved images for replay.

| First training group on Figure of a Bird | Mean draft geometry | Mean final geometry | Mean Sonnet | Mean reward |
| --- | ---: | ---: | ---: | ---: |
| Compact | 0.3149 | 0.2694 | 0.2933 | 0.2766 |
| Original instructions, smooth pressure | 0.2883 | 0.3430 | 0.4175 | 0.3654 |

Each row averages four attempts before its first optimizer step. The restored harness improved the revisions on this example, but the subject remained ambiguous and one revision introduced 20 crossings. A different OpenCV release rendered the grid in the earlier Tinker study. These two Halo batches share identical gridded input pixels.

### Ten updates with the full pen harness

The ten-update run starts from base Mini with the same seed, optimization settings and drawing budget as the one-update probe. It uses the same ten training subjects as the compact run and writes a resumable checkpoint after every update. The effective YAML sets `open_response`, `clean_revision` and `retry_tied_group` to true. Use the held-out Parquet from a packed review directory. It contains one gridded image per test subject, the subject key and the scoring targets.

```bash
modal run --detach photo_ink/online_modal.py --launch --native --original --steps 10 --eval-file "$DATA/eval.parquet"
```

Only an inspection following a valid draft adds this instruction to both training and evaluation.

> Check the overlay for hatching or zigzags across bright areas. Remove any that don't follow a visible contour.

If four rewards tie, the collector keeps the entire group under `step-N/tied` and draws four new attempts on the same photograph at unchanged weights. A second tie stops training. Only the group used for the update enters the replay set. The live run archives both. The training process has a 20,850-second limit, and the total judge reservation limit is $0.25.

The remote coordinator gives the training worker only the training photos and masks. After checking all ten updates and the adapter history, it starts a separate evaluation worker for each of three fixed seeds. Each worker compares base Mini and checkpoint 10 on the same GPU with the same recipe and four held-out photos. Each policy generates its own draft and edit. Evaluation uses no model or judge API key. The per-seed process budget is 3,630 seconds for both arms together. Reports go under `heldout/<seed>/` on the run volume.

### Fifty updates with 6,144 tokens per turn

The 4,096-token experiment was stopped during its second revision batch. Its first checkpoint is separate. Run `photo-native-1797148204` starts from base Mini. It gives both drafts and edits up to 6,144 tokens including planning, in training and evaluation. All prompts, the pen, the overlay, the four attempts per update and the 70/30 reward match the ten-update recipe. The ten subjects repeat in order for five passes. Every visit samples new drawings with the current policy.

```bash
modal run --detach photo_ink/online_modal.py --launch --native --original --steps 50 --eval-file "$DATA/eval.parquet"
```

The training window is 78,000 seconds from run creation. The Sonnet ledger permits at most $1 including outstanding reservations. A reissued training call for the same run verifies the inputs, recipe and saved history, moves incomplete work into `interrupted/` and resumes at the last complete checkpoint. It checks the restored adapter fingerprint before the next group. Running the launch command again creates a new experiment.

After all fifty updates pass the history check, three workers compare base Mini with checkpoint 50 on the four held-out photographs at the same seeds as above. Each pair has 4,800 seconds. Evaluation uses the deterministic score and independent fresh drafts and edits for each model. Training and evaluation reports use separate metrics.

### Compact held-out comparison

The compact ten-step run and base Mini generated drafts and revisions independently on the four test photographs at seeds 12121980, 12122080 and 12122180. Both used the compact prompt, 384 tokens and the same pen prefix. Each model had 12 attempts. The scores below use deterministic geometry with zero credit for an invalid final edit or either turn reaching the limit. No Sonnet calls were made in this evaluation.

| Model | Draft mean | Final mean | Valid finals | Final mean on seven jointly valid pairs |
| --- | ---: | ---: | ---: | ---: |
| Base Mini | 0.2430 | 0.1933 | 8/12 | 0.2909 |
| Compact step 10 | 0.2227 | 0.2259 | 10/12 | 0.2889 |

The net gain came from pairs where at least one attempt failed. The seven jointly valid pairs are a descriptive subset and provide little evidence about contour improvement. The four subjects are too few to estimate performance on a broader population.

## Reproduce updates from the recorded training set

The packer takes a completed live directory, the previous four-photo evaluation Parquet and a new output path. It separates raw training examples and the adapter, strips the historical draft and revision observation from evaluation, and excludes the API ledger, keys and checkpoints from the dataset. Nothing is uploaded.

```bash
export PYTHONPATH="$PWD"
python photo_ink/pack_online.py "$RUN" "$OLD_EVAL" /tmp/ink-review
export DATA=/tmp/ink-review/dataset
PHOTO_REPLAY="$DATA/trace" python photo_ink/native.py "$DATA/native.yaml" --output_dir=/tmp/ink-replay
PHOTO_REPLAY="$DATA/trace" python photo_ink/native.py "$DATA/native.yaml" --resume_from_checkpoint=/tmp/ink-replay/checkpoint-1 --output_dir=/tmp/ink-resumed
```

The second command is an optional restart test. Compare the final `step-<number>/result.json` across the two output directories, including both parameter hashes. Use a fresh output directory for each process. For an older manual-loop bundle, use `photo_ink/online.py` and the packaged `online.yaml` for replay. A local pinned Mini snapshot can be supplied with `--model_name_or_path`. Replay uses saved training inputs, generated tokens, behavior log probabilities and grades. It recomputes the gradients and the optimizer steps without a paid judge. It does not claim to regenerate the online samples. The model produced by the live command is the source of the adapter.

## Evaluate from scratch

From the checkout root in the Halo Blackwell 1.3.1 image with opencv-python-headless==4.13.0.92 installed, run this command for each model and seed. Set `MODEL` to `base` or the adapter directory or Hub ID. Use a distinct output path each time. The evaluator reads the effective `native.yaml` beside the evaluation file. Pass `--recipe` to supply that path explicitly. For a manual-loop bundle, use `--compact` only for the compact condition.

```bash
PYTHONPATH="$PWD" python photo_ink/online_eval.py --data "$DATA/eval.parquet" --model "$MODEL" --seed "$SEED" --output "$OUTPUT"
```

The policy receives only the held-out gridded photo and its own first response and observation. It never sees the scoring targets. Compact mode uses the same Pillow overlay during training and evaluation. The open-response recipe uses the same OpenCV overlay in both. Historical 768-token pilots used OpenCV for live training and Pillow for evaluation. The score uses the archived edge targets with exact nearest-point distances. It counts invalid edits, fallbacks and truncated episodes as zero. Report the draft and terminal scores and validity rates separately. The three paired seeds for comparison with the previous study are 12121980, 12122080 and 12122180. Four photos are too few to establish generalization.

## Native two-step pilot before the ratio fix

Run `photo-native-1797140943` used one Modal B200 for 232.1 seconds inside the live launcher. Mini sampled four attempts on the bird and then four on the celery vase. Step two began with step one's exact updated LoRA fingerprint. The gradient norms were 0.3370 and 0.1760. The trainer wrote an adapter, optimizer, scheduler, RNG and trainer state at each step. The adapter contained 7,716,864 trainable parameters.

| Photo | Valid final drawings | Rewards by attempt | Mean score on valid drafts | Mean score after revision |
| --- | ---: | --- | ---: | ---: |
| Figure of a Bird | 4/4 | 0.236, 0.260, 0.362, 0.261 | 0.3217 | 0.2930 |
| Celery Vase | 2/4 | 0.321, 0.337, 0, 0 | 0.3312 | 0.3226 |

The last two columns compare the geometry scores of six completed pairs. Two revisions improved geometry and four made it worse. No attempt chose `KEEP_DRAWING`. One vase repair passed width twice to a curve, and the other tried importing a drawing library. Only one of the eight drafts hit the cap. The shorter prompt appears promising for getting complete drawings. A single run with changes to the prompt, token limit and trainer cannot isolate the cause.

An independent audit rebuilt the prompts, observations, token IDs and rewards from the live traces, rendered the drawings and checked each billed request against the cached response. Six Sonnet calls used 4,740 input tokens and 319 output tokens. No evaluation samples went to the judge.

A keyless replay took 129.6 seconds using the base commit's Halo sources plus the photo code in a stock 1.3.1 image, with a cached Mini snapshot. It reproduced all 240 adapter tensors, both steps' input and output hashes, and every advantage and reward exactly. For the restart check, the native trainer processed the earlier long-prompt traces. A separate process resumed at checkpoint 1, sampled no fresh data and reached the identical native step-2 hash. The native trainer kept LoRA in BF16. The manual pilot used FP32 adapters and different kernels, so its hashes differ.

### Held-out check before the fix

On seed 12121980, Mini and the live adapter each drew the same four unseen subjects once. Mini averaged 0.2621 on drafts and 0.2425 on final drawings. The adapter averaged 0.0563 on drafts and 0.1596 on final drawings. Three adapter drafts failed to call the pen correctly. Two were repaired. Both policies finished three valid pairs and won two final comparisons each. This one-seed check cannot establish improvement or identify the cause of the gap.

### Sampling and training probabilities

The first native pilot used batched cached sampling probabilities as the denominator of the sequence importance ratio. The training forward recomputed probabilities on a single unpadded row. The difference triggered low clipping on three turns in the first update and two in the second. Under a negative advantage this sets the policy gradient to zero. A reproducible replay of that run also reproduces the bug.

New live runs use the single-update TRL baseline described above. To reproduce the historical adapter from the current checkout, append `--replay_legacy_ratios=true` to both replay commands. The archived pilot source in the private review ZIP predates the fix and already implements its historical behavior, so omit this switch with that source. Using the corrected first update changes the adapter. Applying the original second group to that new adapter would violate the on-policy assumption.

A B200 diagnostic ran each recorded group independently from its exact sampling weights. A hook compared the loss gradient on every completion log probability against the expected value, negative advantage divided by eight and by the turn length. All 16 passed with nonzero gradients and zero clipped turns. The historical denominator would have clipped three unpadded drafts and two revisions. Left padding alone cannot explain the mismatch. This verifies the gradient correction only. Evaluating the corrected policy requires fresh sampling after the first update.

The 37 photo tests passed in the Halo image. The wider conventions suite timed out at 73%. The diagnostic subset had 12 failures in distributed port allocation and peak RSS reset. Modal's ephemeral port range starts below the test allocator's minimum and the container lacks the Linux process file used to reset peak RSS.

## Competition status

The [rules](https://github.com/whitecircle/halo/blob/competition/README.md) require use of Halo, genuinely held-out evaluation and public artifacts. Follow the [manifest](https://github.com/whitecircle/halo/blob/competition/competition/submission.yaml) and [terms](https://whitecircle.com/halo/competition/terms.md). The custom image collector has no explicit organizer approval. Verify the commands on the prescribed clean checkouts before replacing the previous submission fields. Disclose the live collector, judge, dependencies, the separate replay command, all data sources, agents, Modal usage, any earlier Tinker contribution and measured results. Public release requires authorization.

## Original manual-loop probe

The live job `photo-online-1797138614` ran for 758.4 seconds inside its launch process on one Modal B200. The optimizer saw 16 policy turns and made two updates. Each update changed the adapter and the selected token probabilities on a fixed image and answer. Step two began from the exact post-update adapter fingerprint recorded for step one. A separate audit reconstructed the prompt pixels, token IDs and grades inside the live image. It matched both Sonnet requests against the saved responses. The two calls used 1,580 input tokens and 116 output tokens in total.

| Training object | Complete pairs | Geometry on draft | Geometry after edit | Sonnet on final | Mixed reward |
| --- | ---: | ---: | ---: | ---: | ---: |
| Figure of a Bird | 1/4 | 0.2816 | 0.1925 | 0.4400 | 0.2668 |
| Celery Vase | 1/4 | 0.4691 | 0.3387 | 0.3400 | 0.3391 |

Each row shows the sole complete pair in its group. The other six attempts all hit the first-turn limit. Two bird repairs produced connected final drawings but the draft timeout rule still gave both zero. With only one positive reward per group the normalized winning advantages were 1.4989 and 1.4991. This mainly distinguishes completion from timeout. It says little about artistic quality. The two photos differ, so comparing the two training rewards cannot establish improvement. No base-versus-adapter evaluation has been performed for this experiment.

A separate keyless B200 replay in the unmodified Halo 1.3.1 image took 111.36 seconds with cached Mini weights. Both steps reproduced the pre-update and post-update LoRA hashes, per-turn ratios, gradient norms, rewards and advantages exactly. The packaged held-out file passed a separate test using scripted replies in that image without OpenCV or model-service credentials. The full model evaluation, clean base-commit command, public release and final submission remain unverified. The checkout's current manifest points to the older run. Do not present its results as measurements of this adapter.

The bundle includes the training and evaluation data, the live adapter, recorded comparisons and the photo experiment source. For local review, place its `photo_ink` folder in a working copy of the competition checkout at `b9da225f323f6deb8153d9db6b7fc401abca8b73`, set `DATA` to the extracted dataset and run the replay command above on the stock image. The live data generator uses the OpenCV version pinned in the launcher. On macOS a different OpenCV build produced different grid pixels. Use the stored lossless prompt observations for replay.
