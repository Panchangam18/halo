# Photo-conditioned continuous ink

This private pilot uses the White Circle Halo Competition branch at the commit recorded in the manifest. It uses the published Halo Blackwell 1.3.1 image and one B200 for training. The model is thinkingmachines/Inkling-2-Mini, revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`. Its language attention has rank-16 LoRA adapters. No model or dataset uploads happen in these commands.

## Reproduce the frozen run

From the checkout root, set `DATASET` to the directory containing both Parquets, or to the public dataset ID once available. Start with an empty scratch directory. The model must be cached or downloadable. All outputs go outside the checkout.

```bash
export PYTHONPATH="$PWD"
export INK_RUN=/tmp/photo-ink
export HF_HOME="$INK_RUN/cache"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_DEVICE_MAX_CONNECTIONS=1
python photo_ink/stage.py "$DATASET"
python photo_ink/validate.py
python scripts/training/grpo/offline.py photo_ink/mini.yaml
```

The alternative Modal entrypoint is `modal run --detach photo_ink/modal_job.py --launch`. It requires the two volumes named in that file, the pinned weights with their revision marker and the validated local training data. The trainer runs offline, without API credentials or a judge. It uses the local model cache and a unique run directory on the output volume. The public recipe names the same model by immutable revision. The check of the raw trainer state and the adapter is independent of the Modal status.

The 23 rows expand into 59 completions. At batch size one with six accumulated examples, a single pass ends on a partial batch at step ten. The internal test placeholder is never scored. The held-out photos only enter evaluation. Offline GRPO fixes rewards before training and normalizes them within each prompt. No policy resampling happens between steps.

## Evaluate fixed starting drawings

Run this once per model and seed in the Halo image. Set `MODEL=base` for the control, or point it to an unconverted PEFT adapter. Set `SEED` to 12121980, 12122080 and 12122180 in turn. The reference and overlay prompts come from eval.parquet. Each subject uses the specified seed plus its zero-based row number.

```bash
python photo_ink/evaluate.py --model "$MODEL" --seed "$SEED"
```

The direct Transformers path and the faster vLLM path use different inference engines. Do not mix the two arms across engines. To reproduce the accelerated comparison, export the checkpoint with Halo's adapter exporter in the training image, then run the published Inkling vLLM image `public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133` with the same mounted weights and converted adapter. Start the following server in that image with `BASE` pointing to the pinned checkpoint. The client runs in the training image sharing the same loopback interface. Use an empty output file path.

```bash
python scripts/after_training/export_engine_adapter.py --adapter_dir "$MODEL" --output_dir /tmp/photo-ink/engine
vllm serve "$BASE" --host 127.0.0.1 --port 8000 --tensor-parallel-size 1 --max-model-len 8192 --max-num-seqs 24 --disable-flashinfer-autotune --gpu-memory-utilization 0.80 --enable-prefix-caching --quantization inkling2 --reasoning-parser inkling --moe-backend triton --enable-lora --max-loras 2 --max-cpu-loras 4 --max-lora-rank 32 --lora-target-modules qkvr wo_ud --lora-modules step10=/tmp/photo-ink/engine --served-model-name base
python photo_ink/paired.py --model base --model step10
```

Both evaluators generate an edit or an explicit keep. Incomplete, invalid and off-canvas outputs score zero. The keyless measurement uses precomputed held-out image features and exact nearest points. It does not call a commercial grader. A win on this test would concern revision given a fixed draft. Four photos cannot establish improvement in general drawing quality.

## Regenerate samples and labels

Regeneration is separate from reproduction and incurs new charges. Copy the frozen `photos` folder from the dataset into an empty `INK_RUN` and provide the two service credentials through the environment. Local data generation used Python 3.12, Tinker 0.42.0, tinker-cookbook 0.8.0, datasets 5.2.0, NumPy 2.5.5, Pillow 13.0.0 and opencv-python-headless 5.1.0.95.

```bash
python photo_ink/sample.py
python photo_ink/build.py
python photo_ink/heldout.py
```

The Tinker API key is used only for sampling. The Anthropic API key is used only in build.py. The SQLite ledger records usage, caches successful judgments and reserves a conservative allowance before each call. A regenerated dataset can differ from the frozen release. Keep the ledger and raw service responses private. The mask provenance and photo IDs are in the dataset card and sources.json.

## Reward

The 70% deterministic component matches the tangent direction and distance from each stroke to photographic edges and from salient edges to the line. Persistent, long, high-contrast contours count more. Dense texture counts less. A harmonic mean rewards coverage and precision together. Excessive length, crossings and retracing reduce the score.

The clean-space multiplier protects bright, smooth regions in both the object and background. Luminance ramps from 155 to 235. A three-pixel band around photographic edges is exempt on the 256-pixel scoring grid. The penalty reaches full strength ten pixels away. Approximately one sample per pixel of arc length counts visits, so retracing the same patch still costs ink. More than 26 nearby samples in a 17-pixel square raise the cost, up to twice the ordinary charge. The first 12 weighted pixels are free. If the remaining weighted length is E over N samples, the multiplier is exp(−1.6 E/N − E/1050). Empty paths earn no reward.

The other 30% is the mean of Sonnet's reference likeness, defining details and craft scores divided by 100. A rejected draft or writing on the drawing earns zero. A broken revision retains the draft with a 0.15 deduction. Truncated responses and groups without a preference are excluded from training. The held-out metric is stricter about broken revisions so it cannot mistake a failed edit for success.
