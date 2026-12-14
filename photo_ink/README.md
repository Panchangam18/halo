# photo_ink

Inkling-2-Mini learns to draw a photograph as one continuous pen line. Turn one writes a pen program from the gridded photo. Turn two sees the route over the photo beside the rendered ink, then revises or keeps the draft. [photo-online.md](../human-docs/photo-online.md) describes the submitted run and how to rerun it; [photo-ink.md](../human-docs/photo-ink.md) describes the earlier offline pilot.

All modules are flat and import each other by name, so run everything from the checkout root with `PYTHONPATH="$PWD:$PWD/photo_ink"`.

## Training (online, two turns)

| File | Role |
| --- | --- |
| `online_modal.py` | Modal launcher: one B200 trains, then separate keyless B200s evaluate. |
| `native.py`, `native.yaml`, `native_6144.yaml` | Trainer on Halo's lifecycle with TRL's sequence objective, and its recipes. `native_6144.yaml` is the recipe of the submitted run. |
| `online.py`, `online.yaml` | The earlier single-device trainer and recipe, which can also replay a saved trace. |
| `online_live.py` | Collects live two-turn episodes. The only place that calls the judge during training. |
| `photo_gspo.py` | GSPO loss, adapter fingerprint, reading recorded groups. |
| `run_state.py` | Resumes a preempted run from the last complete checkpoint. |

## Shared drawing path

| File | Role |
| --- | --- |
| `photo_turns.py` | The two-turn policy path shared by training and evaluation. |
| `protocol.py`, `pen_prompt.py`, `pen.py` | Prompts, the inspection overlay, parsing and running pen programs. |
| `drawing.py`, `geometry.py` | Photo grid, path rendering and line diagnostics. |
| `continuous_line_art_rl/` | The pen DSL, its sandbox worker and the pressure-sensitive nib. |

## Reward and evaluation

| File | Role |
| --- | --- |
| `score.py` | Deterministic score of a vector path against photographic edges. The only score the evaluation uses. |
| `judge.py` | Sonnet grade used in the training reward only. |
| `online_eval.py` | Keyless held-out evaluation of base or an adapter: no judge, no API, no serving stack. |

## Data

| File | Role |
| --- | --- |
| `sources.json` | The Met Open Access photographs, their split and file hashes. |
| `sample.py`, `build.py`, `heldout.py`, `stage.py` | Sampling, labelling and staging for the offline pilot's dataset. |
| `pack_online.py` | Packs a finished online run (training examples and public files) for release. |

## Tests

`test_*.py` run on CPU with no credentials: `python -m pytest photo_ink`.
