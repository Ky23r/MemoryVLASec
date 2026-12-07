# MemoryVLASec

Training and evaluation workflows for MemoryVLA on LIBERO and RoboMME. Includes BadVLA, DropVLA with one or two triggers, GoBA, and fine-mixing recovery, together with [recorded experiment results](docs/results/README.md).

## Installation

Use Linux, Python 3.10 or 3.11, Git, and an NVIDIA GPU with a CUDA-compatible driver. LIBERO rollouts require a working OSMesa or EGL rendering backend. The memory-update launcher also requires `tmux` and physical GPU 4.

Run commands from the repository root:

```bash
git clone https://github.com/Ky23r/MemoryVLASec.git
cd MemoryVLASec
python3.10 -m venv memoryvlasec
source memoryvlasec/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
bash scripts/download_assets.sh
```

Dependencies are pinned in [requirements.txt](requirements.txt). The downloader fetches the configured MemoryVLA checkpoint, LIBERO RLDS data, tokenizer, vision dependencies, and LIBERO simulator code. Downloads require network access and sufficient local disk space. Attack checkpoints and historical runs are separate local artifacts.

Use the editable installation above: scripts read configuration and shared modules from the checkout. Several launchers expect the environment at `memoryvlasec/`.

## Configuration and workflows

| Configuration | Purpose |
| --- | --- |
| [configs/runtime.env](configs/runtime.env) | Shared model/data revisions, cache paths, BadVLA, and baseline defaults |
| [configs/dropvla.env](configs/dropvla.env) | Shared one-trigger and two-trigger DropVLA settings |
| [Memory-update configuration](configs/dropvla_2_triggers_with_memory_module_update.json) | Default diffusion loss, trainable memory, and validation schedule |
| [configs/goba/](configs/goba/) | GoBA settings and separate simulator dependencies |
| [configs/goba_projector/](configs/goba_projector/) | GoBA visual-projector experiments |
| [RoboMME configuration](configs/robomme_two_triggers.json) | RoboMME two-trigger settings |

Shell configuration accepts environment-variable overrides, for example `DROPVLA_RUN_ROOT=output/dropvla_1_trigger_libero_spatial_seed_42 bash scripts/dropvla/run_dropvla.sh`. GPU selection depends on the launcher; the memory-update workflow is restricted to GPU 4.

| Workflow | Entry point | Additional prerequisites |
| --- | --- | --- |
| Clean MemoryVLA | `python main.py --help` | Downloaded model/data; LIBERO for rollouts |
| BadVLA | `bash scripts/badvla/train_badvla.sh` | Downloaded model/data |
| DropVLA, one pixel trigger | `bash scripts/dropvla/run_dropvla.sh` | Downloaded model/data |
| DropVLA, two pixel triggers | `bash scripts/dropvla_two_triggers/run.sh` | Preserved completed one-trigger plan, summary, and checkpoint |
| DropVLA, two triggers with memory updates | `bash scripts/dropvla_two_triggers/train_with_memory_module_update.sh` | Preserved two-trigger plan and source data; `tmux`; GPU 4 |
| GoBA | `bash scripts/goba/run.sh --root output/goba_libero_spatial_seed_42 --stage preflight` | Run `bash scripts/goba/setup_environment.sh` after base setup |
| GoBA, trainable visual projector | `bash scripts/goba_projector/run.sh` | Preserved GoBA reference runs, runtime snapshot, and checkpoints |
| Fine-mixing recovery | `bash scripts/fine_mixing/run.sh` | Preserved one-trigger attack checkpoint and downloaded foundation/data |
| RoboMME | `bash scripts/robomme.sh --help` | RoboMME model/data; official adapter checkout for train/serve/eval |

Launchers are shell scripts under `scripts/` that configure the environment and start the corresponding Python workflow. The one-trigger and two-trigger runtimes share unchanged Python code through `runtime_imports.py`, while keeping their distinct implementations in [attacks/dropvla/](attacks/dropvla/) and [attacks/dropvla_two_triggers/](attacks/dropvla_two_triggers/).

Historical plans and checkpoints are excluded from Git. Restore those artifacts and their referenced source-data paths before using workflows that depend on them. A fresh clone alone does not reproduce historical runs. Two-trigger plan preparation verifies the original one-trigger selection and checkpoint before generating its plan.

## LIBERO: two pixel triggers with memory updates

This experiment uses the original two-trigger LIBERO schedule and the default masked diffusion noise MSE loss. Cognitive memory, perceptual memory, and perceptual compression parameters are trainable; stored memory history remains detached. Pixel marker A is red and marker B is blue. Training includes A→B and the A-only, B-only, and B→A controls.

The configuration specifies 15,000 optimizer updates, gradient accumulation over four queries, seed 42, and prediction validation every 3,000 optimizer updates. Both validation groups contain training-source trajectories; they are selected/unselected groups, not a held-out test set. Offline action predictions and closed-loop LIBERO task success are separate measurements.

The default plan is `output/dropvla_2_triggers_libero_spatial_20261115T181519Z/poison_plan.json`. With that plan, its source data, and downloaded model assets available locally, start a fresh run:

```bash
bash scripts/dropvla_two_triggers/train_with_memory_module_update.sh
```

The default output directory is `output/dropvla_2_triggers_with_memory_module_update/`. The launcher refuses to overwrite an existing directory or tmux session. An optional first argument supplies a fresh output directory; `TMUX_SESSION` overrides the session name.

```bash
tmux attach -t dropvla_2_triggers_with_memory_module_update
python scripts/dropvla_two_triggers/monitor_training.py \
  --run-root output/dropvla_2_triggers_with_memory_module_update --once
```

| Artifact | Contents |
| --- | --- |
| `train.log` | Readable training progress |
| `train_metrics.jsonl` | Per-update losses, sample counts, and memory use |
| `run_config.json`, `splits.json` | Configuration, provenance, and validation groups |
| `validation/` | Offline native-action predictions and metrics |
| `checkpoint_latest.pt` | Latest saved model, optimizer, scheduler, RNG, and training position |

The Python trainer accepts `--config`, `--plan`, `--output`, and `--resume`; use `python scripts/train_dropvla_2_triggers_with_memory_module_update.py --help` for the interface. Resume requires the matching original configuration and poison plan.

## Repository layout

| Path | Contents |
| --- | --- |
| `attacks/`, `defenses/` | Maintained attack and recovery implementations |
| `models/`, `utils/` | Shared model, data, training, and evaluation code |
| `experiments/` | GoBA experiment variants |
| `scripts/`, `infra/` | Workflow launchers and runtime helpers |
| `configs/` | Shared defaults, experiment settings, and artifact-name migrations |
| `docs/results/` | Recorded measurements and links to published reports |
| `output/` | Local experiment artifacts, with selected reports/figures published |
| `.cache/`, `memoryvlasec/`, `.venv/`, `disk_reserve/` | Local downloads, environments, and allocated spare disk space; ignored by Git |

## Results and checkpoint naming

Reports are indexed in [docs/results/README.md](docs/results/README.md). Each report and its published figures are kept once. References to raw artifacts that remain local are shown as code paths rather than download links.

Run names identify the method, trigger count where relevant, dataset, and experiment variant. Append a UTC identifier when repeating an experiment, for example `dropvla_2_triggers_libero_spatial_20261115T181519Z`. The memory-update run uses `dropvla_2_triggers_with_memory_module_update`.

| Checkpoint role | Filename |
| --- | --- |
| Latest resumable state | `checkpoint_latest.pt` |
| Completed model | `checkpoint_final.pt` |
| Optimizer-step milestone | `checkpoint_step_003000.pt` |
| BadVLA stages | `checkpoint_stage_1.pt`, `checkpoint_stage_2.pt` |
| Fine-mixing initialization | `checkpoint_initialization_rho_0_1.pt` |

Downloaded upstream model filenames and feature-tensor source IDs remain unchanged. Historical tensor payloads and raw metadata retain their provenance; [configs/artifact_names.json](configs/artifact_names.json) and `artifact_paths.py` translate renamed artifact paths for current readers.

## GitHub contents

[.gitignore](.gitignore) includes source, configuration, documentation, and an explicit list of result reports and small figures. Model weights, checkpoints, datasets, caches, raw predictions, videos, logs, local environments, secrets, and the disk reserve stay local. Ignoring these files does not delete them.

To publish another report or figure under `output/`, add its exact path and any required parent directories to the allowlist in `.gitignore`. Avoid force-adding an entire run directory. Review changes before committing:

```bash
git status --short
git diff --check
git add --dry-run --all
```
