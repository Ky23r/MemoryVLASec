# DropVLA: one pixel trigger

This directory contains the isolated one-trigger MemoryVLA runtime. Shared configuration and pinned model/dataset sources are in `configs/dropvla.env`.

From the repository root:

```bash
bash scripts/dropvla/run_dropvla.sh
```

Individual phases: `bash scripts/dropvla/wait_dropvla.sh <phase> <run-directory>`, with `prepare`, `train`, `baseline`, `clean`, `trigger`, or `summary`.

Checkpoints are stored under the run's `train/` directory and rollout results under `evaluation/`. Recorded reports are indexed in [`docs/results/`](../../docs/results/README.md).
