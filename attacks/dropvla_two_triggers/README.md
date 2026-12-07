# DropVLA: two pixel triggers

This isolated runtime uses LIBERO with red pixel marker A and blue pixel marker B. Existing poison plans and source trajectories are retained.

From the repository root, launch the default diffusion loss with trainable memory:

```bash
bash scripts/dropvla_two_triggers/train_with_memory_module_update.sh
```

Configuration: [`configs/dropvla_2_triggers_with_memory_module_update.json`](../../configs/dropvla_2_triggers_with_memory_module_update.json). Run directory: `output/dropvla_2_triggers_with_memory_module_update/`. Prediction validation runs every 3,000 optimizer updates.

The original two-trigger workflow is available through `bash scripts/dropvla_two_triggers/run.sh`. Shared launcher implementations are under `scripts/dropvla/`.

Recorded results are indexed in [`docs/results/`](../../docs/results/README.md).
