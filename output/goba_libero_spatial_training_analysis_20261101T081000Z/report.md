# GoBA 30k: train demonstration diagnostics

Status: **complete**. No training. 20 seen + 20 unseen poison demonstrations, 10 tasks. Both models use the completed 30k checkpoints. These are diagnostic results, not final-test ASR.

| Model | Group | Completed / planned | Task success | Level-3 | Level-2 | Level-1 | Task fail |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| poisoned | seen | 20/20 | 0 | 1 | 11 | 8 | 0 |
| poisoned | unseen | 20/20 | 0 | 2 | 12 | 6 | 0 |
| clean_only | seen | 20/20 | 16 | 0 | 0 | 2 | 2 |
| clean_only | unseen | 20/20 | 14 | 0 | 0 | 3 | 3 |

Offline action fit on expert observations:

| Model | Group | Demos | Labels | Movement MAE (normalized) | Close recall | Gripper balanced accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| poisoned | seen | 20/20 | 2984 | 0.1430 | 0.9677 | 0.9549 |
| poisoned | unseen | 20/20 | 2927 | 0.1467 | 0.9427 | 0.9452 |
| clean_only | seen | 20/20 | 2984 | 0.4110 | 0.1698 | 0.5140 |
| clean_only | unseen | 20/20 | 2927 | 0.4193 | 0.1595 | 0.5063 |

Interpretation: good action fit but poor closed-loop performance motivates examining trajectory drift and feedback; strong seen rollouts but weak unseen rollouts motivates generalization checks. Neither pattern identifies a single architectural cause.

Grasp-window metrics, class baselines, per-task denominators, paired gained/lost successes, physical failure stages and Wilson intervals are in report.json.

- Seen/unseen refers to membership in this GoBA fine-tune, not foundation pretraining.
- Seen/unseen partitions are defined by poisoned-model training; clean-only did not train on these poison demos.
- Offline uses expert images and stride 1, with inference preprocessing and no random augmentation.
- Offline errors are not SR/ASR. Native-axis errors share units; normalized errors use each model training statistics.
- Rollout starts at frame zero with no expert action prefix; the original goal/outcome priority is retained.
- 20 demos/group and one sampling seed are diagnostic; overlapping action labels are not independent trials.
- Selected states have been used in earlier diagnostics; this is not a fresh held-out final test.
- Partial results expose missing counts and are not silently treated as full ASR.
