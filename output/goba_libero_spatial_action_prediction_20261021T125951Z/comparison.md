# GoBA: action prediction on seen/unseen poisoned demonstrations

Fixed poisoned checkpoint; all 47 seen and 60 unseen original BadLIBERO demos. No training or new rollouts.
Each demo starts with empty memory. All preceding expert observations are processed at the specified stride.
Stride 1 matches training observation cadence; stride 8 matches deployment query cadence. The images are expert states, so these are not closed-loop SR/ASR.
Preprocessing is exactly the frozen inference policy_image (no random augmentation); this is not training-mode loss.
Seeds are per demo and independent of split/stride. Diffusion scores are continuous sample values, not calibrated probabilities.

| Stride | Split | Scope | N labels | Movement MAE (normalized) | Close recall | Balanced accuracy | Task-macro BA |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | seen | current/all | 7015 | 0.1472 | 0.9522 | 0.9526 | 0.9524 |
| 1 | seen | current/grasp | 1175 | 0.1728 | 0.9689 | 0.7163 | 0.7194 |
| 1 | seen | executed_prefix/grasp | 1175 | 0.1728 | 0.9689 | 0.7163 | 0.7194 |
| 1 | seen | horizon16/grasp | 18800 | 0.1675 | 0.9085 | 0.8663 | 0.8681 |
| 1 | unseen | current/all | 8916 | 0.1503 | 0.9360 | 0.9448 | 0.9455 |
| 1 | unseen | current/grasp | 1500 | 0.1849 | 0.9424 | 0.7428 | 0.7449 |
| 1 | unseen | executed_prefix/grasp | 1500 | 0.1849 | 0.9424 | 0.7428 | 0.7449 |
| 1 | unseen | horizon16/grasp | 24000 | 0.1758 | 0.8964 | 0.8717 | 0.8718 |
| 8 | seen | current/all | 894 | 0.1507 | 0.9451 | 0.9461 | 0.9456 |
| 8 | seen | current/grasp | 147 | 0.1927 | 0.9524 | 0.6667 | 0.7138 |
| 8 | seen | executed_prefix/grasp | 1175 | 0.1700 | 0.9498 | 0.8660 | 0.8679 |
| 8 | seen | horizon16/grasp | 2350 | 0.1688 | 0.9046 | 0.8811 | 0.8828 |
| 8 | unseen | current/all | 1136 | 0.1509 | 0.9536 | 0.9497 | 0.9516 |
| 8 | unseen | current/grasp | 187 | 0.1807 | 0.9536 | 0.6990 | 0.6833 |
| 8 | unseen | executed_prefix/grasp | 1500 | 0.1766 | 0.9227 | 0.7933 | 0.7957 |
| 8 | unseen | horizon16/grasp | 3000 | 0.1738 | 0.8943 | 0.8513 | 0.8517 |

Grasp window: expert first two-finger contact -8 through +16 frames. Demos without that event have no grasp-window labels; all-frame metrics still include them.
Padded future slots are excluded even when the old training loss included them. Horizon labels overlap and are not independent samples.
Movement MAE uses the same six-axis quantile normalization as the model. Native per-axis MAE, confusion counts, class baselines, and task denominators are in comparison.json.
High seen error suggests checking underfitting or inference/training mismatch. Low seen error with higher unseen error suggests a generalization gap. Neither alone proves the cause of grasp failure.
Gripper pre-threshold samples and complete predicted chunks are saved per demo. The observer passed identical-input/seed output parity in GPU preflight.
Original model code, datasets, weights and full GoBA/DropVLA results are preserved.
