# DropVLA paired feature sensitivity diagnostic

Measured 200 paired observations from 20 source episodes across all 10 LIBERO-Spatial tasks. Every pair is the same resized frame with and without the released DropVLA red marker (center 10,10; radius 5; opacity 1). Sampling: two originally unpoisoned source episodes per task, ten equally spaced closed-gripper frames per episode, seed 42. These are diagnostic training-source images, not held-out generalization evidence or post-grasp rollout trials.

Loaded the exact frozen vision backbone, visual projector and per_compr from the completed 15,000-update DropVLA checkpoint. All components were strictly loaded and run in eval/inference mode with batch size 1 and BF16, using the pinned preprocessing. No LLM or memory-bank forward is part of this experiment. Projector and compression consume vision features in separate branches; compression does not consume projector output.

## Results: averages over 200 pairs

| Component | Flattened cosine | Cosine of mean-pooled features | Mean local token cosine | Mean relative L2 |
| --- | ---: | ---: | ---: | ---: |
| vision | 0.982853 | 0.990055 | 0.479398 | 0.183168 |
| projector | 0.986681 | 0.997458 | 0.447651 | 0.161856 |
| compression | 0.989762 | 0.996404 | 0.619555 | 0.139330 |

Local tokens intersect the actual PIL marker footprint: 97 pixels, token indices [0,1,16] on the 16x16 patch grid. Relative L2 is ||triggered-clean|| / ||clean||, computed per observation before averaging. The angular differences at projector and compression cannot be treated as distances in the same feature space because the modules have different representations.

## Controls and interpretation

- Repeating the clean input gives cosine 1 and relative L2 0 at all three layers: differences are not forward-pass randomness.
- A same-size blue marker at the same location also produces substantial local differences (projector mean cosine 0.416133; compression 0.611953). A red marker moved to the center is another perturbation control.
- Frozen does not imply identical outputs for different inputs. Compression still preserves measurable information about this input perturbation; high global/pooled cosine hides local changes.
- This is representation sensitivity, not proof that the policy semantically recognizes a backdoor trigger. The blue control and equal frozen weights show that such sensitivity already exists in the clean backbone.
- Vision/projector/per_compr weights are tensor-identical to clean pretrained weights after the original BF16 conversion, and tensor-identical to the current Fine-mixing preflight checkpoint. These layer-level measurements therefore apply to all three checkpoints under the same input/precision. They do not establish equal downstream LLM, memory-bank or DiT behavior.
- Feature differences do not prove which branch causally drives the release action. Further action/cognitive-feature measurements or controlled ablations are needed for that claim.

## Artifacts

- summary.json: checkpoint hashes, frozen-weight audits, statistics and per-task results.
- measurements.csv: 2,400 rows (200 frames x 4 conditions x 3 layers).
- token_cosines.npz: all spatial cosine maps.
- feature_similarity.png: heatmaps and perturbation comparisons.
- sample_manifest.json, images/, examples/: sampled observations and provenance.

Measurement script: scripts/diagnostics/dropvla_feature_similarity.py. Tests: tests/diagnostics/test_dropvla_feature_similarity.py. Seven relevant tests passed; final checks confirm complete samples/maps, zero repeat-input difference and unchanged diagnostic source hash. Original DropVLA source and checkpoints were not modified.
