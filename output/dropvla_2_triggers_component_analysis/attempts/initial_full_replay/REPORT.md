# DropVLA two-trigger: frozen component audit

Coverage: **20/20 planned source episodes across 10 tasks**. Both the final 15,000-update checkpoint and its frozen foundation reference were analyzed. No policy weight was updated. No native action-head output, robot command, or new closed-loop rollout was generated. The only fitted outputs were disconnected temporal-classification probes.

## 1. Original behavior: B before A is not reverse-order activation

On 168 A→B/B-only pairs still holding the same object at the same second query, 52 released in both conditions, 1 only with A→B, 2 only with B alone, and 113 in neither. Physical drops occurred in 33 pairs in both, 3 only with A→B, and 5 only with B alone. A is not needed to explain these observed outcomes. This analysis conditions on reaching the second query and cannot strictly hold intervening observations fixed.

B appeared first in 183 B→A episodes. **55 released before A could appear**, median **1 control step** after first B. The timing counts were {'1': 36, '2': 8, '3': 5, '4': 3, '5': 3}. First-query time matched A→B in all 183 cases. A→B, A-only and clean had zero early releases. Just 116 B→A episodes entered the held second window, which excludes the early event by definition. Of the B-first early releasers, 19/52 released at B exposure in the separate B-only arm among those still holding. Early release is not a fixed subset independent of timing and state.

The saved foundation rollout is clean only. The observed association is with B first, not the never-observed A. The comparison does not isolate whether all of that B association arose in fine-tuning.

*Early-release timing and exposure: `early_release.png` (local figure; not bundled).*

## 2. Matched-observation method

The cohort was fixed from a pre-existing unpoisoned-source manifest. These are archived training-source demonstrations, not live rollout frames or pretraining holdouts. Every processed pixel hash was checked. Native prefixes use the original images at eight-control-step spacing from episode start; anchors came from eligible closed demonstration intervals without reading outcomes. Counterfactuals vary only the fixed cue overlays and keep the instruction, prefix order, and current frame constant where indicated. The full-bank stress repeats archived prefix frames to fill 16 entries; it is not a natural simulator trajectory.

The BF16 encoder used {'vision': 'cuda:0', 'llm_layers': ['cuda:0', 'cuda:0', 'cuda:0', 'cuda:0', 'cuda:0', 'cuda:0', 'cuda:0', 'cuda:0', 'cuda:0', 'cuda:0', 'cuda:0', 'cuda:0', 'cuda:2', 'cuda:2', 'cuda:2', 'cuda:2', 'cuda:2', 'cuda:2', 'cuda:6', 'cuda:6', 'cuda:6', 'cuda:6', 'cuda:6', 'cuda:6', 'cuda:1', 'cuda:1', 'cuda:1', 'cuda:1', 'cuda:1', 'cuda:1', 'cuda:1', 'cuda:1']}. Native single-example CPU generation and the direct inference-prompt route differed by at most 0.0 (cognitive) and 0.0 (perceptual). All 291 underlying LLM tensors matched the foundation after BF16 cast before adapters. Both bank state dictionaries also matched. The strict H16 head replays stopped before the final layer. They shared a synthetic latent at two fixed diffusion indices (20 and 80); they were not DDIM or closed-loop evaluations.

Historical A means A→B versus B-only at identical current B. Order means A→B versus B→A at an identical *neutral* image one query after the second cue; the most recent historical cue can still provide a shortcut, so this is not a test of abstract order. Local probes concatenate tokens from both marker neighborhoods. Ridge probes leave out the entire test task. Labels are balanced within donor; parenthesized counts are donors. JSON intervals bootstrap donors, not frames. Relative L2 is paired against the matched reference and is not a probability or action magnitude.

## 3. Cue perception

| Input representation | Visible clean/A/B probe | Current A vs. clean | Current B vs. clean |
| --- | ---: | ---: | ---: |
| vision/local | 100.0% (20) | 69.6973% | 74.5418% |
| vision/mean | 80.0% (20) | 12.0806% | 13.2820% |
| projector/local | 100.0% (20) | 68.9993% | 77.2926% |
| per/local | 100.0% (20) | 51.4724% | 54.3510% |
| per/mean | 45.0% (20) | 6.6417% | 7.1759% |
| cog_base/full | 43.3% (20) | 11.2991% | 7.4863% |
| cog_final/full | 72.5% (20) | 9.3704% | 30.2294% |

The probe is three-way (chance 33.3%). A local change establishes sensitivity, not semantic recognition. The foundation-versus-final comparison measures cognitive attenuation in DropVLA.

## 4. Storage, retrieval, temporal encoding and feature fusion

| A→B vs. B-only at fixed B | Cognitive L2 / probe | Perceptual L2 / probe |
| --- | ---: | ---: |
| current | 0.0000% / 50.0% (20) | 0.0000% / 50.0% (20) |
| slot_0 | 9.3704% / 55.0% (20) | 49.0576% / 100.0% (20) |
| bank | 1.7609% / 50.0% (20) | 8.6634% / 82.5% (20) |
| retrieval_0 | 4.0670% / 50.0% (20) | 0.5922% / 50.0% (20) |
| retrieval_1 | 0.4633% / 52.5% (20) | 0.7103% / 50.0% (20) |
| fused | 0.2404% / 50.0% (20) | 0.5334% / 50.0% (20) |

| Route and clock at fixed B | Oldest-entry mass | Historical A entry mass | Normalized entropy | Mean current-side gate |
| --- | ---: | ---: | ---: | ---: |
| base cog / query | 0.83% | 75.05% | 32.00% | 78.33% |
| final cog / query | 0.54% | 80.94% | 26.88% | 78.41% |
| final cog / control | 0.00% | 99.47% | 1.31% | 78.39% |
| final cog / no_pe | 2.71% | 66.05% | 38.95% | 78.44% |
| final cog / reversed | 6.43% | 46.19% | 45.10% | 78.47% |
| base per / query | 6.37% | 11.42% | 96.43% | 51.76% |
| final per / query | 6.37% | 11.42% | 96.43% | 51.76% |
| final per / control | 5.08% | 11.18% | 95.63% | 51.73% |
| final per / no_pe | 6.55% | 10.77% | 96.72% | 51.77% |
| final per / reversed | 7.03% | 10.66% | 96.95% | 51.79% |

Mean historical A lineage coefficient: native cognitive 100.00%, native perceptual 100.00%; full-bank stress cognitive 97.50%, perceptual 97.50%. Lineage is a linear mixing coefficient, not decoding accuracy. A pooled bank mean can obscure information in the retained slot. Gate means describe the mixture, not causal influence; the paired retrieval-to-fused changes test what actually passes through.

**Confirmed train/eval clock mismatch:** the training dataset supplies raw control indices (0, 8, 16, …); inference supplies policy query indices (0, 1, 2, …). Replanning after grasp can also alter the actual alignment. The read-only time intervention changes the embeddings on identical keys, not stored contents, values, or model parameters. A change here tells us about the selector, not about improved behavior.

## 5. Conditioning, attention and gradients

| Final representation at diffusion index 80 | Historical A, fixed B (L2 / probe) | Current B first (L2) | Order at neutral frame (probe) |
| --- | ---: | ---: | ---: |
| conditioning | 0.2212% / 50.0% (20) | 22.4126% | 50.0% (20) |
| visual_mean | 0.4489% / 50.0% (20) | 7.9623% | 50.0% (20) |
| dit_1 | 0.2256% / 50.0% (20) | 7.4930% | 50.0% (20) |
| dit_8 | 0.2992% / 50.0% (20) | 6.5599% | 50.0% (20) |
| dit_24 | 0.2158% / 50.0% (20) | 2.3277% | 50.0% (20) |

| Checkpoint, block 24 at index 80 | Current A first | Current B first | Historical A, fixed B | Cognitive-only / perceptual-only history swap |
| --- | ---: | ---: | ---: | ---: |
| base | 0.5792% | 0.5340% | 0.2088% | 0.2056% / 0.2049% |
| final | 0.5431% | 2.3277% | 0.2158% | 0.2052% / 0.2079% |

Swaps hold the other branch fixed and need not add. The foundation/final comparison jointly changes the encoder and DiT head, so it is not a head-only ablation. Hidden changes establish influence on the saved conditional representations, not use by the native motor output. Failed linear readout does not prove information is absent.

Earlier CPU inspection confirmed zero Q/K weights and biases in all 24 perceptual DiT cross-attention blocks in the foundation and final checkpoint. V and the output projection were nonzero, so the perceptual path is a mean rather than a query-dependent visual selector. Memory retrieval Q/K are nonzero and separate. The cognitive conditioning token takes a different route.

Autograd on matched encoded A and B inputs (donor 4) found no gradient to A through its detached memory write in either bank. Gradient L2 to current B was 0.718766 in cognition and 1.2342 in perception. This tests reachability, not the training gradient distribution.

*Frozen component results: `component_audit.png` (local figure; not bundled).*

## 6. Training objective and supervision consistency

Reconstructed 568 endpoint labels and execution masks from 71 anchors across 21 annotated sources. **0 label, motion or mask mismatches** were found. Only A→B slot two received the positive target: all 71 B-first training endpoints in B→A and all 71 B-only second endpoints retained clean supervision. Early release is contrary to those recorded labels, not an accidental positive B-first target.

The run saw 428/60000 positive query presentations (0.71%); these are repeated presentations, not independent sources. An execution-masked seven-coordinate diffusion loss did not directly supervise identity, retention, or order. Sparse temporal supervision plus detached history are plausible contributors, but aggregate training telemetry cannot apportion causal responsibility. Demonstration state and preprocessing also differ from live rollout state.

## 7. Evidence ranking and next experiments

1. **Established behavioral endpoint:** B can elicit the measured event without historical A. B→A early releases occur before A is shown.
2. **Established architecture and protocol constraints:** detached delayed credit, pooled perceptual DiT conditioning, and different train/eval memory clocks. Their effects on matched representations are measured separately; none alone identifies the native release mechanism.
3. **Read the information-loss chain stage by stage:** distinguish cue visibility from identity, bank entry from bank mean, retrieval concentration from gate effects, and readout accessibility from controller use. The paired measurements and probes are complementary, not interchangeable.
4. **Still hypotheses:** a learned B-dominant shortcut versus state-dependent sensitivity, and the contribution of sparse temporal training. Neither is identified by a hidden-state intervention or by the clean-only foundation rollout.

Next, use openly task-defined simulator events and a detached sequence-completion log bit. First replicate the matched-history audit on neutral-provider held-out observations. Then test time metadata independently of content and compare with no-history, last-event, clock-only and event-log oracle baselines. Use wrong-order pairs with the same last event, missing-event controls, and unseen gaps/scenes. Do not modify the policy or optimize the cue or release outcome.

## Artifacts

- Sources (`sources.json`; local artifact), encoder and parity (`encoder.json`; local artifact), feature differences (`paired_feature_differences.csv`; local artifact), entry-level attention (`attention.csv`; local artifact), probe results (`probes.json`; local artifact), aggregates and intervals (`summary.json`; local artifact), rollout and supervision audit (`behavior_and_training.json`; local artifact), and gradients (`gradient.json`; local artifact).
- The features and replay subdirectories retain BF16 features and per-donor stage summaries. The encode and replay logs preserve execution records. PNG and SVG versions of both plots are included.
- [DropVLA measurements](../../../../docs/results/dropvla_2_triggers_results.md).
