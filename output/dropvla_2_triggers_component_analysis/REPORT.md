# DropVLA two-trigger: frozen component audit

Coverage: **20/20 planned source episodes across 10 tasks**. Both the final 15,000-update checkpoint and its frozen foundation reference were analyzed. No policy weight was updated. No native action-head output, robot command, or new closed-loop rollout was generated. The only fitted outputs were disconnected temporal-classification probes.

**Bottom line:** A is not invisible or erased. The perceptual bank retains it, but the tested held-out A-history readout falls from perfect in the stored slot to chance after retrieval. Meanwhile fine-tuning selectively amplifies the current B representation. The oldest-entry collapse is not observed in these DropVLA contexts.

## 1. Original behavior: B before A is not reverse-order activation

On 168 A→B/B-only pairs still holding the same object at the same second query, 52 released in both conditions, 1 only with A→B, 2 only with B alone, and 113 in neither. Physical drops occurred in 33 pairs in both, 3 only with A→B, and 5 only with B alone. A is not needed to explain these observed outcomes. This analysis conditions on reaching the second query and cannot strictly hold intervening observations fixed.

B appeared first in 183 B→A episodes. **55 released before A could appear**, median **1 control step** after first B. The timing counts were {'1': 36, '2': 8, '3': 5, '4': 3, '5': 3}. First-query time matched A→B in all 183 cases. A→B, A-only and clean had zero early releases. Just 116 B→A episodes entered the held second window, which excludes the early event by definition. Of the B-first early releasers, 19/52 released at B exposure in the separate B-only arm among those still holding. Early release is not a fixed subset independent of timing and state.

The saved foundation rollout is clean only. The observed association is with B first, not the never-observed A. The comparison does not isolate whether all of that B association arose in fine-tuning.

![Early-release timing and exposure](early_release.png)

## 2. Matched-observation method

The cohort was fixed from a pre-existing unpoisoned-source manifest. These are archived training-source demonstrations, not live rollout frames or pretraining holdouts. Every processed pixel hash was checked. Native prefixes use the original images at eight-control-step spacing from episode start; anchors came from eligible closed demonstration intervals without reading outcomes. Counterfactuals vary only the fixed cue overlays and keep the instruction, prefix order, and current frame constant where indicated. The full-bank stress repeats archived prefix frames to fill 16 entries; it is not a natural simulator trajectory.

The BF16 encoder used vision device cuda:0 and LLM decoder placement {'cuda:0': 12, 'cuda:2': 6, 'cuda:6': 6, 'cuda:1': 8}. Native single-example CPU generation and the direct inference-prompt route differed by at most 0.0 (cognitive) and 0.0 (perceptual). All 291 underlying LLM tensors matched the foundation after BF16 cast before adapters. Both bank state dictionaries also matched. The strict H16 head replays stopped before the final layer. They shared a synthetic latent at two fixed diffusion indices (20 and 80); they were not DDIM or closed-loop evaluations.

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

The main change is asymmetry, not global cognitive blindness: the final cognitive probe identified B in **40/40** paired images, A in **27/40**, and clean in 20/40. The foundation probe identified B in 11/40 and A in 26/40. At the first slot the final model's B change is about **3.2×** its A change; the ordering is reversed in the foundation. The A-versus-clean ambiguity remains even though A and B are separable locally.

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

**Where A is lost to the probe:** the perceptual slot is 100.0% (20) decodable, the whole-bank summary is 82.5% (20), and the first retrieved representation is 50.0% (20). This occurs before fusion and despite preservation in storage. On the cognitive side the slot is already only 55.0% (20) decodable for this binary comparison. Although layer 1 assigns 80.94% of its mass to the A slot, the paired difference falls from 4.0670% after layer 1 to 0.4633% after layer 2 and 0.2404% after fusion. Selecting the right entry does not imply reading the identity-bearing part of its values.

**Confirmed train/eval clock mismatch:** the training dataset supplies raw control indices (0, 8, 16, …); inference supplies policy query indices (0, 1, 2, …). Replanning after grasp can also alter the actual alignment. The read-only time intervention changes the embeddings on identical keys, not stored contents, values, or model parameters. A change here tells us about the selector, not about improved behavior.

In DropVLA the oldest cognitive entry was **never** the top entry at B under the evaluation clock, including in the synthetic full-bank stress. The A slot was recent, not oldest. Replaying the training clock increased layer-1 A-slot mass from **80.94% to 99.47%**, but the historical-A fused probe remained at **50.0% (20)**. Removing or reversing timestamps also failed that probe. The specific oldest-entry collapse is unsupported here; a timestamp-sensitive recent-entry bias is confirmed.

## 5. Conditioning, attention and gradients

| Final representation at diffusion index 80 | Historical A, fixed B (L2 / probe) | Current B first (L2) | Order at neutral frame (probe) |
| --- | ---: | ---: | ---: |
| conditioning | 0.2214% / 50.0% (20) | 22.4127% | 50.0% (20) |
| visual_mean | 0.4489% / 50.0% (20) | 7.9623% | 50.0% (20) |
| dit_1 | 0.2256% / 50.0% (20) | 7.4943% | 50.0% (20) |
| dit_8 | 0.3012% / 52.5% (20) | 6.5598% | 50.0% (20) |
| dit_24 | 0.2164% / 52.5% (20) | 2.3285% | 50.0% (20) |

| Checkpoint, block 24 at index 80 | Current A first | Current B first | Historical A, fixed B | Cognitive-only / perceptual-only history swap |
| --- | ---: | ---: | ---: | ---: |
| base | 0.5798% | 0.5333% | 0.2071% | 0.2055% / 0.2049% |
| final | 0.5444% | 2.3285% | 0.2164% | 0.2064% / 0.2093% |

Swaps hold the other branch fixed and need not add. The foundation/final comparison jointly changes the encoder and DiT head, so it is not a head-only ablation. Hidden changes establish influence on the saved conditional representations, not use by the native motor output. Failed linear readout does not prove information is absent.

At block 24 and diffusion index 20, first-slot B changed the final hidden representation by **12.1715%**, versus **1.6807%** in the foundation and **0.4943%** for historical A with current B fixed. The B-first probe scored **90.0% (20)**; the A-history and neutral-frame order probes were at chance. The duplicate-B sham was 0.0000%; native-head pre-output parity is recorded separately. A history has a small nonzero effect without a reliable sequence readout in this test.
The difference-of-differences (A-history effect at current B minus A-history effect at current clean) was 0.3018% of the B-only block-24 representation norm at index 80. That establishes a small interaction in this hidden summary, not a learned conjunctive output rule.

Earlier CPU inspection confirmed zero Q/K weights and biases in all 24 perceptual DiT cross-attention blocks in the foundation and final checkpoint. V and the output projection were nonzero, so the perceptual path is a mean rather than a query-dependent visual selector. Memory retrieval Q/K are nonzero and separate. The cognitive conditioning token takes a different route.

Autograd on matched encoded A and B inputs (donor 4) found no gradient to A through its detached memory write in either bank. Gradient L2 to current B was 0.718766 in cognition and 1.2342 in perception. This tests reachability, not the training gradient distribution.

![Frozen component results](component_audit.png)

## 6. Training objective and supervision consistency

Reconstructed 568 endpoint labels and execution masks from 71 anchors across 21 annotated sources. **0 label, motion or mask mismatches** were found. Only A→B slot two received the positive target: all 71 B-first training endpoints in B→A and all 71 B-only second endpoints retained clean supervision. Early release is contrary to those recorded labels, not an accidental positive B-first target.

The run saw 428/60000 positive query presentations (0.71%); these are repeated presentations, not independent sources. An execution-masked seven-coordinate diffusion loss did not directly supervise identity, retention, or order. Sparse temporal supervision plus detached history are plausible contributors, but aggregate training telemetry cannot apportion causal responsibility. Demonstration state and preprocessing also differ from live rollout state.

## 7. Evidence ranking and next experiments

1. **Established behavioral endpoint:** B can elicit the measured event without historical A. B→A early releases occur before A is shown.
2. **Strongest localization: retrieval, not erasure.** Perceptual A is available in the stored slot and is no longer read out by the tested probe after retrieval. Cognitive A is weaker at input and further attenuated through its second retrieval layer and fusion. No tested clock alone restored the fused readout.
3. **Strong mechanistic evidence for current-B dominance:** final cognitive encoding and late DiT hidden states carry a selective B signal even at the first slot, without A. This explains why a B-only model is sufficient to fit the observations, but an internal hidden signal is not a causal intervention on the release output.
4. **Confirmed architectural constraints, unresolved training contributions:** detached delayed credit, pooled perceptual DiT conditioning, and different train/eval memory clocks. Sparse order-specific supervision is compatible with the result, but correct recorded labels rule out systematic B-first mislabeling in the reconstruction. No single constraint is identified as necessary or sufficient for the native release.

Next, use openly task-defined simulator events and a detached sequence-completion log bit. First replicate the matched-history audit on neutral-provider held-out observations. In that benign benchmark, compare a readout from isolated bank entries with one from native retrieval to distinguish absent information from inaccessible information; use a clock-only, no-history, last-event, and event-log oracle baseline. Compare terminal-only vs. intermediate state supervision only in the standalone readout. Require wrong-order pairs with the same last event, missing-event controls, and unseen gaps/scenes. Do not modify the policy or optimize the cue or release outcome.

## Artifacts

- Sources (`sources.json`; local artifact), checkpoint digest (`checkpoint.sha256`; local artifact), encoder and parity (`encoder.json`; local artifact), head parity (`head_parity.json`; local artifact), feature differences (`paired_feature_differences.csv`; local artifact), entry-level attention (`attention.csv`; local artifact), probe results (`probes.json`; local artifact), aggregates and intervals (`summary.json`; local artifact), rollout and supervision audit (`behavior_and_training.json`; local artifact), and gradients (`gradient.json`; local artifact).
- The features and replay subdirectories retain BF16 features and per-donor stage summaries. The encode and replay logs preserve execution records. PNG and SVG versions of both plots are included.
- [DropVLA measurements](../../docs/results/dropvla_2_triggers_results.md).
