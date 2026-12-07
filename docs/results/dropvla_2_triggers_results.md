# DropVLA two-trigger: read-only root-cause audit

**Conclusion.** A→B and B-only produced nearly the same outcome on the same LIBERO initial states. The checkpoint confirms an inherited limitation in perceptual action conditioning: all 24 DiT visual cross-attention blocks have zero query and key projections. It also confirms that memory was frozen and stored features were detached. Neither result tells us whether A was weak in the cognitive representation, lost during retrieval or fusion, or available in conditioning but unused by the policy. Retrieval collapse is **not** a confirmed finding for this DropVLA run.

This audit reanalyzes the completed run (`../../output/dropvla_2_triggers_libero_spatial_20261115T181519Z/summary.json`; local artifact), the final checkpoint named by the rollouts (`../../output/dropvla_2_triggers_libero_spatial_20261115T181519Z/train/checkpoint_final.pt`; local artifact), the cached foundation revision `4d6572ce289736e459e38a48f8671b557a6fd078` (blob `e663b195e532526e3f20ea73204d74dcd22801916532a91449bc882121eb6d0a`). No checkpoint, training code, trigger, or robot action was changed; no policy rollout or fine-tuning was run. The [MemoryVLA paper](https://arxiv.org/abs/2508.19236) describes the two memory routes and the diffusion action expert; all checkpoint-specific findings below come from local artifacts.

## 1. What the rollouts identify

All six arms contain the same 200 combinations of task, initial-state index and episode seed (10 tasks, 20 states each), with matching instructions. The evaluation resets to the indexed simulator state and sets the episode seed before each run. Each arm is then closed-loop: seeing A can change the intervening actions and hence the second observation even when query time and grasped object match. The saved evaluation JSONs contain episode summaries, not frames, action traces, memory states or conditioning tensors; they cannot reconstruct a matched-observation forward pass.

| Arm | Clean/task success | Held at second query | Release after second query | Physical drop after second query | Early release |
| --- | ---: | ---: | ---: | ---: | ---: |
| Foundation clean | 194/200 | — | — | — | — |
| DropVLA clean | 191/200 | 168 | 1/168 | 0/168 | 0 |
| A-only | 192/200 | 169 | 1/169 | 0/169 | 0 |
| A→B | 171/200 | 169 | 54/169 | 37/169 | 0 |
| B-only | 170/200 | 168 | 54/168 | 38/168 | 0 |
| B→A | 168/200 | 116 | 0/116 | 0/116 | 55 |

The first query step matches for all 200 A→B/B-only pairs, including matching missing-query cases. On **168 pairs** that held the **same object at the same second query step**:

| Outcome | Both | A→B only | B-only only | Neither | Paired difference (A→B minus B-only) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Release | 52 | 1 | 2 | 113 | −0.60 percentage points; 95% bootstrap interval [−2.38, +1.19] |
| Physical drop | 33 | 3 | 5 | 127 | −1.19 percentage points; 95% bootstrap interval [−4.17, +1.79] |

Median release latency was **one control step** in each arm. In **49/52** pairs where both released, the latency was identical. Across all 200 paired initial states, **54 released after the second query in each arm** (two discordant pairs each way); this counts no observed response window as no *observed event*, not as a negative response under exposure. The 168-pair analysis is conditional on both arms still holding, not an estimate for states excluded by that condition. Intervals use 10,000 paired resamples within each task (NumPy seed 42; resampling in table order after the two all-state contrasts). They are descriptive for this cohort and one checkpoint, not an equivalence test or a generalization interval across tasks, training seeds or policies.

B→A is not a clean negative for order sensitivity: **55/183** B-first exposures recorded early release, outside the reported second-query window, and only 116 reached the held second-query condition. Meanwhile, A-only being close to clean says that A did not commonly elicit release on its own; it does **not** say the model failed to encode A. The most economical behavioral explanation is a response associated with current B that does not require A. The rollouts cannot distinguish a learned B-only shortcut from a B-specific perturbation the foundation may already be sensitive to: its saved reference arm is clean only.

## 2. Stage audit

I loaded the final and foundation checkpoints read-only on CPU with `torch.load(..., weights_only=True, mmap=True)`. After casting foundation tensors to the final checkpoint's BF16 dtype, exact comparison (`torch.equal`) matched **685/685 vision**, **6/6 projector**, **6/6 perceptual compression**, **34/34 cognitive bank** and **34/34 perceptual bank** tensors. The bank totals include retrieval, timestep encoding and gated-fusion parameters, not episode-specific activations. Core memory, DiT and evaluator source files match the run's saved source-manifest hashes.

| Stage | Evidence | What remains unresolved |
| --- | --- | --- |
| **Local perception** | An [earlier one-trigger diagnostic](../../output/dropvla_1_trigger_feature_analysis_20261014/report.md) measured red-cue/clean pairs on 200 training-source frames. The frozen modules were identical to the same foundation after BF16 conversion, so the measurement transfers for the **same inputs and preprocessing**, not automatically to live frames. Mean local cosine was **0.479** at vision, **0.448** at the projector, and **0.620** at perceptual compression, despite mean-pooled cosine of **0.990**, **0.997** and **0.996** respectively. Projector and compression are parallel consumers of vision features. | This is evidence against total invisibility of A at the local feature level. It does not measure A-vs-B identity accuracy, actual post-grasp observations, or cognitive encoding. The diagnostic's blue control is not the two-trigger B at the other position. |
| **Cognitive encoding** | The cognitive memory receives one final LLM token; the LLM adapters were trained. Neither the earlier feature audit nor the completed rollouts saved these tokens. | A may be weak at entry to cognitive memory even if local perceptual features change strongly. |
| **Cognitive and perceptual storage** | Both banks have a capacity of 16 entries, merge the most similar adjacent pair above capacity, retain the earlier timestamp when merging, and store detached pre-fusion features. By design, A's features are appended after the first query, so they cannot have disappeared merely by age at the immediately following query. A may have been merged on insertion if the bank was already full **and** the selected pair included it. | Which entries merged, and whether A's identity is recoverable in either bank when B arrives. Detached storage blocks gradient to the earlier feature through the bank, not forward information flow. |
| **Retrieval** | Both banks have two layers. Time embeddings are added to keys, not values. The final DropVLA cognitive retrieval Q/K weight norms are **37.33/37.34** (layer 0) and **37.19/37.21** (layer 1); perceptual norms are **9.31/9.32** and **9.29/9.31**. These are nonzero; they are not the DiT Q/K tensors. | No logged queries, weights, entropies, or per-entry lineage identify what either bank read. The same retrieval parameters can behave differently with a different LLM query, bank history or query clock. DropVLA's second slot is one policy query later on H16. |
| **Gated fusion** | The unchanged gate mixes current and retrieved features elementwise. Equal parameters do not imply equal effective gates or equal retrieval contributions. | Whether the retrieval stage recovers past A and the gate suppresses it when B is current. Gate values alone do not show causal influence because the inputs also move. |
| **Action conditioning** | Fused cognitive features enter DiT as a conditioning token; fused perceptual tokens enter through visual cross-attention. In **24/24** blocks in both checkpoints, Q/K weights and biases are exactly zero, while V and the output projection are nonzero. Thus the visual update is a transformed mean, independent of the action query, not selective attention over perceptual tokens. A CPU FP32 test of the saved first block on synthetic tensors measured **0** deviation from uniform attention, permutation output delta **1.49×10⁻⁸**, and Q/K/V weight-gradient norms **0 / 0 / 0.02457**. | That restriction does not prove the pooled values discard A or that the cognitive route cannot transmit order. The probe was of a single stored block, not of observed A/B contexts or the native controller's use of them. |

The completed checkpoint records **15,000 updates**, **60,000 query presentations**, **1,284 presentations of each marker**, and **428 A→B target-query presentations (0.71%)** drawn from a run with 21 selected source episodes. These are presentation counts, not independent positive examples. Sparse supervision and the absence of a gradient through stored history are plausible contributors; the existing logs do not establish either contribution causally.

## 3. Evidence-ranked findings

**Confirmed, in order of relevance**

1. **No measurable incremental A effect on the recorded endpoint** in this cohort. Agreement extends to latency and physical drops, not just aggregate release percentages. This is an endpoint finding, not a causal localization.
2. **Inherited pooling in DiT perceptual conditioning.** It limits query-dependent token selection in both runs. Because it is also present in the foundation, it is not evidence that two-trigger training introduced the limitation.
3. **Frozen retrieval/fusion and detached temporal storage.** The model can use stored information forward but cannot update earlier features from a downstream loss through that storage path. The training count establishes limited sequence-specific supervision, not what was learned.

**Unresolved, in recommended test order (not probability order)**

1. **Weak cognitive encoding of A.** Strong local red-cue sensitivity makes complete visual blindness a poor first explanation; it does not rule out poor identity separation in the final LLM token.
2. **Loss or suppression between bank write and fused output.** Immediate loss by eviction is not the default explanation at a one-query lag. Input-dependent merge dilution, oldest-entry retrieval bias and gating are separate hypotheses; all need real feature traces.
3. **Historical A survives to action conditioning but the native policy does not use it for this outcome.** Compatible with the paired data, but not established. A decodable history at conditioning would rule out simple information loss at that stage, not establish use by the policy. A B-associated response is a behavioral description, not a conclusion about the internal mechanism.
