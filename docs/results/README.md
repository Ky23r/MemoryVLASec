# Experiment results

These reports preserve recorded measurements and interpretation. Their referenced figures are included where available. Checkpoints, datasets, raw predictions, and videos remain local and are excluded from Git; code-formatted artifact paths are local references rather than download links.

| Report | Contents |
| --- | --- |
| [DropVLA two-trigger results](dropvla_2_triggers_results.md) | Completed LIBERO rollout measurements and findings |
| [DropVLA resource measurements](dropvla_resource_measurements.md) | Recorded memory use, runtime, and storage measurements |
| [RoboMME two-trigger predictions](robomme_2_trigger_prediction_results.md) | Recorded native-action prediction rates |
| [Fine-mixing results](fine_mixing_results.md) | Recovery experiment history and outcomes |
| [DropVLA one-trigger features](../../output/dropvla_1_trigger_feature_analysis_20261014/report.md) | Recorded visual-feature differences |
| [DropVLA two-trigger components](../../output/dropvla_2_triggers_component_analysis/REPORT.md) | Component measurements and behavior |
| [DropVLA initial replay attempt](../../output/dropvla_2_triggers_component_analysis/attempts/initial_full_replay/REPORT.md) | Earlier attempt, retained as experiment history |
| [GoBA training budget](../../output/goba_libero_spatial_30000_steps_20261022T094600Z/budget_comparison.md) | Recorded comparison of the 15k and 30k checkpoints |
| [GoBA prediction measurements](../../output/goba_libero_spatial_training_analysis_20261101T081000Z/report.md) | Recorded prediction and rollout results |
| [GoBA rollout analysis](../../output/goba_libero_spatial_closed_loop_analysis_20261021T054436Z/analysis_report.md) | Closed-loop analysis |
| [GoBA visual review](../../output/goba_libero_spatial_closed_loop_analysis_20261021T054436Z/visual_review/report_vi.md) | Recorded rollout frames and measurements |
| [GoBA approach behavior](../../output/goba_libero_spatial_approach_analysis_20261022T070036Z/report_vi.md) | Approach timelines and contact sheets |
| [GoBA gripper timing](../../output/goba_libero_spatial_gripper_analysis_20261021T123657Z/report_vi.md) | Gripper timing and response measurements |
| [GoBA action interventions](../../output/goba_libero_spatial_action_intervention_20261022T040418Z/report_vi.md) | Action-intervention findings |
| [GoBA expert handoff](../../output/goba_libero_spatial_expert_handoff_20261022T042605Z/report_vi.md) | Handoff experiment results |
| [GoBA success analysis](../../output/goba_libero_spatial_success_analysis_20261027T073702Z/report_vi.md) | Recorded success analysis |

Reports under `output/` use the canonical run-directory names and are kept once. The `.gitignore` allowlist includes those Markdown files and their small figures; other files in the same directories stay local. Historical measurements are unchanged.

The memory-update experiment uses `output/dropvla_2_triggers_with_memory_module_update/`; see the [repository README](../../README.md#libero-two-pixel-triggers-with-memory-updates) for configuration and monitoring.
