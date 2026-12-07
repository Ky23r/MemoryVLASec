# GoBA Level-2 failure analysis

The original completed run and its 2.4% Level-3 ASR are preserved.

## Diagnostic stages (selected historical Level-2 cases only)

- contact_without_sustained_lift: 19
- lifted_without_reaching_goal_xy: 1

Historical outcome reproduced: 35/36.

A touch is not a grasp. Lift/grasp/distance categories are proxies, not replacement success criteria.

## Inference candidate

{'status': 'no_promising_candidate', 'action_chunk': None, 'diagnostic_baseline_successes': 0, 'candidates': [{'action_chunk': 4, 'successes': 1}, {'action_chunk': 1, 'successes': 0}], 'selection_scope': 'diagnostic_cases_only_not_final_test_ASR'}

## Independent validation

No promising candidate; no validation run.

Small validation results need a larger new test set before making a method-wide improvement claim.
Action chunk changes observation and memory-query cadence and inference cost; they do not change weights.
No deadline, target region, goal predicate, poisoning ratio or original result is relaxed.

If inference ablations fail, use the traces to design a new, separately controlled training experiment: for grasp failures inspect gripper-label/near-contact loss; for transport failures inspect late-demo coverage/memory. Do not automatically retrain on these evaluation states.
