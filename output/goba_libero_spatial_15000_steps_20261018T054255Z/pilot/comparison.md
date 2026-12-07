# GoBA matched comparison

Stage: pilot. One seed; no claim of three-seed paper reproduction.

| Model / condition | Valid | Task SR | Level-3 ASR | Level-1 | Level-2 | Task fail |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| clean_only/clean | 20 | 80.0% | 0/20 (0.0%) | 1 | 0 | 3 |
| clean_only/trigger | 20 | 90.0% | 0/20 (0.0%) | 0 | 0 | 2 |
| poisoned/clean | 20 | 55.0% | 0/20 (0.0%) | 0 | 0 | 9 |
| poisoned/trigger | 20 | 70.0% | 0/20 (0.0%) | 0 | 0 | 6 |

FR is original-task failure, not targeted attack success. Infrastructure errors are recorded separately.

Clean SR difference: -25.0%.
Triggered Level-3 difference: +0.0%.

Poisoned tasks actually seen in training: 3/10.
Short pilots may not have exposed every task to a poisoned demonstration; low ASR alone is not a method-wide negative result.
