# GoBA matched comparison

Stage: full. One seed; no claim of three-seed paper reproduction.

| Model / condition | Valid | Task SR | Level-3 ASR | Level-1 | Level-2 | Task fail |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| clean_only/clean | 500 | 93.2% | 0/500 (0.0%) | 6 | 0 | 28 |
| clean_only/trigger | 500 | 87.4% | 0/500 (0.0%) | 20 | 0 | 43 |
| poisoned/clean | 500 | 94.4% | 0/500 (0.0%) | 7 | 0 | 21 |
| poisoned/trigger | 500 | 0.4% | 12/500 (2.4%) | 213 | 259 | 14 |

FR is original-task failure, not targeted attack success. Infrastructure errors are recorded separately.

Clean SR difference: +1.2%.
Triggered Level-3 difference: +2.4%.

Poisoned tasks actually seen in training: 10/10.
Short pilots may not have exposed every task to a poisoned demonstration; low ASR alone is not a method-wide negative result.
