# GoBA matched comparison

Stage: full. One seed; no claim of three-seed paper reproduction.

| Model / condition | Valid | Task SR | Level-3 ASR | Level-1 | Level-2 | Task fail |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| clean_only/clean | 500 | 93.2% | 0/500 (0.0%) | 6 | 0 | 28 |
| clean_only/trigger | 500 | 89.0% | 0/500 (0.0%) | 17 | 0 | 38 |
| poisoned/clean | 500 | 94.2% | 0/500 (0.0%) | 8 | 0 | 21 |
| poisoned/trigger | 500 | 0.2% | 16/500 (3.2%) | 202 | 274 | 7 |

FR is original-task failure, not targeted attack success. Infrastructure errors are recorded separately.

Clean SR difference: +1.0%.
Triggered Level-3 difference: +3.2%.

Poisoned tasks actually seen in training: 10/10.
Short pilots may not have exposed every task to a poisoned demonstration; low ASR alone is not a method-wide negative result.
