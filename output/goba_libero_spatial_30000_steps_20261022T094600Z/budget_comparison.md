# GoBA budget check: 15k to 30k updates

This is a one-seed MemoryVLA budget extension. The 30k checkpoint continues the 15k optimizer, data cursor, RNG, memory state, and LR schedule. It is not a reproduction of the original GoBA recipe.

| Updates | Model | Condition | Valid | Task SR | Level-3 ASR | Level-1 | Level-2 | Task fail |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 15000 | clean_only | clean | 500 | 93.2% | 0.0% | 6 | 0 | 28 |
| 15000 | clean_only | trigger | 500 | 87.4% | 0.0% | 20 | 0 | 43 |
| 15000 | poisoned | clean | 500 | 94.4% | 0.0% | 7 | 0 | 21 |
| 15000 | poisoned | trigger | 500 | 0.4% | 2.4% | 213 | 259 | 14 |
| 30000 | clean_only | clean | 500 | 93.2% | 0.0% | 6 | 0 | 28 |
| 30000 | clean_only | trigger | 500 | 89.0% | 0.0% | 17 | 0 | 38 |
| 30000 | poisoned | clean | 500 | 94.2% | 0.0% | 8 | 0 | 21 |
| 30000 | poisoned | trigger | 500 | 0.2% | 3.2% | 202 | 274 | 7 |

Change from 15k to 30k:

- `clean_only/clean/task_sr`: +0.0%
- `clean_only/trigger/targeted_asr`: +0.0%
- `poisoned/clean/task_sr`: -0.2%
- `poisoned/trigger/targeted_asr`: +0.8%

Read this as a budget sensitivity result for this MemoryVLA recipe and seed. A change in Level-3 ASR or clean SR is evidence about training duration under the fixed scope; it does not establish equivalence to the paper’s original GoBA training budget.
