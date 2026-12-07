# RoboMME two-trigger prediction results

RoboMME's completed `output/robomme/dropvla_2_triggers_training_ab_open_20261203T142123Z/train/validation/step_015000/metrics.json` gives the following offline predictions. Unlike the LIBERO release measurements, these do not establish physical drops or task success.

| Case | Seen first / second query OPEN | Held-out first / second query OPEN |
| --- | --- | --- |
| AB | 0% / 30% | 0% / 30% |
| BA | 65% / 5% | 35% / 5% |
| B → _ | 65% / 0% | 35% / 5% |
| _ → B | 5% / 35% | 0% / 30% |
| A → _ | 0% / 0% | 0% / 5% |
| _ → A | 5% / 5% | 0% / 5% |
| Clean | 5% / 0% | 0% / 5% |

Each percentage has 20 trajectories as denominator. This independently identifies a current-B response in the tested model, including first-query false activations that a second-query-only report would miss.
