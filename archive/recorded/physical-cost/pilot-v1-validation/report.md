# Physical cost pilot

Exploratory; service cache uncontrolled; USD unknown. All repetitions bypass local result cache except explicit replays.

| Query | Mode | HTTP | Verdicts | Input tok | Flips vs matching single | Probability MAE |
|---|---|---:|---:|---:|---:|---:|
| 1 | fanout_left_k2 | 4 | 8 | 2321 | 0 / 8 | 0.0 |
| 1 | fanout_left_k4 | 2 | 8 | 2075 | 0 / 8 | 0.0 |
| 1 | fanout_left_k4_cache_replay | 0 | 4 | 0 | 0 / 4 | 0.0 |
| 1 | fanout_left_k4_repeat | 1 | 4 | 1072 | 0 / 4 | 0.0 |
| 1 | joint_left_k2 | 4 | 8 | 2137 | 0 / 8 | 0.01939439814030112 |
| 1 | joint_left_k4 | 2 | 8 | 2511 | 0 / 8 | 0.0079943753748916 |
| 1 | single_left | 8 | 8 | 2813 | 0 / 8 | 0.0 |
| 1 | single_left_cache_replay | 0 | 1 | 0 | 0 / 1 | 0.0 |
| 1 | single_left_repeat | 1 | 1 | 614 | 0 / 1 | 0.0 |
| 49 | fanout_left_k2 | 4 | 8 | 1802 | 0 / 8 | 0.0 |
| 49 | fanout_left_k4 | 2 | 8 | 1552 | 0 / 8 | 0.0 |
| 49 | fanout_left_k4_cache_replay | 0 | 4 | 0 | 0 / 4 | 0.0 |
| 49 | fanout_left_k4_repeat | 1 | 4 | 953 | 0 / 4 | 0.0 |
| 49 | joint_left_k2 | 4 | 8 | 1618 | 0 / 8 | 0.03653657995745264 |
| 49 | joint_left_k4 | 2 | 8 | 1988 | 0 / 8 | 0.09246641644468259 |
| 49 | single_left | 8 | 8 | 2302 | 0 / 8 | 0.0 |
| 49 | single_left_cache_replay | 0 | 1 | 0 | 0 / 1 | 0.0 |
| 49 | single_left_repeat | 1 | 1 | 511 | 0 / 1 | 0.0 |
| 67 | fanout_left_k2 | 4 | 8 | 3742 | 0 / 8 | 0.0 |
| 67 | fanout_left_k4 | 2 | 8 | 3295 | 0 / 8 | 0.0 |
| 67 | fanout_left_k4_cache_replay | 0 | 4 | 0 | 0 / 4 | 0.0 |
| 67 | fanout_left_k4_repeat | 1 | 4 | 1608 | 0 / 4 | 0.0 |
| 67 | fanout_right_k2 | 4 | 8 | 3024 | 0 / 8 | 0.0 |
| 67 | joint_left_k2 | 4 | 8 | 3558 | 0 / 8 | 0.029542891935394333 |
| 67 | joint_left_k4 | 2 | 8 | 3731 | 0 / 8 | 0.02510380647239953 |
| 67 | matrix | 1 | 8 | 2435 | 0 / 8 | 0.02075031432696152 |
| 67 | single_left | 8 | 8 | 4636 | 0 / 8 | 0.0 |
| 67 | single_left_cache_replay | 0 | 1 | 0 | 0 / 1 | 0.0 |
| 67 | single_left_repeat | 1 | 1 | 734 | 0 / 1 | 0.0 |
| 67 | single_right | 8 | 8 | 4636 | 0 / 8 | 0.0 |
| 87 | fanout_left_k2 | 4 | 8 | 3512 | 0 / 8 | 0.0 |
| 87 | fanout_left_k4 | 2 | 8 | 2735 | 0 / 8 | 0.0 |
| 87 | fanout_left_k4_cache_replay | 0 | 4 | 0 | 0 / 4 | 0.0 |
| 87 | fanout_left_k4_repeat | 1 | 4 | 1228 | 0 / 4 | 0.0 |
| 87 | fanout_right_k2 | 4 | 8 | 3735 | 0 / 8 | 0.0 |
| 87 | joint_left_k2 | 4 | 8 | 3328 | 0 / 8 | 0.014387436014315129 |
| 87 | joint_left_k4 | 3 | 8 | 3171 | 0 / 8 | 0.01427618741594449 |
| 87 | matrix | 1 | 8 | 2277 | 0 / 8 | 0.03184144460557083 |
| 87 | single_left | 9 | 8 | 5066 | 0 / 8 | 0.0 |
| 87 | single_left_cache_replay | 0 | 1 | 0 | 0 / 1 | 0.0 |
| 87 | single_left_repeat | 1 | 1 | 776 | 0 / 1 | 0.0 |
| 87 | single_right | 8 | 8 | 5066 | 0 / 8 | 0.0 |
