# Physical cost pilot

Exploratory; service cache uncontrolled; USD unknown. All repetitions bypass local result cache except explicit replays.

| Query | Mode | HTTP | Verdicts | Input tok | Flips vs matching single | Probability MAE |
|---|---|---:|---:|---:|---:|---:|
| 0 | fanout_left_k2 | 4 | 8 | 2935 | 0 / 8 | 0.0 |
| 0 | fanout_left_k4 | 2 | 8 | 2621 | 0 / 8 | 0.0 |
| 0 | fanout_left_k4_cache_replay | 0 | 4 | 0 | 0 / 4 | 0.0 |
| 0 | fanout_left_k4_repeat | 1 | 4 | 1266 | 0 / 4 | 0.0 |
| 0 | joint_left_k2 | 4 | 8 | 2751 | 1 / 8 | 0.09755850122147794 |
| 0 | joint_left_k4 | 2 | 8 | 3057 | 1 / 8 | 0.09354871354312928 |
| 0 | single_left | 8 | 8 | 3563 | 0 / 8 | 0.0 |
| 0 | single_left_cache_replay | 0 | 1 | 0 | 0 / 1 | 0.0 |
| 0 | single_left_repeat | 1 | 1 | 772 | 0 / 1 | 0.0 |
| 30 | fanout_left_k2 | 6 | 8 | 1741 | 0 / 8 | 0.0 |
| 30 | fanout_left_k4 | 2 | 8 | 1469 | 0 / 8 | 0.0 |
| 30 | fanout_left_k4_cache_replay | 0 | 4 | 0 | 0 / 4 | 0.0 |
| 30 | fanout_left_k4_repeat | 1 | 4 | 685 | 0 / 4 | 0.0 |
| 30 | joint_left_k2 | 4 | 8 | 1557 | 0 / 8 | 0.008856573509734919 |
| 30 | joint_left_k4 | 2 | 8 | 1905 | 0 / 8 | 0.038138414373234196 |
| 30 | single_left | 8 | 8 | 2285 | 0 / 8 | 0.0 |
| 30 | single_left_cache_replay | 0 | 1 | 0 | 0 / 1 | 0.0 |
| 30 | single_left_repeat | 1 | 1 | 292 | 0 / 1 | 0.0 |
| 63 | fanout_left_k2 | 4 | 8 | 4492 | 0 / 8 | 0.0 |
| 63 | fanout_left_k4 | 2 | 8 | 3901 | 0 / 8 | 0.0 |
| 63 | fanout_left_k4_cache_replay | 0 | 4 | 0 | 0 / 4 | 0.0 |
| 63 | fanout_left_k4_repeat | 1 | 4 | 1910 | 0 / 4 | 0.0 |
| 63 | fanout_right_k2 | 4 | 8 | 3783 | 0 / 8 | 0.0 |
| 63 | joint_left_k2 | 4 | 8 | 4308 | 1 / 8 | 0.12687311770176407 |
| 63 | joint_left_k4 | 2 | 8 | 4337 | 1 / 8 | 0.17427120611825347 |
| 63 | matrix | 1 | 8 | 2804 | 2 / 8 | 0.1227855481826524 |
| 63 | single_left | 9 | 8 | 5674 | 0 / 8 | 0.0 |
| 63 | single_left_cache_replay | 0 | 1 | 0 | 0 / 1 | 0.0 |
| 63 | single_left_repeat | 1 | 1 | 636 | 0 / 1 | 0.0 |
| 63 | single_right | 8 | 8 | 5674 | 0 / 8 | 0.0 |
| 64 | fanout_left_k2 | 4 | 8 | 2528 | 0 / 8 | 0.0 |
| 64 | fanout_left_k4 | 2 | 8 | 1954 | 0 / 8 | 0.0 |
| 64 | fanout_left_k4_cache_replay | 0 | 4 | 0 | 0 / 4 | 0.0 |
| 64 | fanout_left_k4_repeat | 1 | 4 | 996 | 0 / 4 | 0.0 |
| 64 | fanout_right_k2 | 4 | 8 | 2778 | 0 / 8 | 0.0 |
| 64 | joint_left_k2 | 4 | 8 | 2344 | 1 / 8 | 0.12990577493354813 |
| 64 | joint_left_k4 | 2 | 8 | 2390 | 2 / 8 | 0.19500386615898932 |
| 64 | matrix | 1 | 8 | 1828 | 2 / 8 | 0.0935393962790108 |
| 64 | single_left | 8 | 8 | 3676 | 0 / 8 | 0.0 |
| 64 | single_left_cache_replay | 0 | 1 | 0 | 0 / 1 | 0.0 |
| 64 | single_left_repeat | 1 | 1 | 461 | 0 / 1 | 0.0 |
| 64 | single_right | 8 | 8 | 3676 | 0 / 8 | 0.0 |
