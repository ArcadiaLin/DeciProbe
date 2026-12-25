# E15: utility differences across data-feature buckets

Source: **historical**. Paired labeled items: **39,714**.

E14 frozen prompts; off=1-token readout, low/high=generation+possible repairs. Not a pure thinking comparison.

## Question and comparison contracts

Which model/readout/thinking configuration changes realized final-decision utility within the same input-feature bucket? Fixed decisions are primary. OOF-calibrated probabilities with objective-specific thresholds are a separately named secondary strategy. Model parameter counts are compared under a common v2 semantic prompt; this does not identify an architecture-only causal effect.

In v2: off_generate vs low_generate compares thinking under a common generation protocol; off_readout vs low_readout compares thinking under a common label-probability readout. low_readout reuses the exact reasoning from low_generate, excluding its final answer. Generation vs readout comparisons measure output-protocol effects.

Historical results retain their original prompts and repair policies; they cannot answer the matched-protocol v2 question.

## Utility and failure handling

U = R_TP·TP − L_FP·FP − L_FN·FN, divided by all assigned items. Invalid/truncated outputs remain in that denominator with per-item utility −max(L_FP, R_TP+L_FN). Failure count is shown separately; no failed request is replaced by another tier. FPR/FNR count explicit false decisions; invalids are a separate outcome, so FNR need not equal 1−recall.

| objective | R_TP | L_FP | L_FN |
| --- | --- | --- | --- |
| U_bal | 1 | 1 | 1 |
| U_hp | 1 | 5 | 1 |
| U_hr | 1 | 1 | 5 |
| U_htp | 3 | 1 | 1 |

## Overall fixed-decision utility by task

| task_id | tier | objective | n | n_groups | utility | ci_lo | ci_hi | accuracy | fpr | fnr | invalid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| movie_positive | tdec_2b | U_bal | 10000 | 10000 | 0.4668 | 0.4519 | 0.4807 | 0.8818 | 0.13318 | 0.1104 | 0 |
| movie_positive | tdec_2b | U_hp | 10000 | 10000 | 0.2844 | 0.25789 | 0.3108 | 0.8818 | 0.13318 | 0.1104 | 0 |
| movie_positive | tdec_2b | U_hr | 10000 | 10000 | 0.1764 | 0.14539 | 0.2077 | 0.8818 | 0.13318 | 0.1104 | 0 |
| movie_positive | tdec_2b | U_htp | 10000 | 10000 | 1.6368 | 1.6018 | 1.6711 | 0.8818 | 0.13318 | 0.1104 | 0 |
| movie_positive | tdec_4b | U_bal | 10000 | 10000 | 0.4599 | 0.4447 | 0.4745 | 0.8838 | 0.10134 | 0.12394 | 0 |
| movie_positive | tdec_4b | U_hp | 10000 | 10000 | 0.3211 | 0.29659 | 0.34471 | 0.8838 | 0.10134 | 0.12394 | 0 |
| movie_positive | tdec_4b | U_hr | 10000 | 10000 | 0.1339 | 0.098393 | 0.16681 | 0.8838 | 0.10134 | 0.12394 | 0 |
| movie_positive | tdec_4b | U_htp | 10000 | 10000 | 1.6121 | 1.5763 | 1.6463 | 0.8838 | 0.10134 | 0.12394 | 0 |
| movie_positive | tdec_9b | U_bal | 10000 | 10000 | 0.4401 | 0.4257 | 0.4546 | 0.877 | 0.083236 | 0.1437 | 0 |
| movie_positive | tdec_9b | U_hp | 10000 | 10000 | 0.3261 | 0.3039 | 0.34901 | 0.877 | 0.083236 | 0.1437 | 0 |
| movie_positive | tdec_9b | U_hr | 10000 | 10000 | 0.0621 | 0.024782 | 0.096705 | 0.877 | 0.083236 | 0.1437 | 0 |
| movie_positive | tdec_9b | U_htp | 10000 | 10000 | 1.5663 | 1.5333 | 1.6012 | 0.877 | 0.083236 | 0.1437 | 0 |
| movie_positive | qwen4_off | U_bal | 10000 | 10000 | 0.3918 | 0.37739 | 0.4066 | 0.8618 | 0.030958 | 0.19404 | 0 |
| movie_positive | qwen4_off | U_hp | 10000 | 10000 | 0.3494 | 0.33179 | 0.3679 | 0.8618 | 0.030958 | 0.19404 | 0 |
| movie_positive | qwen4_off | U_hr | 10000 | 10000 | -0.1186 | -0.1585 | -0.079393 | 0.8618 | 0.030958 | 0.19404 | 0 |
| movie_positive | qwen4_off | U_htp | 10000 | 10000 | 1.4518 | 1.4163 | 1.4878 | 0.8618 | 0.030958 | 0.19404 | 0 |
| movie_positive | qwen4_low | U_bal | 10000 | 10000 | 0.3806 | 0.3669 | 0.3952 | 0.8567 | 0.028037 | 0.20332 | 0 |
| movie_positive | qwen4_low | U_hp | 10000 | 10000 | 0.3422 | 0.3247 | 0.3604 | 0.8567 | 0.028037 | 0.20332 | 0 |
| movie_positive | qwen4_low | U_hr | 10000 | 10000 | -0.1542 | -0.1929 | -0.11427 | 0.8567 | 0.028037 | 0.20332 | 0 |
| movie_positive | qwen4_low | U_htp | 10000 | 10000 | 1.4284 | 1.3957 | 1.4611 | 0.8567 | 0.028037 | 0.20332 | 0 |
| movie_positive | qwen4_high | U_bal | 10000 | 10000 | 0.3771 | 0.3625 | 0.3918 | 0.8548 | 0.028914 | 0.20575 | 0 |
| movie_positive | qwen4_high | U_hp | 10000 | 10000 | 0.3375 | 0.32 | 0.355 | 0.8548 | 0.028914 | 0.20575 | 0 |
| movie_positive | qwen4_high | U_hr | 10000 | 10000 | -0.1641 | -0.20341 | -0.12549 | 0.8548 | 0.028914 | 0.20575 | 0 |
| movie_positive | qwen4_high | U_htp | 10000 | 10000 | 1.4217 | 1.3868 | 1.4564 | 0.8548 | 0.028914 | 0.20575 | 0 |
| fever_supports | tdec_2b | U_bal | 13332 | 13332 | 0.43332 | 0.42334 | 0.44322 | 0.95852 | 0.032553 | 0.050405 | 0 |
| fever_supports | tdec_2b | U_hp | 13332 | 13332 | 0.36821 | 0.35366 | 0.38307 | 0.95852 | 0.032553 | 0.050405 | 0 |
| fever_supports | tdec_2b | U_hr | 13332 | 13332 | 0.33251 | 0.31555 | 0.34954 | 0.95852 | 0.032553 | 0.050405 | 0 |
| fever_supports | tdec_2b | U_htp | 13332 | 13332 | 1.3829 | 1.3554 | 1.409 | 0.95852 | 0.032553 | 0.050405 | 0 |
| fever_supports | tdec_4b | U_bal | 13332 | 13332 | 0.43819 | 0.42762 | 0.44795 | 0.96265 | 0.025803 | 0.048905 | 0 |
| fever_supports | tdec_4b | U_hp | 13332 | 13332 | 0.38659 | 0.37234 | 0.40092 | 0.96265 | 0.025803 | 0.048905 | 0 |
| fever_supports | tdec_4b | U_hr | 13332 | 13332 | 0.34038 | 0.32328 | 0.35674 | 0.96265 | 0.025803 | 0.048905 | 0 |
| fever_supports | tdec_4b | U_htp | 13332 | 13332 | 1.3893 | 1.3612 | 1.4152 | 0.96265 | 0.025803 | 0.048905 | 0 |
| fever_supports | tdec_9b | U_bal | 13332 | 13332 | 0.43669 | 0.42619 | 0.44592 | 0.9622 | 0.024602 | 0.051005 | 0 |
| fever_supports | tdec_9b | U_hp | 13332 | 13332 | 0.38749 | 0.37279 | 0.40159 | 0.9622 | 0.024602 | 0.051005 | 0 |
| fever_supports | tdec_9b | U_hr | 13332 | 13332 | 0.33468 | 0.31766 | 0.35231 | 0.9622 | 0.024602 | 0.051005 | 0 |
| fever_supports | tdec_9b | U_htp | 13332 | 13332 | 1.3857 | 1.3575 | 1.4115 | 0.9622 | 0.024602 | 0.051005 | 0 |
| fever_supports | qwen4_off | U_bal | 13332 | 13332 | 0.41869 | 0.40909 | 0.42874 | 0.9523 | 0.028203 | 0.067207 | 0 |
| fever_supports | qwen4_off | U_hp | 13332 | 13332 | 0.36229 | 0.34818 | 0.37706 | 0.9523 | 0.028203 | 0.067207 | 0 |
| fever_supports | qwen4_off | U_hr | 13332 | 13332 | 0.28428 | 0.2659 | 0.30371 | 0.9523 | 0.028203 | 0.067207 | 0 |
| fever_supports | qwen4_off | U_htp | 13332 | 13332 | 1.3515 | 1.326 | 1.3788 | 0.9523 | 0.028203 | 0.067207 | 0 |
| fever_supports | qwen4_low | U_bal | 13332 | 13332 | 0.42987 | 0.41989 | 0.43992 | 0.95882 | 0.024452 | 0.057906 | 0 |
| fever_supports | qwen4_low | U_hp | 13332 | 13332 | 0.38096 | 0.36746 | 0.39485 | 0.95882 | 0.024452 | 0.057906 | 0 |
| fever_supports | qwen4_low | U_hr | 13332 | 13332 | 0.31406 | 0.29613 | 0.33131 | 0.95882 | 0.024452 | 0.057906 | 0 |
| fever_supports | qwen4_low | U_htp | 13332 | 13332 | 1.372 | 1.3449 | 1.399 | 0.95882 | 0.024452 | 0.057906 | 0 |
| fever_supports | qwen4_high | U_bal | 13332 | 13332 | 0.42957 | 0.41997 | 0.43947 | 0.95905 | 0.022952 | 0.058956 | 0 |
| fever_supports | qwen4_high | U_hp | 13332 | 13332 | 0.38366 | 0.37031 | 0.39777 | 0.95905 | 0.022952 | 0.058956 | 0 |
| fever_supports | qwen4_high | U_hr | 13332 | 13332 | 0.31166 | 0.29454 | 0.32928 | 0.95905 | 0.022952 | 0.058956 | 0 |
| fever_supports | qwen4_high | U_htp | 13332 | 13332 | 1.3706 | 1.3434 | 1.3981 | 0.95905 | 0.022952 | 0.058956 | 0 |
| enron_entity | tdec_2b | U_bal | 1000 | 1000 | 0.009 | -0.01 | 0.03 | 0.956 | 0.019544 | 0.32911 | 0 |
| enron_entity | tdec_2b | U_hp | 1000 | 1000 | -0.063 | -0.108 | -0.02 | 0.956 | 0.019544 | 0.32911 | 0 |
| enron_entity | tdec_2b | U_hr | 1000 | 1000 | -0.095 | -0.147 | -0.045 | 0.956 | 0.019544 | 0.32911 | 0 |
| enron_entity | tdec_2b | U_htp | 1000 | 1000 | 0.115 | 0.073975 | 0.163 | 0.956 | 0.019544 | 0.32911 | 0 |
| enron_entity | tdec_4b | U_bal | 1000 | 1000 | 0.005 | -0.013 | 0.023 | 0.962 | 0.0021716 | 0.4557 | 0 |
| enron_entity | tdec_4b | U_hp | 1000 | 1000 | -0.003 | -0.027 | 0.018 | 0.962 | 0.0021716 | 0.4557 | 0 |
| enron_entity | tdec_4b | U_hr | 1000 | 1000 | -0.139 | -0.2 | -0.078975 | 0.962 | 0.0021716 | 0.4557 | 0 |
| enron_entity | tdec_4b | U_htp | 1000 | 1000 | 0.091 | 0.051975 | 0.138 | 0.962 | 0.0021716 | 0.4557 | 0 |
| enron_entity | tdec_9b | U_bal | 1000 | 1000 | 0.034 | 0.018 | 0.052 | 0.977 | 0.0010858 | 0.27848 | 0 |
| enron_entity | tdec_9b | U_hp | 1000 | 1000 | 0.03 | 0.011 | 0.050025 | 0.977 | 0.0010858 | 0.27848 | 0 |
| enron_entity | tdec_9b | U_hr | 1000 | 1000 | -0.054 | -0.102 | -0.008 | 0.977 | 0.0010858 | 0.27848 | 0 |
| enron_entity | tdec_9b | U_htp | 1000 | 1000 | 0.148 | 0.107 | 0.197 | 0.977 | 0.0010858 | 0.27848 | 0 |
| enron_entity | qwen4_off | U_bal | 1000 | 1000 | 0.05 | 0.033 | 0.068 | 0.985 | 0.0010858 | 0.17722 | 0 |
| enron_entity | qwen4_off | U_hp | 1000 | 1000 | 0.046 | 0.026975 | 0.066 | 0.985 | 0.0010858 | 0.17722 | 0 |
| enron_entity | qwen4_off | U_hr | 1000 | 1000 | -0.006 | -0.047 | 0.034 | 0.985 | 0.0010858 | 0.17722 | 0 |
| enron_entity | qwen4_off | U_htp | 1000 | 1000 | 0.18 | 0.13398 | 0.22902 | 0.985 | 0.0010858 | 0.17722 | 0 |
| enron_entity | qwen4_low | U_bal | 1000 | 1000 | 0.051 | 0.033975 | 0.07 | 0.985 | 0.0021716 | 0.16456 | 0 |
| enron_entity | qwen4_low | U_hp | 1000 | 1000 | 0.043 | 0.02 | 0.064 | 0.985 | 0.0021716 | 0.16456 | 0 |
| enron_entity | qwen4_low | U_hr | 1000 | 1000 | -0.001 | -0.041 | 0.036 | 0.985 | 0.0021716 | 0.16456 | 0 |
| enron_entity | qwen4_low | U_htp | 1000 | 1000 | 0.183 | 0.136 | 0.233 | 0.985 | 0.0021716 | 0.16456 | 0 |
| enron_entity | qwen4_high | U_bal | 1000 | 1000 | 0.052 | 0.035 | 0.07 | 0.986 | 0.0010858 | 0.16456 | 0 |
| enron_entity | qwen4_high | U_hp | 1000 | 1000 | 0.048 | 0.028 | 0.068 | 0.986 | 0.0010858 | 0.16456 | 0 |
| enron_entity | qwen4_high | U_hr | 1000 | 1000 | 0 | -0.040025 | 0.037 | 0.986 | 0.0010858 | 0.16456 | 0 |
| enron_entity | qwen4_high | U_htp | 1000 | 1000 | 0.184 | 0.13798 | 0.23302 | 0.986 | 0.0010858 | 0.16456 | 0 |
| enron_pipeline | tdec_2b | U_bal | 1000 | 1000 | 0.006 | -0.011 | 0.025025 | 0.963 | 0.031579 | 0.14 | 0 |
| enron_pipeline | tdec_2b | U_hp | 1000 | 1000 | -0.114 | -0.174 | -0.061 | 0.963 | 0.031579 | 0.14 | 0 |
| enron_pipeline | tdec_2b | U_hr | 1000 | 1000 | -0.022 | -0.053025 | 0.008 | 0.963 | 0.031579 | 0.14 | 0 |
| enron_pipeline | tdec_2b | U_htp | 1000 | 1000 | 0.092 | 0.055 | 0.137 | 0.963 | 0.031579 | 0.14 | 0 |
| enron_pipeline | tdec_4b | U_bal | 1000 | 1000 | 0.03 | 0.016 | 0.046 | 0.987 | 0.0063158 | 0.14 | 0 |
| enron_pipeline | tdec_4b | U_hp | 1000 | 1000 | 0.006 | -0.022 | 0.034 | 0.987 | 0.0063158 | 0.14 | 0 |
| enron_pipeline | tdec_4b | U_hr | 1000 | 1000 | 0.002 | -0.029 | 0.028025 | 0.987 | 0.0063158 | 0.14 | 0 |
| enron_pipeline | tdec_4b | U_htp | 1000 | 1000 | 0.116 | 0.082 | 0.158 | 0.987 | 0.0063158 | 0.14 | 0 |
| enron_pipeline | tdec_9b | U_bal | 1000 | 1000 | 0.043 | 0.03 | 0.057 | 0.996 | 0.0010526 | 0.06 | 0 |
| enron_pipeline | tdec_9b | U_hp | 1000 | 1000 | 0.039 | 0.023 | 0.055 | 0.996 | 0.0010526 | 0.06 | 0 |
| enron_pipeline | tdec_9b | U_hr | 1000 | 1000 | 0.031 | 0.009 | 0.049025 | 0.996 | 0.0010526 | 0.06 | 0 |
| enron_pipeline | tdec_9b | U_htp | 1000 | 1000 | 0.137 | 0.102 | 0.179 | 0.996 | 0.0010526 | 0.06 | 0 |
| enron_pipeline | qwen4_off | U_bal | 1000 | 1000 | 0.044 | 0.031 | 0.06 | 0.996 | 0.0021053 | 0.04 | 0 |
| enron_pipeline | qwen4_off | U_hp | 1000 | 1000 | 0.036 | 0.015 | 0.056 | 0.996 | 0.0021053 | 0.04 | 0 |
| enron_pipeline | qwen4_off | U_hr | 1000 | 1000 | 0.036 | 0.016 | 0.056 | 0.996 | 0.0021053 | 0.04 | 0 |
| enron_pipeline | qwen4_off | U_htp | 1000 | 1000 | 0.14 | 0.103 | 0.185 | 0.996 | 0.0021053 | 0.04 | 0 |
| enron_pipeline | qwen4_low | U_bal | 1000 | 1000 | 0.049 | 0.035975 | 0.064 | 0.999 | 0.0010526 | 0 | 0 |
| enron_pipeline | qwen4_low | U_hp | 1000 | 1000 | 0.045 | 0.029 | 0.062025 | 0.999 | 0.0010526 | 0 | 0 |
| enron_pipeline | qwen4_low | U_hr | 1000 | 1000 | 0.049 | 0.035975 | 0.064 | 0.999 | 0.0010526 | 0 | 0 |
| enron_pipeline | qwen4_low | U_htp | 1000 | 1000 | 0.149 | 0.111 | 0.194 | 0.999 | 0.0010526 | 0 | 0 |
| enron_pipeline | qwen4_high | U_bal | 1000 | 1000 | 0.048 | 0.035 | 0.063 | 0.998 | 0.0021053 | 0 | 0 |
| enron_pipeline | qwen4_high | U_hp | 1000 | 1000 | 0.04 | 0.019975 | 0.058025 | 0.998 | 0.0021053 | 0 | 0 |
| enron_pipeline | qwen4_high | U_hr | 1000 | 1000 | 0.048 | 0.035 | 0.063 | 0.998 | 0.0021053 | 0 | 0 |
| enron_pipeline | qwen4_high | U_htp | 1000 | 1000 | 0.148 | 0.111 | 0.19202 | 0.998 | 0.0021053 | 0 | 0 |
| rotowire_points20 | tdec_2b | U_bal | 4354 | 717 | 0.339 | 0.32284 | 0.3567 | 0.98944 | 0.002149 | 0.025608 | 0 |
| rotowire_points20 | tdec_2b | U_hp | 4354 | 717 | 0.33349 | 0.31624 | 0.3528 | 0.98944 | 0.002149 | 0.025608 | 0 |
| rotowire_points20 | tdec_2b | U_hr | 4354 | 717 | 0.30225 | 0.27879 | 0.32744 | 0.98944 | 0.002149 | 0.025608 | 0 |
| rotowire_points20 | tdec_2b | U_htp | 4354 | 717 | 1.0381 | 0.98987 | 1.0926 | 0.98944 | 0.002149 | 0.025608 | 0 |
| rotowire_points20 | tdec_4b | U_bal | 4354 | 717 | 0.35599 | 0.33988 | 0.37389 | 0.99816 | 0.0014327 | 0.0025608 | 0 |
| rotowire_points20 | tdec_4b | U_hp | 4354 | 717 | 0.35232 | 0.33578 | 0.37013 | 0.99816 | 0.0014327 | 0.0025608 | 0 |
| rotowire_points20 | tdec_4b | U_hr | 4354 | 717 | 0.35232 | 0.33594 | 0.37105 | 0.99816 | 0.0014327 | 0.0025608 | 0 |
| rotowire_points20 | tdec_4b | U_htp | 4354 | 717 | 1.0717 | 1.0232 | 1.1258 | 0.99816 | 0.0014327 | 0.0025608 | 0 |
| rotowire_points20 | tdec_9b | U_bal | 4354 | 717 | 0.35645 | 0.34019 | 0.37396 | 0.99862 | 0.00071633 | 0.0025608 | 0 |
| rotowire_points20 | tdec_9b | U_hp | 4354 | 717 | 0.35462 | 0.33815 | 0.37265 | 0.99862 | 0.00071633 | 0.0025608 | 0 |
| rotowire_points20 | tdec_9b | U_hr | 4354 | 717 | 0.35278 | 0.33677 | 0.37201 | 0.99862 | 0.00071633 | 0.0025608 | 0 |
| rotowire_points20 | tdec_9b | U_htp | 4354 | 717 | 1.0721 | 1.0233 | 1.1263 | 0.99862 | 0.00071633 | 0.0025608 | 0 |
| rotowire_points20 | qwen4_off | U_bal | 4354 | 717 | 0.34359 | 0.32664 | 0.36281 | 0.98783 | 0.014327 | 0.0083227 | 0 |
| rotowire_points20 | qwen4_off | U_hp | 4354 | 717 | 0.30684 | 0.2814 | 0.33438 | 0.98783 | 0.014327 | 0.0083227 | 0 |
| rotowire_points20 | qwen4_off | U_hr | 4354 | 717 | 0.33165 | 0.31322 | 0.35102 | 0.98783 | 0.014327 | 0.0083227 | 0 |
| rotowire_points20 | qwen4_off | U_htp | 4354 | 717 | 1.0551 | 1.0069 | 1.11 | 0.98783 | 0.014327 | 0.0083227 | 0 |
| rotowire_points20 | qwen4_low | U_bal | 4354 | 717 | 0.35737 | 0.34152 | 0.3763 | 0.99931 | 0 | 0.0019206 | 0 |
| rotowire_points20 | qwen4_low | U_hp | 4354 | 717 | 0.35737 | 0.34152 | 0.3763 | 0.99931 | 0 | 0.0019206 | 0 |
| rotowire_points20 | qwen4_low | U_hr | 4354 | 717 | 0.35462 | 0.33824 | 0.3743 | 0.99931 | 0 | 0.0019206 | 0 |
| rotowire_points20 | qwen4_low | U_htp | 4354 | 717 | 1.0735 | 1.0255 | 1.1294 | 0.99931 | 0 | 0.0019206 | 0 |
| rotowire_points20 | qwen4_high | U_bal | 4354 | 717 | 0.35737 | 0.34112 | 0.37527 | 0.99931 | 0 | 0.0019206 | 0 |
| rotowire_points20 | qwen4_high | U_hp | 4354 | 717 | 0.35737 | 0.34112 | 0.37527 | 0.99931 | 0 | 0.0019206 | 0 |
| rotowire_points20 | qwen4_high | U_hr | 4354 | 717 | 0.35462 | 0.33761 | 0.37286 | 0.99931 | 0 | 0.0019206 | 0 |
| rotowire_points20 | qwen4_high | U_htp | 4354 | 717 | 1.0735 | 1.0251 | 1.1278 | 0.99931 | 0 | 0.0019206 | 0 |
| esci_exact | tdec_2b | U_bal | 10028 | 503 | -0.027922 | -0.05554 | 0.0014056 | 0.71919 | 0.15305 | 0.43732 | 0 |
| esci_exact | tdec_2b | U_hp | 10028 | 503 | -0.36498 | -0.41833 | -0.313 | 0.71919 | 0.15305 | 0.43732 | 0 |
| esci_exact | tdec_2b | U_hr | 10028 | 503 | -0.81412 | -0.89791 | -0.71722 | 0.71919 | 0.15305 | 0.43732 | 0 |
| esci_exact | tdec_2b | U_htp | 10028 | 503 | 0.47786 | 0.41105 | 0.5498 | 0.71919 | 0.15305 | 0.43732 | 0 |
| esci_exact | tdec_4b | U_bal | 10028 | 503 | -0.039589 | -0.068766 | -0.009519 | 0.71779 | 0.13693 | 0.46017 | 0 |
| esci_exact | tdec_4b | U_hp | 10028 | 503 | -0.34114 | -0.39293 | -0.29264 | 0.71779 | 0.13693 | 0.46017 | 0 |
| esci_exact | tdec_4b | U_hr | 10028 | 503 | -0.86687 | -0.95919 | -0.76893 | 0.71779 | 0.13693 | 0.46017 | 0 |
| esci_exact | tdec_4b | U_htp | 10028 | 503 | 0.44565 | 0.37447 | 0.51867 | 0.71779 | 0.13693 | 0.46017 | 0 |
| esci_exact | tdec_9b | U_bal | 10028 | 503 | -0.017651 | -0.046277 | 0.012421 | 0.72677 | 0.14418 | 0.43133 | 0 |
| esci_exact | tdec_9b | U_hp | 10028 | 503 | -0.33516 | -0.38933 | -0.28273 | 0.72677 | 0.14418 | 0.43133 | 0 |
| esci_exact | tdec_9b | U_hr | 10028 | 503 | -0.79308 | -0.87479 | -0.69805 | 0.72677 | 0.14418 | 0.43133 | 0 |
| esci_exact | tdec_9b | U_htp | 10028 | 503 | 0.49352 | 0.42403 | 0.56408 | 0.72677 | 0.14418 | 0.43133 | 0 |
| esci_exact | qwen4_off | U_bal | 10028 | 503 | -0.084962 | -0.11379 | -0.056437 | 0.70054 | 0.11719 | 0.52274 | 0 |
| esci_exact | qwen4_off | U_hp | 10028 | 503 | -0.34304 | -0.38986 | -0.29312 | 0.70054 | 0.11719 | 0.52274 | 0 |
| esci_exact | qwen4_off | U_hr | 10028 | 503 | -1.0247 | -1.1098 | -0.92738 | 0.70054 | 0.11719 | 0.52274 | 0 |
| esci_exact | qwen4_off | U_htp | 10028 | 503 | 0.34404 | 0.27492 | 0.41036 | 0.70054 | 0.11719 | 0.52274 | 0 |
| esci_exact | qwen4_low | U_bal | 10028 | 503 | -0.030614 | -0.058826 | -0.00029462 | 0.72228 | 0.13693 | 0.45019 | 0 |
| esci_exact | qwen4_low | U_hp | 10028 | 503 | -0.33217 | -0.38605 | -0.27411 | 0.72228 | 0.13693 | 0.45019 | 0 |
| esci_exact | qwen4_low | U_hr | 10028 | 503 | -0.83995 | -0.92167 | -0.74778 | 0.72228 | 0.13693 | 0.45019 | 0 |
| esci_exact | qwen4_low | U_htp | 10028 | 503 | 0.4636 | 0.39803 | 0.53057 | 0.72228 | 0.13693 | 0.45019 | 0 |
| esci_exact | qwen4_high | U_bal | 10028 | 503 | -0.026725 | -0.056147 | 0.0035803 | 0.72377 | 0.13856 | 0.44486 | 0 |
| esci_exact | qwen4_high | U_hp | 10028 | 503 | -0.33187 | -0.38699 | -0.27387 | 0.72377 | 0.13856 | 0.44486 | 0 |
| esci_exact | qwen4_high | U_hr | 10028 | 503 | -0.82649 | -0.91077 | -0.73131 | 0.72377 | 0.13856 | 0.44486 | 0 |
| esci_exact | qwen4_high | U_htp | 10028 | 503 | 0.47228 | 0.40503 | 0.54269 | 0.72377 | 0.13856 | 0.44486 | 0 |

## Overall paired utility differences

Positive delta means tier_b has higher utility on exactly the same samples.

| task_id | tier_a | tier_b | objective | delta_utility_b_minus_a | ci_lo | ci_hi | fdr_q |
| --- | --- | --- | --- | --- | --- | --- | --- |
| movie_positive | qwen4_off | qwen4_low | U_bal | -0.0112 | -0.019603 | -0.0029975 | 0.028684 |
| movie_positive | qwen4_off | qwen4_low | U_hp | -0.0072 | -0.017805 | 0.0040025 | 0.59799 |
| movie_positive | qwen4_off | qwen4_low | U_hr | -0.0356 | -0.060602 | -0.0115 | 0.0097612 |
| movie_positive | qwen4_off | qwen4_low | U_htp | -0.0234 | -0.040108 | -0.0072975 | 0.010746 |
| movie_positive | qwen4_low | qwen4_high | U_bal | -0.0035 | -0.0104 | 0.0025 | 1 |
| movie_positive | qwen4_low | qwen4_high | U_hp | -0.0047 | -0.013603 | 0.003705 | 1 |
| movie_positive | qwen4_low | qwen4_high | U_hr | -0.0099 | -0.030205 | 0.0085 | 1 |
| movie_positive | qwen4_low | qwen4_high | U_htp | -0.0067 | -0.020207 | 0.005405 | 1 |
| movie_positive | tdec_2b | tdec_4b | U_bal | -0.0069 | -0.0153 | 0.0015025 | 0.29874 |
| movie_positive | tdec_2b | tdec_4b | U_hp | 0.0367 | 0.019595 | 0.053708 | 0.0041923 |
| movie_positive | tdec_2b | tdec_4b | U_hr | -0.0425 | -0.06611 | -0.0189 | 0.0057368 |
| movie_positive | tdec_2b | tdec_4b | U_htp | -0.0247 | -0.040717 | -0.0085975 | 0.024222 |
| movie_positive | tdec_4b | tdec_9b | U_bal | -0.0198 | -0.0278 | -0.012 | 0.0099091 |
| movie_positive | tdec_4b | tdec_9b | U_hp | 0.005 | -0.009 | 0.0188 | 1 |
| movie_positive | tdec_4b | tdec_9b | U_hr | -0.0718 | -0.094205 | -0.049592 | 0.0099091 |
| movie_positive | tdec_4b | tdec_9b | U_htp | -0.0458 | -0.061 | -0.030797 | 0.0099091 |
| movie_positive | tdec_2b | tdec_9b | U_bal | -0.0267 | -0.0359 | -0.0176 | 0.003303 |
| movie_positive | tdec_2b | tdec_9b | U_hp | 0.0417 | 0.023595 | 0.059105 | 0.0029459 |
| movie_positive | tdec_2b | tdec_9b | U_hr | -0.1143 | -0.1397 | -0.089987 | 0.0036333 |
| movie_positive | tdec_2b | tdec_9b | U_htp | -0.0705 | -0.087603 | -0.053995 | 0.0037586 |
| fever_supports | qwen4_off | qwen4_low | U_bal | 0.011176 | 0.0069757 | 0.015528 | 0.0026585 |
| fever_supports | qwen4_off | qwen4_low | U_hp | 0.018677 | 0.010274 | 0.027306 | 0.0057368 |
| fever_supports | qwen4_off | qwen4_low | U_hr | 0.029778 | 0.017702 | 0.04216 | 0.0023191 |
| fever_supports | qwen4_off | qwen4_low | U_htp | 0.020477 | 0.012376 | 0.028878 | 0.0025349 |
| fever_supports | qwen4_low | qwen4_high | U_bal | -0.00030003 | -0.0033022 | 0.0027753 | 1 |
| fever_supports | qwen4_low | qwen4_high | U_hp | 0.0027003 | -0.0029253 | 0.0085527 | 1 |
| fever_supports | qwen4_low | qwen4_high | U_hr | -0.0024002 | -0.010653 | 0.0060775 | 1 |
| fever_supports | qwen4_low | qwen4_high | U_htp | -0.0013501 | -0.0069776 | 0.0042754 | 1 |
| fever_supports | tdec_2b | tdec_4b | U_bal | 0.0048755 | 0.0010482 | 0.0087009 | 0.092231 |
| fever_supports | tdec_2b | tdec_4b | U_hp | 0.018377 | 0.010501 | 0.02641 | 0.0041923 |
| fever_supports | tdec_2b | tdec_4b | U_hr | 0.0078758 | -0.0030772 | 0.018904 | 0.35814 |
| fever_supports | tdec_2b | tdec_4b | U_htp | 0.0063756 | -0.001127 | 0.013801 | 0.24033 |
| fever_supports | tdec_4b | tdec_9b | U_bal | -0.0015002 | -0.0046523 | 0.0016502 | 0.92711 |
| fever_supports | tdec_4b | tdec_9b | U_hp | 0.00090009 | -0.0054774 | 0.0071276 | 1 |
| fever_supports | tdec_4b | tdec_9b | U_hr | -0.0057006 | -0.015077 | 0.0036004 | 0.61545 |
| fever_supports | tdec_4b | tdec_9b | U_htp | -0.0036004 | -0.0097529 | 0.0025521 | 0.65776 |
| fever_supports | tdec_2b | tdec_9b | U_bal | 0.0033753 | -0.00045005 | 0.0072776 | 0.25743 |
| fever_supports | tdec_2b | tdec_9b | U_hp | 0.019277 | 0.010872 | 0.02723 | 0.0029459 |
| fever_supports | tdec_2b | tdec_9b | U_hr | 0.0021752 | -0.0090065 | 0.01268 | 0.88819 |
| fever_supports | tdec_2b | tdec_9b | U_htp | 0.0027753 | -0.0046505 | 0.009976 | 0.71954 |
| enron_entity | qwen4_off | qwen4_low | U_bal | 0.001 | -0.003 | 0.006 | 1 |
| enron_entity | qwen4_off | qwen4_low | U_hp | -0.003 | -0.015 | 0.006 | 1 |
| enron_entity | qwen4_off | qwen4_low | U_hr | 0.005 | -0.003 | 0.018 | 1 |
| enron_entity | qwen4_off | qwen4_low | U_htp | 0.003 | -0.003 | 0.012 | 1 |
| enron_entity | qwen4_low | qwen4_high | U_bal | 0.001 | 0 | 0.003 | 1 |
| enron_entity | qwen4_low | qwen4_high | U_hp | 0.005 | 0 | 0.015 | 1 |
| enron_entity | qwen4_low | qwen4_high | U_hr | 0.001 | 0 | 0.003 | 1 |
| enron_entity | qwen4_low | qwen4_high | U_htp | 0.001 | 0 | 0.003 | 1 |
| enron_entity | tdec_2b | tdec_4b | U_bal | -0.004 | -0.021 | 0.012 | 0.9358 |
| enron_entity | tdec_2b | tdec_4b | U_hp | 0.06 | 0.019 | 0.103 | 0.023696 |
| enron_entity | tdec_2b | tdec_4b | U_hr | -0.044 | -0.086025 | -0.004 | 0.13856 |
| enron_entity | tdec_2b | tdec_4b | U_htp | -0.024 | -0.053 | 0.004 | 0.26699 |
| enron_entity | tdec_4b | tdec_9b | U_bal | 0.029 | 0.012 | 0.047 | 0.0218 |
| enron_entity | tdec_4b | tdec_9b | U_hp | 0.033 | 0.014 | 0.055 | 0.0654 |
| enron_entity | tdec_4b | tdec_9b | U_hr | 0.085 | 0.036 | 0.139 | 0.015571 |
| enron_entity | tdec_4b | tdec_9b | U_htp | 0.057 | 0.024 | 0.093 | 0.017211 |
| enron_entity | tdec_2b | tdec_9b | U_bal | 0.025 | 0.009 | 0.04 | 0.014217 |
| enron_entity | tdec_2b | tdec_9b | U_hp | 0.093 | 0.052975 | 0.13702 | 0.0029459 |
| enron_entity | tdec_2b | tdec_9b | U_hr | 0.041 | 0 | 0.083025 | 0.12542 |
| enron_entity | tdec_2b | tdec_9b | U_htp | 0.033 | 0.006 | 0.061 | 0.083453 |
| enron_pipeline | qwen4_off | qwen4_low | U_bal | 0.005 | 0 | 0.013 | 0.46548 |
| enron_pipeline | qwen4_off | qwen4_low | U_hp | 0.009 | 0 | 0.023 | 0.69255 |
| enron_pipeline | qwen4_off | qwen4_low | U_hr | 0.013 | 0 | 0.036025 | 0.47324 |
| enron_pipeline | qwen4_off | qwen4_low | U_htp | 0.009 | 0 | 0.024025 | 0.46638 |
| enron_pipeline | qwen4_low | qwen4_high | U_bal | -0.001 | -0.003 | 0 | 1 |
| enron_pipeline | qwen4_low | qwen4_high | U_hp | -0.005 | -0.015 | 0 | 1 |
| enron_pipeline | qwen4_low | qwen4_high | U_hr | -0.001 | -0.003 | 0 | 1 |
| enron_pipeline | qwen4_low | qwen4_high | U_htp | -0.001 | -0.003 | 0 | 1 |
| enron_pipeline | tdec_2b | tdec_4b | U_bal | 0.024 | 0.008975 | 0.039 | 0.0218 |
| enron_pipeline | tdec_2b | tdec_4b | U_hp | 0.12 | 0.066 | 0.17602 | 0.0041923 |
| enron_pipeline | tdec_2b | tdec_4b | U_hr | 0.024 | -0.011025 | 0.058 | 0.397 |
| enron_pipeline | tdec_2b | tdec_4b | U_htp | 0.024 | -0.001 | 0.048 | 0.19931 |
| enron_pipeline | tdec_4b | tdec_9b | U_bal | 0.013 | 0.005 | 0.023 | 0.037731 |
| enron_pipeline | tdec_4b | tdec_9b | U_hp | 0.033 | 0.012 | 0.057025 | 0.089182 |
| enron_pipeline | tdec_4b | tdec_9b | U_hr | 0.029 | 0.008 | 0.055 | 0.031645 |
| enron_pipeline | tdec_4b | tdec_9b | U_htp | 0.021 | 0.007 | 0.039 | 0.035036 |
| enron_pipeline | tdec_2b | tdec_9b | U_bal | 0.037 | 0.022 | 0.052 | 0.003303 |
| enron_pipeline | tdec_2b | tdec_9b | U_hp | 0.153 | 0.101 | 0.20802 | 0.0029459 |
| enron_pipeline | tdec_2b | tdec_9b | U_hr | 0.053 | 0.021 | 0.09 | 0.012976 |
| enron_pipeline | tdec_2b | tdec_9b | U_htp | 0.045 | 0.021 | 0.070025 | 0.0064118 |
| rotowire_points20 | qwen4_off | qwen4_low | U_bal | 0.01378 | 0.0095936 | 0.018698 | 0.0026585 |
| rotowire_points20 | qwen4_off | qwen4_low | U_hp | 0.050528 | 0.035803 | 0.067173 | 0.0057368 |
| rotowire_points20 | qwen4_off | qwen4_low | U_hr | 0.022967 | 0.013202 | 0.034095 | 0.0023191 |
| rotowire_points20 | qwen4_off | qwen4_low | U_htp | 0.018374 | 0.011629 | 0.026214 | 0.0025349 |
| rotowire_points20 | qwen4_low | qwen4_high | U_bal | 0 | -0.0013746 | 0.0013719 | 1 |
| rotowire_points20 | qwen4_low | qwen4_high | U_hp | 0 | -0.0013746 | 0.0013719 | 1 |
| rotowire_points20 | qwen4_low | qwen4_high | U_hr | 0 | -0.0041238 | 0.0041157 | 1 |
| rotowire_points20 | qwen4_low | qwen4_high | U_htp | 0 | -0.0027492 | 0.0027438 | 1 |
| rotowire_points20 | tdec_2b | tdec_4b | U_bal | 0.016996 | 0.011079 | 0.022905 | 0.0090833 |
| rotowire_points20 | tdec_2b | tdec_4b | U_hp | 0.018833 | 0.010566 | 0.027305 | 0.0041923 |
| rotowire_points20 | tdec_2b | tdec_4b | U_hr | 0.050069 | 0.03307 | 0.067332 | 0.0057368 |
| rotowire_points20 | tdec_2b | tdec_4b | U_htp | 0.033532 | 0.022164 | 0.045118 | 0.0099091 |
| rotowire_points20 | tdec_4b | tdec_9b | U_bal | 0.00045935 | -0.00095294 | 0.002059 | 1 |
| rotowire_points20 | tdec_4b | tdec_9b | U_hp | 0.0022967 | -0.0020265 | 0.0070136 | 1 |
| rotowire_points20 | tdec_4b | tdec_9b | U_hr | 0.00045935 | -0.0034485 | 0.0046128 | 1 |
| rotowire_points20 | tdec_4b | tdec_9b | U_htp | 0.00045935 | -0.0022687 | 0.0032363 | 1 |
| rotowire_points20 | tdec_2b | tdec_9b | U_bal | 0.017455 | 0.011603 | 0.023203 | 0.003303 |
| rotowire_points20 | tdec_2b | tdec_9b | U_hp | 0.02113 | 0.013342 | 0.029407 | 0.0029459 |
| rotowire_points20 | tdec_2b | tdec_9b | U_hr | 0.050528 | 0.033484 | 0.067103 | 0.0036333 |
| rotowire_points20 | tdec_2b | tdec_9b | U_htp | 0.033992 | 0.022511 | 0.04507 | 0.0037586 |
| esci_exact | qwen4_off | qwen4_low | U_bal | 0.054348 | 0.041305 | 0.068416 | 0.0026585 |
| esci_exact | qwen4_off | qwen4_low | U_hp | 0.01087 | -0.014717 | 0.03808 | 0.93985 |
| esci_exact | qwen4_off | qwen4_low | U_hr | 0.18478 | 0.14716 | 0.22634 | 0.0023191 |
| esci_exact | qwen4_off | qwen4_low | U_htp | 0.11957 | 0.09405 | 0.14701 | 0.0025349 |
| esci_exact | qwen4_low | qwen4_high | U_bal | 0.0038891 | -0.002646 | 0.010787 | 1 |
| esci_exact | qwen4_low | qwen4_high | U_hp | 0.00029916 | -0.013015 | 0.014379 | 1 |
| esci_exact | qwen4_low | qwen4_high | U_hr | 0.013462 | -0.0035341 | 0.032627 | 1 |
| esci_exact | qwen4_low | qwen4_high | U_htp | 0.0086757 | -0.0031053 | 0.021803 | 1 |
| esci_exact | tdec_2b | tdec_4b | U_bal | -0.011667 | -0.028135 | 0.0037314 | 0.35947 |
| esci_exact | tdec_2b | tdec_4b | U_hp | 0.023833 | -0.0040265 | 0.051937 | 0.24066 |
| esci_exact | tdec_2b | tdec_4b | U_hr | -0.052752 | -0.10337 | -0.0057626 | 0.13162 |
| esci_exact | tdec_2b | tdec_4b | U_htp | -0.03221 | -0.064801 | -0.0012855 | 0.18035 |
| esci_exact | tdec_4b | tdec_9b | U_bal | 0.021939 | 0.0080585 | 0.037524 | 0.02725 |
| esci_exact | tdec_4b | tdec_9b | U_hp | 0.0059832 | -0.018407 | 0.030756 | 1 |
| esci_exact | tdec_4b | tdec_9b | U_hr | 0.073793 | 0.028827 | 0.12381 | 0.015571 |
| esci_exact | tdec_4b | tdec_9b | U_htp | 0.047866 | 0.01826 | 0.080296 | 0.020762 |
| esci_exact | tdec_2b | tdec_9b | U_bal | 0.010271 | -0.0051957 | 0.027146 | 0.39042 |
| esci_exact | tdec_2b | tdec_9b | U_hp | 0.029817 | 0.0037286 | 0.058901 | 0.095653 |
| esci_exact | tdec_2b | tdec_9b | U_hr | 0.021041 | -0.027864 | 0.069925 | 0.65816 |
| esci_exact | tdec_2b | tdec_9b | U_htp | 0.015656 | -0.016508 | 0.049435 | 0.57015 |

## Bucket findings supported by the configured checks

The following table is selected mechanically: group-aware q < alpha, sufficient items/groups, and absolute utility difference above the configured practical-effect threshold. This is exploratory selection, not independent confirmation or a deployable routing rule.

| task_id | feature | bin | n | n_groups | tier_a | tier_b | mode | objective | delta_utility_b_minus_a | ci_lo | ci_hi | fdr_q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enron_entity | keyword_overlap | Q2 | 155 | 155 | tdec_4b | tdec_9b | fixed | U_hr | 0.54194 | 0.23226 | 0.89032 | 0.024773 |
| enron_entity | keyword_overlap | Q2 | 155 | 155 | tdec_2b | tdec_4b | fixed | U_hr | -0.37419 | -0.64532 | -0.10968 | 0.034063 |
| enron_entity | keyword_overlap | Q2 | 155 | 155 | tdec_4b | tdec_9b | fixed | U_htp | 0.36129 | 0.15484 | 0.59355 | 0.024773 |
| enron_entity | bm25 | Q4 | 250 | 250 | tdec_4b | tdec_9b | fixed | U_hr | 0.336 | 0.12 | 0.552 | 0.015571 |
| enron_entity | keyword_overlap | Q2 | 155 | 155 | tdec_2b | tdec_9b | oof_tau | U_hp | 0.28387 | 0.18065 | 0.4 | 0.0041923 |
| enron_pipeline | keyword_overlap | Q2 | 155 | 155 | tdec_2b | tdec_9b | fixed | U_hp | 0.27742 | 0.11597 | 0.46468 | 0.0066735 |
| esci_exact | total_char_len__x__bm25 | Q4/Q2 | 654 | 251 | qwen4_off | qwen4_low | fixed | U_hr | 0.27064 | 0.13193 | 0.43775 | 0.0023191 |
| enron_pipeline | negation_cnt | Q2 | 175 | 175 | tdec_2b | tdec_9b | fixed | U_hp | 0.25714 | 0.10286 | 0.44586 | 0.0097321 |
| movie_positive | contrast_cnt | Q2 | 370 | 370 | tdec_4b | tdec_9b | fixed | U_hr | -0.25135 | -0.40007 | -0.13243 | 0.015571 |
| esci_exact | total_char_len__x__bm25 | Q3/Q3 | 659 | 244 | qwen4_off | qwen4_low | fixed | U_hr | 0.25038 | 0.12329 | 0.38038 | 0.0023191 |
| enron_entity | keyword_overlap | Q2 | 155 | 155 | tdec_2b | tdec_4b | fixed | U_htp | -0.24516 | -0.42581 | -0.070968 | 0.034063 |
| enron_pipeline | keyword_overlap | Q2 | 155 | 155 | tdec_2b | tdec_9b | oof_tau | U_hp | 0.24516 | 0.15484 | 0.34839 | 0.0041923 |
| esci_exact | total_char_len__x__bm25 | Q2/Q2 | 656 | 254 | qwen4_off | qwen4_low | fixed | U_hr | 0.24085 | 0.11649 | 0.38315 | 0.0023191 |
| esci_exact | tfidf_cos | Q2 | 2507 | 432 | qwen4_off | qwen4_low | fixed | U_hr | 0.23973 | 0.16513 | 0.31103 | 0.0023191 |
| enron_pipeline | keyword_overlap | Q2 | 155 | 155 | tdec_4b | tdec_9b | oof_tau | U_hp | 0.23871 | 0.12903 | 0.36774 | 0.013625 |
| esci_exact | total_char_len__x__bm25 | Q1/Q3 | 494 | 216 | tdec_2b | tdec_4b | fixed | U_hr | -0.23684 | -0.41475 | -0.067899 | 0.041676 |
| enron_pipeline | bm25 | Q4 | 250 | 250 | tdec_2b | tdec_9b | fixed | U_hp | 0.232 | 0.108 | 0.3681 | 0.0029459 |
| enron_entity | bm25 | Q4 | 250 | 250 | tdec_2b | tdec_4b | fixed | U_hr | -0.232 | -0.4001 | -0.0799 | 0.034063 |
| enron_entity | bm25 | Q4 | 250 | 250 | tdec_4b | tdec_9b | fixed | U_htp | 0.224 | 0.08 | 0.368 | 0.017211 |
| esci_exact | total_char_len__x__bm25 | Q2/Q1 | 660 | 226 | qwen4_off | qwen4_low | fixed | U_hr | 0.22273 | 0.06943 | 0.42418 | 0.010746 |
| enron_pipeline | tfidf_cos | Q2 | 250 | 250 | tdec_2b | tdec_9b | fixed | U_hp | 0.216 | 0.1 | 0.348 | 0.0029459 |
| esci_exact | total_char_len__x__bm25 | Q3/Q1 | 539 | 207 | qwen4_off | qwen4_low | fixed | U_hr | 0.21521 | 0.089491 | 0.3649 | 0.0039636 |
| esci_exact | total_char_len__x__bm25 | Q1/Q3 | 494 | 216 | tdec_4b | tdec_9b | fixed | U_hr | 0.21457 | 0.075645 | 0.36874 | 0.028435 |
| esci_exact | entity_name_overlap | Q3 | 2703 | 358 | qwen4_off | qwen4_low | fixed | U_hr | 0.21384 | 0.1495 | 0.28855 | 0.0023191 |
| esci_exact | total_char_len | Q4 | 2506 | 417 | qwen4_off | qwen4_low | fixed | U_hr | 0.21189 | 0.14006 | 0.29731 | 0.0023191 |
| esci_exact | constraint_cnt | Q1 | 4799 | 247 | qwen4_off | qwen4_low | fixed | U_hr | 0.21046 | 0.14273 | 0.28464 | 0.0023191 |
| esci_exact | bm25 | Q2 | 2507 | 415 | qwen4_off | qwen4_low | fixed | U_hr | 0.20862 | 0.13805 | 0.28607 | 0.0023191 |
| enron_entity | tfidf_cos | Q1 | 250 | 250 | tdec_2b | tdec_9b | fixed | U_hp | 0.208 | 0.1 | 0.3361 | 0.0029459 |
| esci_exact | total_char_len | Q3 | 2503 | 460 | qwen4_off | qwen4_low | fixed | U_hr | 0.20735 | 0.14683 | 0.27358 | 0.0023191 |
| esci_exact | keyword_overlap | Q3 | 2508 | 366 | qwen4_off | qwen4_low | fixed | U_hr | 0.20694 | 0.137 | 0.27745 | 0.0023191 |
| enron_entity | keyword_overlap | Q2 | 155 | 155 | tdec_2b | tdec_4b | oof_tau | U_hp | 0.20645 | 0.090323 | 0.32258 | 0.011474 |
| esci_exact | tfidf_cos | Q1 | 2507 | 376 | qwen4_off | qwen4_low | fixed | U_hr | 0.20622 | 0.12115 | 0.29494 | 0.0023191 |
| enron_pipeline | bm25 | Q1 | 250 | 250 | tdec_2b | tdec_9b | fixed | U_hp | 0.2 | 0.08 | 0.32 | 0.0066735 |
| enron_pipeline | tfidf_cos | Q1 | 250 | 250 | tdec_2b | tdec_9b | fixed | U_hp | 0.2 | 0.08 | 0.32 | 0.0083846 |
| enron_entity | bm25 | Q1 | 250 | 250 | tdec_2b | tdec_4b | fixed | U_hp | 0.2 | 0.08 | 0.32 | 0.01473 |
| enron_pipeline | total_char_len | Q1 | 250 | 250 | tdec_2b | tdec_9b | fixed | U_hp | 0.2 | 0.08 | 0.32 | 0.0083846 |
| enron_entity | tfidf_cos | Q1 | 250 | 250 | tdec_2b | tdec_4b | fixed | U_hp | 0.2 | 0.1 | 0.32 | 0.0096176 |
| enron_entity | bm25 | Q1 | 250 | 250 | tdec_2b | tdec_9b | fixed | U_hp | 0.2 | 0.08 | 0.32 | 0.0097321 |
| esci_exact | total_char_len__x__bm25 | Q4/Q4 | 668 | 176 | qwen4_off | qwen4_low | fixed | U_hr | 0.1991 | 0.10083 | 0.30876 | 0.0039636 |
| esci_exact | total_char_len__x__bm25 | Q3/Q4 | 694 | 205 | qwen4_off | qwen4_low | fixed | U_hr | 0.19741 | 0.088913 | 0.31509 | 0.0023191 |
| enron_entity | tfidf_cos | Q3 | 250 | 250 | tdec_4b | tdec_9b | fixed | U_hr | 0.196 | 0.072 | 0.324 | 0.03052 |
| esci_exact | bm25 | Q3 | 2507 | 417 | qwen4_off | qwen4_low | fixed | U_hr | 0.19386 | 0.12955 | 0.26132 | 0.0023191 |
| esci_exact | total_char_len__x__bm25 | Q4/Q3 | 731 | 226 | qwen4_off | qwen4_low | fixed | U_hr | 0.19289 | 0.096744 | 0.31279 | 0.0023191 |
| esci_exact | total_char_len | Q1 | 2508 | 432 | tdec_2b | tdec_4b | fixed | U_hr | -0.19258 | -0.27777 | -0.10454 | 0.0057368 |
| enron_entity | total_char_len__x__bm25 | Q4/Q4 | 136 | 136 | tdec_2b | tdec_4b | oof_tau | U_hp | 0.19118 | 0.10294 | 0.27941 | 0.0109 |
| esci_exact | keyword_overlap | Q4 | 2475 | 351 | qwen4_off | qwen4_low | fixed | U_hr | 0.19071 | 0.12487 | 0.26085 | 0.0023191 |
| esci_exact | negation_cnt | Q3 | 2174 | 399 | qwen4_off | qwen4_low | fixed | U_hr | 0.19043 | 0.11684 | 0.26657 | 0.0023191 |
| esci_exact | bm25 | Q1 | 2507 | 354 | qwen4_off | qwen4_low | fixed | U_hr | 0.18987 | 0.10382 | 0.29131 | 0.0023191 |
| esci_exact | entity_name_overlap | Q1 | 3168 | 397 | qwen4_off | qwen4_low | fixed | U_hr | 0.18845 | 0.11436 | 0.2716 | 0.0023191 |
| esci_exact | negation_cnt | Q1 | 6575 | 498 | qwen4_off | qwen4_low | fixed | U_hr | 0.18829 | 0.14337 | 0.24023 | 0.0023191 |
| esci_exact | constraint_cnt | Q2 | 2541 | 133 | qwen4_off | qwen4_low | fixed | U_hr | 0.18811 | 0.10632 | 0.28128 | 0.0023191 |
| esci_exact | entity_name_overlap | Q4 | 2301 | 333 | qwen4_off | qwen4_low | fixed | U_hr | 0.18774 | 0.12076 | 0.2605 | 0.0023191 |
| esci_exact | total_char_len__x__bm25 | Q1/Q2 | 586 | 236 | tdec_2b | tdec_9b | fixed | U_hr | -0.18601 | -0.3249 | -0.049917 | 0.036333 |
| esci_exact | overall | all | 10028 | 503 | qwen4_off | qwen4_low | fixed | U_hr | 0.18478 | 0.14716 | 0.22634 | 0.0023191 |
| esci_exact | contrast_cnt | Q1 | 10028 | 503 | qwen4_off | qwen4_low | fixed | U_hr | 0.18478 | 0.14716 | 0.22634 | 0.0023191 |
| esci_exact | keyword_overlap | Q1 | 3175 | 400 | qwen4_off | qwen4_low | fixed | U_hr | 0.18268 | 0.11355 | 0.26419 | 0.0023191 |
| esci_exact | total_char_len__x__bm25 | Q2/Q3 | 623 | 251 | qwen4_off | qwen4_low | fixed | U_hr | 0.18138 | 0.083855 | 0.29309 | 0.0039636 |
| enron_entity | keyword_overlap | Q2 | 155 | 155 | tdec_4b | tdec_9b | fixed | U_bal | 0.18065 | 0.077419 | 0.29677 | 0.02725 |
| esci_exact | total_char_len | Q2 | 2511 | 460 | qwen4_off | qwen4_low | fixed | U_hr | 0.18041 | 0.11107 | 0.25667 | 0.0023191 |
| enron_pipeline | bm25 | Q1 | 250 | 250 | tdec_2b | tdec_4b | fixed | U_hp | 0.18 | 0.06 | 0.3 | 0.046714 |
| enron_pipeline | tfidf_cos | Q1 | 250 | 250 | tdec_2b | tdec_4b | fixed | U_hp | 0.18 | 0.06 | 0.3 | 0.048862 |
| enron_pipeline | bm25 | Q4 | 250 | 250 | tdec_2b | tdec_4b | fixed | U_hp | 0.18 | 0.048 | 0.324 | 0.037019 |
| enron_pipeline | total_char_len | Q1 | 250 | 250 | tdec_2b | tdec_4b | fixed | U_hp | 0.18 | 0.06 | 0.3 | 0.023696 |
| enron_entity | bm25 | Q4 | 250 | 250 | tdec_2b | tdec_9b | oof_tau | U_hp | 0.176 | 0.104 | 0.2482 | 0.0041923 |
| esci_exact | total_char_len__x__bm25 | Q4/Q2 | 654 | 251 | qwen4_off | qwen4_low | fixed | U_htp | 0.17278 | 0.080752 | 0.28422 | 0.0041923 |
| enron_pipeline | total_char_len | Q2 | 250 | 250 | tdec_2b | tdec_9b | fixed | U_hp | 0.172 | 0.056 | 0.304 | 0.01478 |
| esci_exact | tfidf_cos | Q3 | 2507 | 440 | qwen4_off | qwen4_low | fixed | U_hr | 0.17152 | 0.10905 | 0.23796 | 0.0023191 |
| esci_exact | total_char_len__x__bm25 | Q3/Q2 | 611 | 249 | qwen4_off | qwen4_low | fixed | U_hr | 0.1653 | 0.03514 | 0.29355 | 0.028613 |
| movie_positive | contrast_cnt | Q2 | 370 | 370 | tdec_4b | tdec_9b | fixed | U_htp | -0.16486 | -0.26493 | -0.083784 | 0.016769 |
| enron_pipeline | tfidf_cos | Q2 | 250 | 250 | tdec_2b | tdec_4b | fixed | U_hp | 0.16 | 0.06 | 0.26 | 0.024979 |
| esci_exact | total_char_len__x__bm25 | Q3/Q4 | 694 | 205 | tdec_2b | tdec_9b | oof_tau | U_hp | 0.15994 | 0.078097 | 0.25178 | 0.0072667 |
| esci_exact | total_char_len__x__bm25 | Q3/Q3 | 659 | 244 | qwen4_off | qwen4_low | fixed | U_htp | 0.15933 | 0.072884 | 0.24739 | 0.0025349 |
| esci_exact | total_char_len__x__bm25 | Q2/Q2 | 656 | 254 | qwen4_off | qwen4_low | fixed | U_htp | 0.15854 | 0.074874 | 0.25805 | 0.0025349 |
| esci_exact | keyword_overlap | Q3 | 2508 | 366 | tdec_4b | tdec_9b | fixed | U_hr | 0.1575 | 0.06125 | 0.25012 | 0.015571 |
| enron_pipeline | contrast_cnt | Q1 | 795 | 795 | tdec_2b | tdec_9b | fixed | U_hp | 0.15723 | 0.098082 | 0.21887 | 0.0029459 |
| esci_exact | negation_cnt | Q2 | 1279 | 396 | qwen4_off | qwen4_low | fixed | U_hr | 0.15715 | 0.075287 | 0.24838 | 0.0023191 |
| esci_exact | tfidf_cos | Q2 | 2507 | 432 | qwen4_off | qwen4_low | fixed | U_htp | 0.15596 | 0.10455 | 0.20349 | 0.0025349 |
| esci_exact | total_char_len__x__bm25 | Q1/Q3 | 494 | 216 | tdec_2b | tdec_4b | fixed | U_htp | -0.15587 | -0.27546 | -0.042351 | 0.044882 |
| esci_exact | total_char_len__x__bm25 | Q1/Q1 | 855 | 233 | qwen4_off | qwen4_low | fixed | U_hr | 0.15556 | 0.043774 | 0.26953 | 0.019149 |
| enron_entity | keyword_overlap | Q2 | 155 | 155 | tdec_2b | tdec_4b | oof_tau | U_bal | 0.15484 | 0.077419 | 0.23871 | 0.0051905 |

## Does the upgrade gain differ between feature buckets?

Compare gains directly, rather than comparing whether each bucket separately has a significant upgrade. Positive values below mean the lowest feature bucket has a larger upgrade gain than the highest.

| task_id | feature | tier_a | tier_b | mode | objective | delta_gain_lower_minus_upper | ci_lo | ci_hi | fdr_q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enron_pipeline | bm25 | tdec_2b | tdec_9b | oof_tau | U_hp | -0.152 | -0.22137 | -0.086948 | 0.011322 |
| enron_pipeline | keyword_overlap | tdec_2b | tdec_9b | oof_tau | U_hp | -0.24279 | -0.34979 | -0.14485 | 0.011322 |
| enron_entity | keyword_overlap | tdec_2b | tdec_9b | oof_tau | U_hp | -0.26375 | -0.3786 | -0.15588 | 0.011322 |
| movie_positive | total_char_len | tdec_4b | tdec_9b | oof_tau | U_hp | 0.074841 | 0.035548 | 0.11467 | 0.022644 |
| enron_pipeline | bm25 | tdec_4b | tdec_9b | oof_tau | U_hp | -0.148 | -0.22267 | -0.087331 | 0.022644 |
| enron_pipeline | keyword_overlap | tdec_4b | tdec_9b | oof_tau | U_hp | -0.23279 | -0.3467 | -0.13503 | 0.022644 |
| enron_entity | bm25 | tdec_2b | tdec_9b | oof_tau | U_hp | -0.136 | -0.23017 | -0.052552 | 0.025475 |
| movie_positive | total_char_len | tdec_4b | tdec_9b | fixed | U_hr | 0.10647 | 0.045565 | 0.17045 | 0.033966 |
| enron_pipeline | keyword_overlap | tdec_2b | tdec_9b | oof_tau | U_bal | -0.12075 | -0.2006 | -0.053434 | 0.033966 |
| enron_entity | keyword_overlap | tdec_2b | tdec_4b | oof_tau | U_bal | -0.15484 | -0.24391 | -0.072801 | 0.033966 |
| enron_entity | keyword_overlap | tdec_2b | tdec_9b | oof_tau | U_bal | -0.13655 | -0.22108 | -0.060462 | 0.033966 |
| movie_positive | total_char_len | tdec_4b | tdec_9b | fixed | U_bal | 0.04025 | 0.018757 | 0.063011 | 0.033966 |
| movie_positive | total_char_len | tdec_4b | tdec_9b | fixed | U_htp | 0.073361 | 0.032741 | 0.11693 | 0.033966 |
| fever_supports | total_char_len | tdec_2b | tdec_9b | fixed | U_hp | -0.04353 | -0.065924 | -0.019194 | 0.033966 |
| enron_entity | tfidf_cos | tdec_2b | tdec_9b | fixed | U_hp | 0.224 | 0.095891 | 0.36314 | 0.033966 |
| movie_positive | total_char_len | tdec_4b | tdec_9b | fixed | U_hp | 0.068809 | 0.029208 | 0.10952 | 0.033966 |
| enron_entity | keyword_overlap | tdec_4b | tdec_9b | fixed | U_htp | -0.36011 | -0.56773 | -0.14244 | 0.045288 |
| enron_entity | keyword_overlap | tdec_4b | tdec_9b | fixed | U_hr | -0.54075 | -0.85161 | -0.21424 | 0.045288 |
| enron_entity | keyword_overlap | tdec_4b | tdec_9b | fixed | U_hp | -0.17473 | -0.27898 | -0.06666 | 0.045288 |
| enron_entity | keyword_overlap | tdec_4b | tdec_9b | fixed | U_bal | -0.17946 | -0.28385 | -0.070634 | 0.045288 |
| enron_entity | bm25 | tdec_4b | tdec_9b | fixed | U_hr | -0.336 | -0.54311 | -0.13819 | 0.045288 |
| enron_entity | bm25 | tdec_4b | tdec_9b | fixed | U_htp | -0.224 | -0.36207 | -0.092126 | 0.045288 |
| enron_entity | bm25 | tdec_4b | tdec_9b | fixed | U_bal | -0.112 | -0.18104 | -0.046063 | 0.045288 |
| enron_entity | bm25 | tdec_4b | tdec_9b | fixed | U_hp | -0.112 | -0.18104 | -0.046063 | 0.045288 |

## Artifacts and limits

- `bucket_metrics.csv`: every bucket/strategy/objective, including low-sample flags and failed outputs.
- `paired_utility_differences.csv`: paired utility differences, cluster-bootstrap intervals and cluster-swap p-values.
- `gain_heterogeneity.csv`: direct lowest-vs-highest bucket gain contrasts.
- `bin_definitions.json`: label-blind edges, missing bins and both axes of two-dimensional buckets.
- `analysis_manifest.json`: complete config, input hashes and analysis provenance.

BH correction is applied within each (model pair, decision mode, utility objective) family across all reported slices; heterogeneity contrasts form separate families. Quantile edges collapse ties instead of inventing four equally sized bins. Cost, latency, economic crossovers and cost-based winner maps are outside this experiment.

- Exploratory analysis; previously inspected labels are not a new holdout.

- OOF uncertainty is conditional on fitted calibration; raw/fixed is the primary comparison.

- Cluster swaps assume exchangeability of model outcomes at the group level.

- Grouping follows E14 query/game IDs; cross-query reused products are not independent new evidence.

- No cost, latency, economic thresholds, or causal architecture claims are estimated.
