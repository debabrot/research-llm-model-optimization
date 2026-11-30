# Results summary

5 seeds per dataset. Lower RMSE is better.

## Per-arm means

| dataset | arm | test RMSE (mean ± sd) | val RMSE | cal RMSE | gap (test−cal) | test RMSE vs truth | leaves edited | runtime s |
|---|---|---|---|---|---|---|---|---|
| delivery | original | 4.2917 ± 0.0882 | 4.3446 | 4.2181 | +0.0736 | 1.4197 | 0.0 | 0.00 |
| delivery | random_opt | 4.2953 ± 0.0854 | 4.3385 | 4.2085 | +0.0868 | 1.4262 | 10.0 | 0.10 |
| delivery | sparse_opt | 4.2988 ± 0.0950 | 4.3343 | 4.1779 | +0.1208 | 1.4385 | 4.4 | 0.12 |
| delivery | refit | 4.2907 ± 0.0887 | 4.3469 | 4.2126 | +0.0781 | 1.4227 | 4260.0 | 0.22 |
| delivery | retrain | 4.2893 ± 0.1136 | 4.3062 | 3.5902 | +0.6991 | 1.3664 | – | 0.27 |
| delivery | llm_select/named | 4.2914 ± 0.0897 | 4.3358 | 4.2006 | +0.0908 | 1.4151 | 9.2 | 44.71 |
| delivery | llm_select/anon | 4.2914 ± 0.0967 | 4.3340 | 4.1983 | +0.0931 | 1.4219 | 10.0 | 51.97 |
| delivery | llm_direct/named | 4.3079 ± 0.0968 | 4.3530 | 4.1839 | +0.1241 | 1.4437 | 8.4 | 64.16 |
| delivery | llm_direct/anon | 4.3763 ± 0.1148 | 4.3964 | 4.1615 | +0.2148 | 1.6158 | 6.6 | 115.89 |
| california | original | 0.4586 ± 0.0056 | 0.4731 | 0.4637 | -0.0050 | – | 0.0 | 0.00 |
| california | random_opt | 0.4588 ± 0.0056 | 0.4725 | 0.4629 | -0.0042 | – | 10.0 | 0.47 |
| california | sparse_opt | 0.4585 ± 0.0055 | 0.4724 | 0.4587 | -0.0002 | – | 5.2 | 0.54 |
| california | refit | 0.4583 ± 0.0053 | 0.4731 | 0.4591 | -0.0009 | – | 19689.0 | 0.69 |
| california | retrain | 0.4502 ± 0.0053 | 0.4633 | 0.2904 | +0.1598 | – | – | 0.82 |
| california | llm_select/named | 0.4585 ± 0.0057 | 0.4726 | 0.4611 | -0.0026 | – | 9.6 | 59.70 |
| california | llm_select/anon | 0.4588 ± 0.0060 | 0.4723 | 0.4594 | -0.0006 | – | 10.0 | 43.81 |
| california | llm_direct/named | 0.4613 ± 0.0053 | 0.4745 | 0.4580 | +0.0033 | – | 9.2 | 94.48 |
| california | llm_direct/anon | 0.4607 ± 0.0084 | 0.4746 | 0.4596 | +0.0011 | – | 10.0 | 65.70 |

## Paired differences in test RMSE (a − b; negative = a better)

Decisions (PLAN §8) use the seed-clustered CI. LLM rows: Q1 vs sparse_opt, Q2 vs original, Q3 vs retrain; named − anon is the semantics check.

| dataset | a − b | mean diff | rel. % | 95% bootstrap CI | CI excl. 0 | seed-clustered CI | excl. 0 | a wins | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|---|
| california | random_opt − original | +0.0001 | +0.03% | [-0.0002, +0.0004] | no | [-0.0002, +0.0004] | no | 2/5 | 0.625 |
| delivery | random_opt − original | +0.0037 | +0.09% | [-0.0019, +0.0129] | no | [-0.0019, +0.0129] | no | 3/5 | 1.000 |
| california | sparse_opt − original | -0.0001 | -0.02% | [-0.0008, +0.0005] | no | [-0.0008, +0.0005] | no | 3/5 | 1.000 |
| delivery | sparse_opt − original | +0.0071 | +0.16% | [+0.0012, +0.0150] | yes | [+0.0012, +0.0150] | yes | 0/5 | 0.062 |
| california | sparse_opt − random_opt | -0.0002 | -0.05% | [-0.0007, +0.0001] | no | [-0.0007, +0.0001] | no | 3/5 | 0.625 |
| delivery | sparse_opt − random_opt | +0.0034 | +0.08% | [-0.0108, +0.0158] | no | [-0.0108, +0.0158] | no | 1/5 | 0.438 |
| california | refit − original | -0.0004 | -0.08% | [-0.0009, -0.0000] | yes | [-0.0009, -0.0000] | yes | 4/5 | 0.188 |
| delivery | refit − original | -0.0009 | -0.02% | [-0.0024, +0.0005] | no | [-0.0024, +0.0005] | no | 3/5 | 0.312 |
| california | retrain − original | -0.0084 | -1.84% | [-0.0109, -0.0061] | yes | [-0.0109, -0.0061] | yes | 5/5 | 0.062 |
| delivery | retrain − original | -0.0023 | -0.06% | [-0.0242, +0.0195] | no | [-0.0242, +0.0195] | no | 3/5 | 1.000 |
| california | sparse_opt − retrain | +0.0083 | +1.85% | [+0.0066, +0.0102] | yes | [+0.0066, +0.0102] | yes | 0/5 | 0.062 |
| delivery | sparse_opt − retrain | +0.0094 | +0.23% | [-0.0079, +0.0261] | no | [-0.0079, +0.0261] | no | 2/5 | 0.438 |
| california | llm_select/named − sparse_opt | -0.0000 | -0.01% | [-0.0006, +0.0006] | no | [-0.0006, +0.0006] | no | 3/5 | 1.000 |
| delivery | llm_select/named − sparse_opt | -0.0074 | -0.17% | [-0.0132, -0.0035] | yes | [-0.0132, -0.0035] | yes | 5/5 | 0.062 |
| california | llm_select/named − original | -0.0001 | -0.03% | [-0.0004, +0.0002] | no | [-0.0004, +0.0002] | no | 3/5 | 0.625 |
| delivery | llm_select/named − original | -0.0003 | -0.01% | [-0.0033, +0.0026] | no | [-0.0033, +0.0026] | no | 3/5 | 1.000 |
| california | llm_select/named − retrain | +0.0083 | +1.84% | [+0.0060, +0.0107] | yes | [+0.0060, +0.0107] | yes | 0/5 | 0.062 |
| delivery | llm_select/named − retrain | +0.0020 | +0.06% | [-0.0178, +0.0219] | no | [-0.0178, +0.0219] | no | 2/5 | 1.000 |
| california | llm_direct/named − sparse_opt | +0.0027 | +0.59% | [+0.0015, +0.0042] | yes | [+0.0015, +0.0042] | yes | 0/5 | 0.062 |
| delivery | llm_direct/named − sparse_opt | +0.0092 | +0.21% | [-0.0025, +0.0226] | no | [-0.0025, +0.0226] | no | 2/5 | 0.438 |
| california | llm_direct/named − original | +0.0026 | +0.57% | [+0.0016, +0.0043] | yes | [+0.0016, +0.0043] | yes | 0/5 | 0.062 |
| delivery | llm_direct/named − original | +0.0163 | +0.38% | [+0.0074, +0.0282] | yes | [+0.0074, +0.0282] | yes | 0/5 | 0.062 |
| california | llm_direct/named − retrain | +0.0110 | +2.45% | [+0.0091, +0.0130] | yes | [+0.0091, +0.0130] | yes | 0/5 | 0.062 |
| delivery | llm_direct/named − retrain | +0.0186 | +0.44% | [+0.0010, +0.0341] | yes | [+0.0010, +0.0341] | yes | 1/5 | 0.125 |
| california | llm_select/named − llm_select/anon | -0.0003 | -0.06% | [-0.0009, +0.0002] | no | [-0.0009, +0.0002] | no | 2/5 | 0.812 |
| delivery | llm_select/named − llm_select/anon | -0.0001 | +0.00% | [-0.0072, +0.0044] | no | [-0.0072, +0.0044] | no | 1/5 | 0.625 |
| california | llm_direct/named − llm_direct/anon | +0.0006 | +0.14% | [-0.0030, +0.0038] | no | [-0.0030, +0.0038] | no | 1/5 | 0.625 |
| delivery | llm_direct/named − llm_direct/anon | -0.0684 | -1.54% | [-0.1289, -0.0079] | yes | [-0.1289, -0.0079] | yes | 3/5 | 0.312 |

## LLM usage

| dataset | arm | runs | calls | tokens in | tokens out | cost USD | failed cands |
|---|---|---|---|---|---|---|---|
| delivery | llm_select/named | 5 | 25 | 114,239 | 46,878 | 0.0476 | 0/50 |
| delivery | llm_select/anon | 5 | 26 | 117,734 | 63,333 | 0.0590 | 0/50 |
| delivery | llm_direct/named | 5 | 31 | 162,207 | 119,902 | 0.1164 | 0/50 |
| delivery | llm_direct/anon | 5 | 29 | 147,905 | 137,918 | 0.1025 | 5/50 |
| california | llm_select/named | 5 | 28 | 139,806 | 74,610 | 0.0786 | 0/50 |
| california | llm_select/anon | 5 | 26 | 121,083 | 57,208 | 0.0587 | 0/50 |
| california | llm_direct/named | 5 | 27 | 126,256 | 109,031 | 0.0860 | 0/50 |
| california | llm_direct/anon | 5 | 30 | 152,784 | 119,166 | 0.0992 | 5/50 |

Total: 222 calls, 1,082,014 tokens in, 728,046 out, $0.6479 (billed this run: $0.6099).

## Base models

- california: 1014–1578 trees; seeds hitting the round cap: 0
- delivery: 245–322 trees; seeds hitting the round cap: 0
