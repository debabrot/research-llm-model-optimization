# Results summary

1 seeds per dataset. Lower RMSE is better.

## Per-arm means

| dataset | arm | test RMSE (mean ± sd) | val RMSE | cal RMSE | gap (test−cal) | test RMSE vs truth | leaves edited | runtime s |
|---|---|---|---|---|---|---|---|---|
| delivery | original | 4.2394 ± nan | 4.4499 | 4.2508 | -0.0114 | 1.4689 | 0.0 | 0.00 |
| delivery | random_opt | 4.2612 ± nan | 4.4419 | 4.2377 | +0.0235 | 1.4820 | 10.0 | 0.09 |
| delivery | sparse_opt | 4.2395 ± nan | 4.4496 | 4.2459 | -0.0064 | 1.4682 | 5.0 | 0.10 |
| delivery | refit | 4.2360 ± nan | 4.4608 | 4.2425 | -0.0065 | 1.4740 | 4005.0 | 0.21 |
| delivery | retrain | 4.2164 ± nan | 4.4243 | 3.6870 | +0.5294 | 1.4137 | – | 0.23 |
| delivery | llm_select/named | 4.2356 ± 0.0032 | 4.4424 | 4.2393 | -0.0037 | 1.4642 | 6.7 | 0.18 |
| delivery | llm_select/anon | 4.2395 ± 0.0058 | 4.4466 | 4.2368 | +0.0027 | 1.4747 | 5.0 | 0.20 |
| delivery | llm_direct/named | 4.2396 ± 0.0006 | 4.4464 | 4.2486 | -0.0090 | 1.4658 | 4.0 | 0.06 |
| delivery | llm_direct/anon | 4.2340 ± 0.0048 | 4.4471 | 4.2435 | -0.0095 | 1.4621 | 4.3 | 0.06 |

## Paired differences in test RMSE (a − b; negative = a better)

| dataset | a − b | mean diff | rel. % | 95% bootstrap CI | CI excl. 0 | seed-clustered CI | excl. 0 | a wins | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|---|
| delivery | random_opt − original | +0.0218 | +0.52% | [+nan, +nan] | no | [+nan, +nan] | no | 0/1 | 1.000 |
| delivery | sparse_opt − original | +0.0002 | +0.00% | [+nan, +nan] | no | [+nan, +nan] | no | 0/1 | 1.000 |
| delivery | sparse_opt − random_opt | -0.0217 | -0.51% | [+nan, +nan] | no | [+nan, +nan] | no | 1/1 | 1.000 |
| delivery | refit − original | -0.0034 | -0.08% | [+nan, +nan] | no | [+nan, +nan] | no | 1/1 | 1.000 |
| delivery | retrain − original | -0.0229 | -0.54% | [+nan, +nan] | no | [+nan, +nan] | no | 1/1 | 1.000 |
| delivery | sparse_opt − retrain | +0.0231 | +0.55% | [+nan, +nan] | no | [+nan, +nan] | no | 0/1 | 1.000 |
| delivery | llm_select/named − sparse_opt | -0.0039 | -0.09% | [-0.0061, -0.0003] | yes | [+nan, +nan] | no | 3/3 | 0.250 |
| delivery | llm_select/named − original | -0.0038 | -0.09% | [-0.0059, -0.0002] | yes | [+nan, +nan] | no | 3/3 | 0.250 |
| delivery | llm_select/named − retrain | +0.0192 | +0.45% | [+0.0170, +0.0228] | yes | [+nan, +nan] | no | 0/3 | 0.250 |
| delivery | llm_select/named − llm_select/anon | -0.0039 | -0.09% | [-0.0061, -0.0003] | yes | [+nan, +nan] | no | 3/3 | 0.250 |
| delivery | llm_direct/named − sparse_opt | +0.0001 | +0.00% | [-0.0004, +0.0008] | no | [+nan, +nan] | no | 2/3 | 1.000 |
| delivery | llm_direct/named − llm_direct/anon | +0.0056 | +0.13% | [+0.0051, +0.0063] | yes | [+nan, +nan] | no | 0/3 | 0.250 |

## LLM usage

| dataset | arm | runs | calls | tokens in | tokens out | cost USD | failed cands |
|---|---|---|---|---|---|---|---|
| delivery | llm_select/named | 3 | 18 | 42,049 | 3,008 | 0.0060 | 0/30 |
| delivery | llm_select/anon | 3 | 18 | 35,528 | 3,267 | 0.0055 | 0/30 |
| delivery | llm_direct/named | 3 | 18 | 42,481 | 4,088 | 0.0067 | 0/30 |
| delivery | llm_direct/anon | 3 | 18 | 35,870 | 3,869 | 0.0059 | 0/30 |

Total: 72 calls, 155,928 tokens in, 14,232 out, $0.0241 (billed this run: $0.0000).

## Base models

- delivery: 267–267 trees; seeds hitting the round cap: 0
