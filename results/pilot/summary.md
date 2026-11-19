# Results summary: run `pilot`

Model requested: `deepseek-chat` via deepseek; parameters `{"model": "deepseek-chat", "temperature": 0.0, "top_p": 1.0, "max_tokens": 64, "n": 1, "stream": false, "response_format": {"type": "json_object"}}`.
Subjects: 30 issues (`experiments/pilot_ids.csv`); trials: 1 (seeds [101]).

## Outcome counts per trial

| strategy | trial | scheduled | completed | valid | invalid_output | empty_output | incomplete_output | infrastructure_failure | common_set_n |
|---|---|---|---|---|---|---|---|---|---|
| zero_shot | 1 | 30 | 30 | 30 | 0 | 0 | 0 | 0 | 30 |
| fixed_3shot | 1 | 30 | 30 | 30 | 0 | 0 | 0 | 0 | 30 |
| retrieved_balanced | 1 | 30 | 30 | 30 | 0 | 0 | 0 | 0 | 30 |
| retrieved_topk | 1 | 30 | 30 | 30 | 0 | 0 | 0 | 0 | 30 |

## Classification quality (mean ± SD over trials; baselines are deterministic)

| method | accuracy % | macro-F1 % | bug F1 % | feature F1 % | question F1 % | valid % |
|---|---|---|---|---|---|---|
| A zero-shot | 70.0 | 68.0 | 69.0 | 88.9 | 46.2 | 100.0 |
| B fixed 3-shot | 73.3 | 74.1 | 66.7 | 88.9 | 66.7 | 100.0 |
| C retrieved 3-shot (one per class) | 76.7 | 77.4 | 69.6 | 88.9 | 73.7 | 100.0 |
| D retrieved top-3 | 80.0 | 80.4 | 72.7 | 94.7 | 73.7 | 100.0 |

## Macro-F1 % per repository

| repo | fixed_3shot | retrieved_balanced | retrieved_topk | zero_shot |
|---|---|---|---|---|
| bitcoin/bitcoin | 82.2 | 82.2 | 66.7 | 82.2 |
| facebook/react | 100.0 | 100.0 | 100.0 | 100.0 |
| microsoft/vscode | 46.7 | 66.7 | 82.2 | 55.6 |
| opencv/opencv | 66.7 | 66.7 | 82.2 | 41.3 |
| tensorflow/tensorflow | 66.7 | 66.7 | 66.7 | 41.3 |

## Resource use

| strategy | responses | prompt_tokens_mean | prompt_tokens_median | completion_tokens_mean | cache_hit_share | latency_median_s | retries_total | infrastructure_failures | estimated_cost_usd |
|---|---|---|---|---|---|---|---|---|---|
| zero_shot | 30 | 687 | 562 | 6 | 16.8 | 1.01 | 0 | 0 | 0.0050 |
| fixed_3shot | 30 | 1597 | 1530 | 6 | 52.9 | 1.13 | 0 | 0 | 0.0071 |
| retrieved_balanced | 30 | 2001 | 1780 | 6 | 11.1 | 1.02 | 0 | 0 | 0.0152 |
| retrieved_topk | 30 | 1996 | 1673 | 6 | 7.5 | 1.07 | 0 | 0 | 0.0157 |

## Paired comparisons

Differences are A minus B in percentage points, averaged over trials; 95% CI from a stratified cluster bootstrap (2000 resamples, seed 2026). McNemar exact test on trial 1; p_holm is Holm-adjusted over all listed comparisons.

| rq | comparison | macro_f1_diff_pp | macro_f1_ci_low_pp | macro_f1_ci_high_pp | accuracy_diff_pp | a_only_correct | b_only_correct | p_value | p_holm |
|---|---|---|---|---|---|---|---|---|---|
| RQ2 (primary) | retrieved_balanced - fixed_3shot | 3.3 | 0.0 | 7.0 | 3.3 | 1 | 0 | 1.0000 | 1.0000 |
| RQ2 | retrieved_balanced - zero_shot | 9.4 | -1.9 | 21.4 | 6.7 | 4 | 2 | 0.6875 | 1.0000 |
| RQ2 | fixed_3shot - zero_shot | 6.1 | -4.9 | 17.6 | 3.3 | 3 | 2 | 1.0000 | 1.0000 |
| RQ2 | retrieved_topk - retrieved_balanced | 3.0 | -3.8 | 9.8 | 3.3 | 2 | 1 | 1.0000 | 1.0000 |

## Prompt-token differences (A minus B, mean per issue, 95% CI)

| comparison | mean_prompt_token_diff | ci_low | ci_high |
|---|---|---|---|
| retrieved_balanced - fixed_3shot | 403.6 | 291.6 | 511.5 |
| retrieved_balanced - zero_shot | 1313.6 | 1201.6 | 1421.5 |
| fixed_3shot - zero_shot | 910.0 | 910.0 | 910.0 |
| retrieved_topk - retrieved_balanced | -4.9 | -88.3 | 83.0 |

Figures: fig_confusion_matrices.png, fig_per_repo_macro_f1.png, fig_prompt_tokens.png.
