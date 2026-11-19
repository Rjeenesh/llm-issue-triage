# Results summary: run `full`

Model requested: `deepseek-chat` via deepseek; parameters `{"model": "deepseek-chat", "temperature": 0.0, "top_p": 1.0, "max_tokens": 64, "n": 1, "stream": false, "response_format": {"type": "json_object"}}`.
Subjects: 300 issues (`experiments/eval_subset_ids.csv`); trials: 3 (seeds [101, 102, 103]).

## Outcome counts per trial

| strategy | trial | scheduled | completed | valid | invalid_output | empty_output | incomplete_output | infrastructure_failure | common_set_n |
|---|---|---|---|---|---|---|---|---|---|
| zero_shot | 1 | 300 | 300 | 300 | 0 | 0 | 0 | 0 | 300 |
| zero_shot | 2 | 300 | 300 | 300 | 0 | 0 | 0 | 0 | 300 |
| zero_shot | 3 | 300 | 300 | 300 | 0 | 0 | 0 | 0 | 300 |
| fixed_3shot | 1 | 300 | 300 | 300 | 0 | 0 | 0 | 0 | 300 |
| fixed_3shot | 2 | 300 | 300 | 300 | 0 | 0 | 0 | 0 | 300 |
| fixed_3shot | 3 | 300 | 300 | 300 | 0 | 0 | 0 | 0 | 300 |
| retrieved_balanced | 1 | 300 | 300 | 300 | 0 | 0 | 0 | 0 | 300 |
| retrieved_balanced | 2 | 300 | 300 | 300 | 0 | 0 | 0 | 0 | 300 |
| retrieved_balanced | 3 | 300 | 300 | 300 | 0 | 0 | 0 | 0 | 300 |
| retrieved_topk | 1 | 300 | 300 | 300 | 0 | 0 | 0 | 0 | 300 |
| retrieved_topk | 2 | 300 | 300 | 300 | 0 | 0 | 0 | 0 | 300 |
| retrieved_topk | 3 | 300 | 300 | 300 | 0 | 0 | 0 | 0 | 300 |

## Classification quality (mean ± SD over trials; baselines are deterministic)

| method | accuracy % | macro-F1 % | bug F1 % | feature F1 % | question F1 % | valid % |
|---|---|---|---|---|---|---|
| A zero-shot | 77.2 ± 0.4 | 76.7 ± 0.4 | 77.2 | 84.0 | 69.0 | 100.0 |
| B fixed 3-shot | 78.9 ± 1.1 | 78.5 ± 1.2 | 79.7 | 84.1 | 71.6 | 100.0 |
| C retrieved 3-shot (one per class) | 80.1 ± 0.2 | 80.0 ± 0.2 | 79.8 | 84.7 | 75.4 | 100.0 |
| D retrieved top-3 | 79.3 ± 0.3 | 79.0 ± 0.5 | 80.1 | 84.5 | 72.4 | 100.0 |
| tfidf_lr_pooled | 76.7 | 76.6 | 81.8 | 76.3 | 71.8 | 100.0 |
| tfidf_lr_per_repo | 76.3 | 76.4 | 78.5 | 77.2 | 73.4 | 100.0 |
| knn3_vote | 66.0 | 65.8 | 63.7 | 69.1 | 64.7 | 100.0 |
| constant_bug | 33.3 | 16.7 | 50.0 | 0.0 | 0.0 | 100.0 |

## Macro-F1 % per repository

| repo | constant_bug | fixed_3shot | knn3_vote | retrieved_balanced | retrieved_topk | tfidf_lr_per_repo | tfidf_lr_pooled | zero_shot |
|---|---|---|---|---|---|---|---|---|
| bitcoin/bitcoin | 16.7 | 77.7 | 71.5 | 76.7 | 76.4 | 78.3 | 80.3 | 76.0 |
| facebook/react | 16.7 | 79.5 | 74.8 | 81.7 | 79.9 | 81.9 | 74.8 | 80.3 |
| microsoft/vscode | 16.7 | 73.4 | 61.1 | 75.5 | 75.5 | 69.8 | 68.2 | 68.9 |
| opencv/opencv | 16.7 | 79.4 | 58.6 | 78.7 | 79.8 | 69.7 | 76.9 | 71.4 |
| tensorflow/tensorflow | 16.7 | 81.4 | 61.7 | 85.5 | 82.1 | 82.0 | 83.6 | 84.9 |

## Repeated-run consistency (%)

| strategy | eligible_n | consistency | strict_consistency | consistent_and_correct | consistent_but_wrong |
|---|---|---|---|---|---|
| zero_shot | 300 | 97.3 | 97.3 | 75.7 | 21.7 |
| fixed_3shot | 300 | 97.0 | 97.0 | 77.3 | 19.7 |
| retrieved_balanced | 300 | 98.7 | 98.7 | 79.3 | 19.3 |
| retrieved_topk | 300 | 97.0 | 97.0 | 78.0 | 19.0 |

## Resource use

| strategy | responses | prompt_tokens_mean | prompt_tokens_median | completion_tokens_mean | cache_hit_share | latency_median_s | retries_total | infrastructure_failures | estimated_cost_usd |
|---|---|---|---|---|---|---|---|---|---|
| zero_shot | 900 | 684 | 460 | 6 | 53.2 | 1.02 | 0 | 0 | 0.0920 |
| fixed_3shot | 900 | 1594 | 1433 | 6 | 77.5 | 1.02 | 0 | 0 | 0.1239 |
| retrieved_balanced | 900 | 1784 | 1518 | 6 | 66.8 | 1.03 | 0 | 0 | 0.1817 |
| retrieved_topk | 900 | 1724 | 1396 | 6 | 64.4 | 1.02 | 1 | 0 | 0.1848 |

## Paired comparisons

Differences are A minus B in percentage points, averaged over trials; 95% CI from a stratified cluster bootstrap (2000 resamples, seed 2026). McNemar exact test on trial 1; p_holm is Holm-adjusted over all listed comparisons.

| rq | comparison | macro_f1_diff_pp | macro_f1_ci_low_pp | macro_f1_ci_high_pp | accuracy_diff_pp | a_only_correct | b_only_correct | p_value | p_holm |
|---|---|---|---|---|---|---|---|---|---|
| RQ2 (primary) | retrieved_balanced - fixed_3shot | 1.5 | -1.1 | 4.3 | 1.2 | 12 | 5 | 0.1435 | 1.0000 |
| RQ2 | retrieved_balanced - zero_shot | 3.2 | 0.8 | 5.7 | 2.9 | 13 | 4 | 0.0490 | 0.3923 |
| RQ2 | fixed_3shot - zero_shot | 1.7 | -0.7 | 4.2 | 1.7 | 9 | 7 | 0.8036 | 1.0000 |
| RQ2 | retrieved_topk - retrieved_balanced | -1.0 | -3.0 | 1.0 | -0.8 | 4 | 5 | 1.0000 | 1.0000 |
| RQ1 | zero_shot - tfidf_lr_pooled | 0.1 | -5.4 | 5.6 | 0.6 | 42 | 41 | 1.0000 | 1.0000 |
| RQ1 | fixed_3shot - tfidf_lr_pooled | 1.8 | -3.4 | 7.2 | 2.2 | 41 | 38 | 0.8221 | 1.0000 |
| RQ1 | retrieved_balanced - tfidf_lr_pooled | 3.3 | -1.8 | 8.7 | 3.4 | 44 | 34 | 0.3082 | 1.0000 |
| RQ1 | retrieved_topk - tfidf_lr_pooled | 2.3 | -3.0 | 7.9 | 2.7 | 43 | 34 | 0.3620 | 1.0000 |

## Prompt-token differences (A minus B, mean per issue, 95% CI)

| comparison | mean_prompt_token_diff | ci_low | ci_high |
|---|---|---|---|
| retrieved_balanced - fixed_3shot | 190.8 | 142.9 | 239.7 |
| retrieved_balanced - zero_shot | 1100.8 | 1052.9 | 1149.7 |
| fixed_3shot - zero_shot | 910.0 | 910.0 | 910.0 |
| retrieved_topk - retrieved_balanced | -60.0 | -95.9 | -25.9 |

Figures: fig_confusion_matrices.png, fig_per_repo_macro_f1.png, fig_prompt_tokens.png.
