# Results summary: run `demo`

Model requested: `deepseek-chat` via deepseek; parameters `{"model": "deepseek-chat", "temperature": 0.0, "top_p": 1.0, "max_tokens": 64, "n": 1, "stream": false, "response_format": {"type": "json_object"}}`.
Subjects: 5 issues (`experiments/demo_ids.csv`); trials: 1 (seeds [101]).

## Outcome counts per trial

| strategy | trial | scheduled | completed | valid | invalid_output | empty_output | incomplete_output | infrastructure_failure | common_set_n |
|---|---|---|---|---|---|---|---|---|---|
| zero_shot | 1 | 5 | 5 | 5 | 0 | 0 | 0 | 0 | 5 |
| fixed_3shot | 1 | 5 | 5 | 5 | 0 | 0 | 0 | 0 | 5 |
| retrieved_balanced | 1 | 5 | 5 | 5 | 0 | 0 | 0 | 0 | 5 |
| retrieved_topk | 1 | 5 | 5 | 5 | 0 | 0 | 0 | 0 | 5 |

## Classification quality (mean ± SD over trials; baselines are deterministic)

| method | accuracy % | macro-F1 % | bug F1 % | feature F1 % | question F1 % | valid % |
|---|---|---|---|---|---|---|
| A zero-shot | 80.0 | 82.2 | 80.0 | 66.7 | 100.0 | 100.0 |
| B fixed 3-shot | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| C retrieved 3-shot (one per class) | 80.0 | 82.2 | 80.0 | 66.7 | 100.0 | 100.0 |
| D retrieved top-3 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| tfidf_lr_pooled | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| tfidf_lr_per_repo | 60.0 | 44.4 | 66.7 | 66.7 | 0.0 | 100.0 |
| knn3_vote | 80.0 | 82.2 | 66.7 | 80.0 | 100.0 | 100.0 |
| constant_bug | 40.0 | 19.0 | 57.1 | 0.0 | 0.0 | 100.0 |

## Macro-F1 % per repository

| repo | constant_bug | fixed_3shot | knn3_vote | retrieved_balanced | retrieved_topk | tfidf_lr_per_repo | tfidf_lr_pooled | zero_shot |
|---|---|---|---|---|---|---|---|---|
| bitcoin/bitcoin | 33.3 | 33.3 | 0.0 | 33.3 | 33.3 | 0.0 | 33.3 | 33.3 |
| facebook/react | 0.0 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 |
| microsoft/vscode | 0.0 | 33.3 | 33.3 | 33.3 | 33.3 | 0.0 | 33.3 | 33.3 |
| opencv/opencv | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 |
| tensorflow/tensorflow | 0.0 | 33.3 | 33.3 | 0.0 | 33.3 | 33.3 | 33.3 | 0.0 |

## Resource use

| strategy | responses | prompt_tokens_mean | prompt_tokens_median | completion_tokens_mean | cache_hit_share | latency_median_s | retries_total | infrastructure_failures | estimated_cost_usd |
|---|---|---|---|---|---|---|---|---|---|
| zero_shot | 5 | 474 | 442 | 6 | 16.2 | 1.00 | 0 | 0 | 0.0006 |
| fixed_3shot | 5 | 1384 | 1394 | 6 | 18.5 | 0.91 | 0 | 0 | 0.0016 |
| retrieved_balanced | 5 | 1372 | 1432 | 6 | 5.6 | 1.14 | 0 | 0 | 0.0018 |
| retrieved_topk | 5 | 1386 | 1597 | 6 | 5.5 | 0.99 | 0 | 0 | 0.0019 |

## Paired comparisons

Differences are A minus B in percentage points, averaged over trials; 95% CI from a stratified cluster bootstrap (2000 resamples, seed 2026). McNemar exact test on trial 1; p_holm is Holm-adjusted over all listed comparisons.

| rq | comparison | macro_f1_diff_pp | macro_f1_ci_low_pp | macro_f1_ci_high_pp | accuracy_diff_pp | a_only_correct | b_only_correct | p_value | p_holm |
|---|---|---|---|---|---|---|---|---|---|
| RQ2 (primary) | retrieved_balanced - fixed_3shot | -17.8 | -17.8 | -17.8 | -20.0 | 0 | 1 | 1.0000 | 1.0000 |
| RQ2 | retrieved_balanced - zero_shot | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 1.0000 | 1.0000 |
| RQ2 | fixed_3shot - zero_shot | 17.8 | 17.8 | 17.8 | 20.0 | 1 | 0 | 1.0000 | 1.0000 |
| RQ2 | retrieved_topk - retrieved_balanced | 17.8 | 17.8 | 17.8 | 20.0 | 1 | 0 | 1.0000 | 1.0000 |
| RQ1 | zero_shot - tfidf_lr_pooled | -17.8 | -17.8 | -17.8 | -20.0 | 0 | 1 | 1.0000 | 1.0000 |
| RQ1 | fixed_3shot - tfidf_lr_pooled | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 1.0000 | 1.0000 |
| RQ1 | retrieved_balanced - tfidf_lr_pooled | -17.8 | -17.8 | -17.8 | -20.0 | 0 | 1 | 1.0000 | 1.0000 |
| RQ1 | retrieved_topk - tfidf_lr_pooled | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 1.0000 | 1.0000 |

## Prompt-token differences (A minus B, mean per issue, 95% CI)

| comparison | mean_prompt_token_diff | ci_low | ci_high |
|---|---|---|---|
| retrieved_balanced - fixed_3shot | -11.8 | -11.8 | -11.8 |
| retrieved_balanced - zero_shot | 898.2 | 898.2 | 898.2 |
| fixed_3shot - zero_shot | 910.0 | 910.0 | 910.0 |
| retrieved_topk - retrieved_balanced | 14.0 | 14.0 | 14.0 |

Figures: fig_confusion_matrices.png, fig_per_repo_macro_f1.png, fig_prompt_tokens.png.
