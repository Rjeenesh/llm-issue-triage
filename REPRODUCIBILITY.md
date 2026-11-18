# Reproducibility guide

Everything runs on **Windows** from Command Prompt or PowerShell (or by double-clicking the
`.bat` files). No Bash, WSL, Docker or manual folder creation is needed.

## Quick start (instructor workflow)

1. Extract the ZIP file. Any folder works, including paths with spaces.
2. Run **`setup.bat`**. It takes 2-4 minutes on the first run.
3. Open the new **`.env`** file (`notepad .env`) and paste the DeepSeek key after
   `DEEPSEEK_API_KEY=`, for example `DEEPSEEK_API_KEY=sk-...`, with no quotes. Save.
4. Run **`run_all.bat`**. It takes about 3-5 minutes and uses 24 API requests (well under US$0.01).

`run_all.bat` ends with a PASSED/FAILED summary for each stage and lists where every output was written.

## 1. Required software

| Software | Version | Notes |
|---|---|---|
| Windows | 10 or 11 | Command Prompt or PowerShell |
| Python | 3.12, 3.13 (tested) or 3.14, 64-bit | from https://www.python.org/downloads/windows/ - tick "Add python.exe to PATH". `setup.bat` finds it through the `py` launcher or `python` |
| Python packages | pinned in `requirements.txt` | openai 3.55.1, pandas 3.1.1, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2, jsonschema 4.26.0, python-dotenv 1.2.4, pytest 9.2.0. Installed automatically into `.venv` |
| Internet | - | pypi.org, raw.githubusercontent.com, api.deepseek.com |
| DeepSeek API key | - | https://platform.deepseek.com, with a small prepaid balance |

## 2. Setup (`setup.bat`)

`setup.bat` does the following and stops with a clear `[ERROR]` message if a step fails:

1. finds Python 3.12+ (tries `py -3.13`, `py -3.12`, `py -3.14`, then `python`);
2. creates the virtual environment `.venv` (reused if present);
3. installs `requirements.txt` into `.venv`;
4. creates `data\`, `results\`, `outputs\` and the `examples\` sub-folders;
5. copies `.env.example` to `.env`; an existing `.env` is never overwritten;
6. downloads the two NLBSE'24 CSV files from the pinned GitHub revision
   `2927bc67eb42db8affd16eaf3e5a6d74f3063961`, checks their SHA-256 hashes (listed in
   `config\data_config.json`), audits them and rebuilds every selection in `experiments\`
   deterministically (same seeds, same files).

It is safe to run `setup.bat` again. If the download is blocked, save `issues_train.csv` and
`issues_test.csv` from the URLs in `config\data_config.json` into `data\raw\` and rerun. The hash
check confirms the files are correct.

## 3. API key

`.env` is the only file you need to edit:

```
DEEPSEEK_API_KEY=sk-your-key-here
DEEPSEEK_MODEL=
DEEPSEEK_BASE_URL=
```

Leave the two optional lines empty to use `config\model_config.json` (`deepseek-chat`,
`https://api.deepseek.com`). The key is never written to logs or result files.

## 4. Run the system on the sample input (`run.bat`)

```
run.bat                              uses examples\input\sample_issue.json
run.bat path\to\my_issue.json        your own issue: {"repo": "...", "title": "...", "body": "..."}
```

This classifies the issue with all four strategies (4 requests, about 10 seconds). It writes
a complete trace to `outputs\run_<date>_<time>\` and copies it over the sample files in `examples\`.

**Sample input:** `examples\input\sample_issue.json` is NLBSE'24 test issue `test-1128`
(bitcoin/bitcoin, "Intermittent failure in validation_chainstatemanager unit test"). Its
reference label, *bug*, is not in the file; it is in `data\processed\labels.csv`.

### What each sample file shows (one traced execution)

| Step | File |
|---|---|
| 1. Input | `examples\input\sample_issue.json` |
| 2. Input validator output (normalised record, length flags; no label) | `examples\intermediate\module_A_to_B.json` |
| 3. Examples chosen per strategy, with similarity scores | `examples\intermediate\module_B_to_C.json` |
| 4. Exact request per strategy (model, parameters, messages) | `examples\intermediate\module_C_to_D.json` |
| 5. **Actual prompt sent** (strategy C, readable + exact JSON payload) | `examples\prompts\sample_prompt.txt` (others: `sample_prompt_<strategy>.txt`) |
| 6. **Raw LLM response** before processing, plus the validator's result | `examples\llm_responses\sample_llm_response.txt` (+ per strategy) |
| 7. API adapter result (raw content, finish reason, tokens, latency, attempts) | `examples\intermediate\module_D_to_E.json` |
| 8. Validation result per strategy | `examples\intermediate\module_E_to_F.json` |
| 9. Log of the whole execution | `examples\logs\sample_run.log` |
| 10. Final output | `examples\output\sample_output.json`, `examples\output\sample_review.csv` |

`examples\intermediate\README.txt` explains the component letters. The sample output was
produced by `run.bat` from `sample_issue.json` with the prompts in `prompts\` and the examples
shown in `module_B_to_C.json`. Each new run writes to `outputs\run_*\` and refreshes `examples\`.

## 5. Complete reproducibility workflow (`run_all.bat`)

| Stage | What it does | API requests | Time |
|---|---|---|---|
| 0 | environment check: Python version, packages, prepared data, key present | 0 | seconds |
| 1 | `pytest -q tests` (41 offline tests) | 0 | ~10 s |
| 2 | `run.bat` sample, full trace into `examples\` | 4 | ~10-20 s |
| 3 | `run_experiment_demo.bat` (5 issues x 4 strategies x 1 trial, then metrics) | 20 | ~1 min |
| 4 | `run_analysis.bat` (baselines + metrics/statistics for every run in `results\raw\`) | 0 | ~2 min |

The full experiment is not part of `run_all.bat` because it makes 3,600 requests. Its stored raw
results (`results\raw\full\`) are included and re-analysed in Stage 4, so every number in the
report is regenerated from raw data.

## 6. Experiments

```
run_experiment_demo.bat          20 requests, ~1 minute, < US$0.01  (fresh run each time)
run_experiment.bat               full experiment used in the report (asks for confirmation)
run_experiment.bat full /y       same, without the confirmation prompt
run_experiment.bat pilot         30 training issues x 4 strategies (120 requests)
run_experiment.bat full_test     optional: 1,500 test issues, strategies A and C (3,000 requests)
```

Before starting, `run_experiment.bat` prints an offline estimate of tokens and worst-case cost.
The run is **resumable**: if the window is closed, the network drops or the balance runs out, run
the same command again. Recorded requests are skipped, and runs that ended in an infrastructure
failure are retried. After 5 consecutive infrastructure failures, or on a key/balance/model error,
the run pauses (exit code 3) with an explanation.

Experiment flow for each scheduled (issue, strategy, trial):
load subject -> retrieve or select examples -> build prompt -> DeepSeek request (with retries) ->
validate -> append to `attempts.jsonl` / `outcomes.jsonl` -> (after all) join labels -> metrics.

| Run | Subjects | Requests | Approx. time (1 worker) | Approx. cost* |
|---|---|---|---|---|
| demo | 5 test issues | 20 | 1 min | < $0.01 |
| pilot | 30 training issues | 120 | 3-5 min | ~$0.05 |
| **full** | **300 test issues (20 per repo x class)** | **3,600** | **1.5-3 h** | **~$1.40 worst case** |
| full_test | 1,500 test issues | 3,000 | 1.5-2.5 h | ~$1.00 |

\*Estimated from prompt length at the prices in `config\model_config.json` with no cache discount.
DeepSeek's automatic prefix caching usually lowers this. The actual cost of each run, based on
the token usage DeepSeek reports, is in `results\<run>\resources.csv`.

## 7. Statistical analysis (`run_analysis.bat`)

This needs no API key and makes no LLM requests. It:

1. trains and evaluates the baselines on all 1,500 test issues. The results go to
   `results\baselines\baseline_metrics_full_test.csv`, `baseline_predictions.csv` and
   `baseline_model_selection.json` (hyper-parameters chosen by 5-fold cross-validation on training data);
2. for every run in `results\raw\`, writes `results\<run>\`:

| File | Content |
|---|---|
| `summary.md` | all report tables in one readable file |
| `metrics_by_trial.csv`, `metrics_summary.csv` | outcome counts, accuracy, macro-F1, per-class P/R/F1, valid-output rate, end-to-end success (mean +/- SD over trials) + baselines on the same issues |
| `per_repo_macro_f1.csv` | macro-F1 per repository and method |
| `consistency.csv` | 3-trial agreement, strict consistency, consistent-but-wrong |
| `resources.csv`, `token_differences.csv` | tokens, cache share, latency, retries, failures, cost |
| `statistical_tests.csv` | paired cluster-bootstrap 95% CIs (2,000 resamples, seed 2026) for macro-F1 and accuracy differences; exact McNemar tests with Holm correction |
| `confusion_matrices.csv`, `fig_*.png` | confusion matrices, per-repository chart, prompt-token distribution |
| `predictions_long.csv`, `review_export.csv` | one row per prediction; maintainer review sheet |

## 8. Where outputs are generated

| Folder | Created by |
|---|---|
| `outputs\run_<timestamp>\` | `run.bat` (every run kept) |
| `examples\` | refreshed by `run.bat` from the latest run |
| `results\raw\<run>\` | `run_experiment*.bat` (raw, append-only) |
| `results\<run>\` | `run_analysis.bat` / end of `run_experiment*.bat` |
| `results\baselines\` | `run_analysis.bat` |
| `data\processed\`, `experiments\` | `setup.bat` (deterministic) |

## 9. Troubleshooting

| Message | Fix |
|---|---|
| `Python 3.12 or newer was not found` | install Python 3.13 from python.org with "Add to PATH", rerun `setup.bat` |
| `DEEPSEEK_API_KEY is empty` | put the key in `.env` (not `.env.example`) |
| `PAUSED: authentication_error` / `insufficient_balance` | check the key or top up the DeepSeek balance, then rerun the same command |
| `model_or_endpoint_not_found` | set `DEEPSEEK_MODEL=` in `.env` to a current non-thinking DeepSeek chat model |
| `PAUSED: 5 consecutive infrastructure failures` | network or DeepSeek outage; rerun later (resumes) |
| dataset hash mismatch | delete `data\raw\*.csv` and rerun `setup.bat` |

## 10. Offline dry run (optional, no key)

`python -m triage experiment --config config\experiment_demo.json --provider mock` (with `.venv`
activated and `set PYTHONPATH=src`) runs the whole pipeline with a keyword stub instead of the LLM.
Results go to `results\raw\demo_MOCK\` and are labelled MOCK. They are only for checking the plumbing.
