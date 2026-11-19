# LLM-Assisted GitHub Issue Classification with Retrieved Examples

COSC 4426 - Deliverable 3 (final implementation)

**Group members:** Tejshree Patel (5144709), Jeenesh Randeria (5145118)

## Overview

The system helps maintainers triage GitHub issues. It reads an issue's title and body and
recommends one label - **bug**, **feature** or **question** - for a human to confirm. It asks
an LLM (DeepSeek) for the label, checks the reply against a strict schema and records
every step. It does not use one fixed set of few-shot examples. Instead, it **retrieves the most
similar labelled training issues for each new issue** and shows those to the model as
examples. An experiment harness compares four prompting strategies with three trained non-LLM
baselines on the NLBSE'24 benchmark and reports metrics, consistency, cost and paired statistics.

| Item | Value |
|---|---|
| Software engineering activity | Issue triage: issue-type classification (bug / feature / question) |
| Language | Python 3.12+ (tested with 3.13), Windows batch scripts for all launchers |
| LLM provider / model | DeepSeek API, alias `deepseek-chat` (non-thinking); every response in the reported run identified itself as `deepseek-flash`. OpenAI-compatible Chat Completions, temperature 0, JSON output mode |
| Main external tools | `openai` SDK (pointed at DeepSeek), scikit-learn (TF-IDF retrieval and baselines), jsonschema, pandas/NumPy/SciPy, Matplotlib, pytest |
| Dataset | NLBSE'24 Issue Report Classification, pinned revision `2927bc67`, downloaded and SHA-256-verified by `setup.bat` |
| Source code | `src/triage/` |
| Prompt templates | `prompts/` |
| Configuration | `config/` (+ `.env` for the API key only) |
| Sample files | `examples/` (input, actual prompt, raw response, component-to-component data, log, output) |
| Experiment definition | `experiments/` (subject lists, frozen examples, dataset manifest) |
| Experimental results | `results/` (`raw/` = every request and response; `full/`, `demo/`, `baselines/` = analysis) |
| How to run | see `REPRODUCIBILITY.md` - `setup.bat`, add key to `.env`, `run_all.bat` |

## 1. Purpose and problem

Popular projects receive more issues than maintainers can read carefully. Labelling each one as a
bug report, feature request or question is repetitive and inconsistent. This system gives a
suggested label with full traceability. The maintainer stays in control: the output is a
recommendation plus a review CSV with an empty `human_label` column. Corrections never overwrite
the recorded prediction.

The D2 feedback found that fixed few-shot examples are a weakness: any result depends on which
three examples were picked. The new capability addresses that. For each target issue, the
**example retriever** finds the most similar training issues from the same project and builds the
prompt from them. The retriever is evaluated against zero-shot, fixed examples, a retrieval-only
classifier and trained TF-IDF + logistic-regression baselines.

## 2. System requirements

* Windows 10/11 with Command Prompt or PowerShell (no WSL, Bash or Docker needed)
* Python 3.12, 3.13 (recommended) or 3.14 from python.org
* Internet access to pypi.org (setup), raw.githubusercontent.com (dataset) and api.deepseek.com
* A DeepSeek API key with a small balance (the full experiment costs about US$1-2)
* About 600 MB of disk space for `.venv`

## 3. Architecture

```
                 data\raw\issues_*.csv  (NLBSE'24, pinned + SHA-256 checked)
                                   |
                                   v
 +-------------------+   records without labels   +-------------------+   labels only   +------------------+
 | A Data loader &   |--------------------------->| Experiment runner |                 |  Label store      |
 |   input validator |------------------------------------------------------------------>| data\processed\  |
 +-------------------+   (example pool, subjects)  | (schedule, resume)|                 |  labels.csv       |
          |                                        +---------+---------+                 +---------+--------+
          | training pool (1,496, test-free)                 | issue x strategy x trial            |
          v                                                  v                                     |
 +-------------------+   selected examples        +-------------------+                           |
 | B Example         |--------------------------->| C Prompt builder  |<-- prompts\system_prompt  |
 |   retriever (NEW) |   (+ similarity)           |   4 strategies    |<-- experiments\fixed_*.json|
 |   TF-IDF cosine   |                            +---------+---------+                           |
 +-------------------+                                      | chat messages (JSON-escaped)        |
                                                            v                                     |
                                                  +-------------------+   HTTPS / JSON   +----------------+
                                                  | D DeepSeek API    |<---------------->| DeepSeek API   |
                                                  |   adapter         |                  | (external LLM) |
                                                  +---------+---------+                  +----------------+
                                                            | raw content, finish reason, usage, attempts
                                                            v
                                                  +-------------------+
                                                  | E Response        |-- jsonschema (prompts\output_schema.json)
                                                  |   validator       |
                                                  +---------+---------+
                                                            | status + label (or failure type)
                                                            v
                                                  +-------------------+        +----------------------------+
                                                  | F Run store /     |------->| G Evaluator & statistics   |<-+
                                                  |   output exporter |        |   (+ baselines: TF-IDF+LR, |
                                                  | results\raw\*.jsonl        |    kNN vote, constant)     |
                                                  | examples\, outputs\|        +-------------+--------------+
                                                  +-------------------+                      v
                                                                         results\<run>\ tables, figures, tests
```

Only the runner and the single-issue command connect the components. Reference labels are read
**only** by the evaluator, the baselines and the example selection, and only after inference.
Inference records (`IssueRecord`) have no label field at all.

## 4. Components

| # | Component | File | Responsibility | Input -> Output | LLM? |
|---|---|---|---|---|---|
| A | Data loader & input validator | `src/triage/data.py` | Download the pinned CSVs and verify SHA-256. Read them with backslash escapes, keep source row IDs, normalise text, build duplicate keys, audit the data. Write the label store separately. Select the frozen examples (seed 42), the pilot (seed 43), the 300-issue evaluation subset (seed 7) and the demo | CSV -> `data\processed\*.jsonl`, `labels.csv`, `experiments\*` | no |
| B | **Example retriever** (new) | `src/triage/retrieval.py` | TF-IDF index over the overlap-free training pool only. Cosine similarity within the same repository. Two selection rules: nearest issue of each class (balanced) and the top 3 of any class. Also provides the retrieval-only kNN baseline | issue -> ranked examples with similarity | no |
| C | Prompt builder | `src/triage/prompts.py` | Build the system message and the JSON-escaped demonstration turns, then the target. Apply the fixed length limits | issue + strategy -> message list, prompt hash | no |
| D | DeepSeek API adapter | `src/triage/llm.py` | One non-streaming request with temperature 0, `max_tokens` 64 and `json_object` mode. SDK retries are disabled; visible retries (2 s, 4 s or Retry-After) cover timeouts, connection errors, 429 and 5xx. Account and config errors pause the batch | messages -> raw content, finish reason, usage, all attempts | **yes** |
| E | Response validator | `src/triage/validate.py` | Check the finish reason, catch empty output, parse the JSON and validate the schema. Never repairs or guesses a label | raw content -> status + label | no |
| F | Run store / exporter | `src/triage/store.py`, `pipeline.py`, `single.py` | Append-only `attempts.jsonl` and `outcomes.jsonl`, resumable by (issue, strategy, trial). Single-issue trace files. Recommendation JSON and review CSV | outcome -> files | no |
| G | Experiment runner | `src/triage/runner.py` | Schedule issue x strategy x trial. Seeded shuffling of issue order and strategy order per issue. Run manifest with hashes and package versions. Pause after 5 consecutive infrastructure failures | config -> raw results | no |
| H | Baselines | `src/triage/baselines.py` | TF-IDF + logistic regression (pooled and per repository; C chosen by 5-fold CV on training data only), kNN-3 vote, constant "bug" | training pool -> test predictions | no |
| I | Evaluator & statistics | `src/triage/analysis.py`, `metrics.py` | Join labels after inference. Compute accuracy, macro-F1 and per-class P/R/F1 per trial, plus per-repository results, consistency, tokens, latency and cost. Paired cluster bootstrap CIs, exact McNemar with Holm correction, figures, review export | raw results -> `results\<run>\` | no |
| - | CLI | `src/triage/__main__.py` | `prepare`, `check`, `classify`, `experiment`, `baselines`, `analyze`, `estimate` | - | - |

## 5. Where and how the LLM is used

The LLM does exactly one thing: it predicts a label for one issue per request. It never selects
examples, never sees reference labels and never scores itself. Each request contains:

1. the system message (`prompts/system_prompt.txt`): label definitions, an instruction to treat
   issue text as data, and the JSON output format;
2. for few-shot strategies, three demonstrations as earlier user/assistant turns, each with
   `{"title", "body"}` from the user and `{"label"}` from the assistant;
3. the target issue as `{"title": ..., "body": ...}`. No repository name, date or ID is sent.

| Strategy | Examples shown to the model |
|---|---|
| A `zero_shot` | none |
| B `fixed_3shot` | one frozen example per class from the same repository (`experiments/fixed_examples.json`) |
| C `retrieved_balanced` (new) | the most similar training issue of each class from the same repository, in the same class order as B |
| D `retrieved_topk` (new) | the 3 most similar training issues of any class, least similar first |

C differs from B only in *which* example of each class is shown, so C vs B isolates the effect of
relevance. D additionally lets the class mix follow similarity.

## 6. Inputs and outputs

| Direction | Artefact | Where |
|---|---|---|
| Input | issue JSON with `title`, `body`, `repo` (single-issue mode) | `examples\input\sample_issue.json` |
| Input | NLBSE'24 train/test CSVs (downloaded by setup) | `data\raw\` |
| Input | experiment configuration | `config\experiment_*.json`, `config\model_config.json` |
| Output | recommendation + per-strategy labels | `examples\output\sample_output.json`, `outputs\run_*\` |
| Output | maintainer review sheet | `examples\output\sample_review.csv`, `results\<run>\review_export.csv` |
| Output | every request/response of an experiment | `results\raw\<run>\outcomes.jsonl`, `attempts.jsonl`, `run.log` |
| Output | metrics, statistics, figures | `results\<run>\summary.md` and CSV/PNG files |

## 7. Configuration

| File | Key settings |
|---|---|
| `.env` | `DEEPSEEK_API_KEY` (required). Optional `DEEPSEEK_MODEL`, `DEEPSEEK_BASE_URL` overrides |
| `config/model_config.json` | model `deepseek-chat`, temperature 0, top_p 1, max_tokens 64, `json_object`, timeout 60 s, 2 retries, prices used for cost estimates |
| `config/data_config.json` | dataset URLs + SHA-256, length limits (title 512 characters, body first and last 3,840 characters, example 2,048 characters), seeds, subset sizes, retrieval settings |
| `config/experiment_demo.json` | 5 issues x 4 strategies x 1 trial (used by `run_all.bat`) |
| `config/experiment_full.json` | 300 issues x 4 strategies x 3 trials = 3,600 requests (final report) |
| `config/experiment_pilot.json` | 30 training issues x 4 strategies (prompt check before freezing) |
| `config/experiment_full_test.json` | optional: 1,500 test issues, strategies A and C, 1 trial |

## 8. Validation mechanisms

* **Input**: required columns and labels are checked, wholly empty issues are rejected, title-only
  issues are kept and flagged, and long text is shortened the same way in every strategy with a
  visible `[... N characters omitted ...]` marker.
* **Output**: a reply is usable only if it finished normally, is non-empty, parses as JSON and
  matches `prompts/output_schema.json`, which requires exactly one key, `label`, set to bug, feature
  or question. DeepSeek's JSON mode guarantees syntax but not the schema, so this check is
  the enforcement. Invalid output is kept with its raw text and counted as a wrong prediction.
* **Leakage controls**: the retrieval index holds training issues only. The 4 training rows whose
  text also appears in the test set are removed from the pool. The target's own text is excluded.
  `IssueRecord` has no label field. Unit tests enforce all of this (`tests/test_label_isolation.py`).
* **Correctness**: labels are joined only in the evaluator, after all responses are stored.

## 9. Exceptional cases

| Case | Handling (recorded status) |
|---|---|
| Missing body | kept; flag `title_only` |
| Very long title/body | fixed truncation; flag `body_middle_removed:<n>` |
| Timeout, connection error, HTTP 429/5xx | retry after 2 s then 4 s (or Retry-After); then `infrastructure_failure`; re-attempted on resume |
| 5 consecutive infrastructure failures | run pauses (exit code 3); rerun resumes |
| Wrong/empty key, no balance (401/402/403), unknown model (404) | run pauses with an explanation; never counted as a model failure |
| Request rejected (400, e.g. context too long) | `request_error`, not retried |
| Empty reply / cut off at max_tokens / content filter | `empty_output` / `incomplete_output` / `content_filtered` |
| Not JSON, Markdown-wrapped, wrong key, other label, other capitalisation | `invalid_output` (raw text kept, nothing guessed) |
| Reasoning tokens reported (thinking mode on) | warning in the log and `reasoning_tokens` column |
| Prompt-injection text inside an issue | issue text is JSON-escaped data; no tools or code execution |
| Crash or interruption | append-only logs; rerun skips recorded runs; analysis needs no API calls |

## 10. Known restrictions and assumptions

* Results describe agreement with the NLBSE'24 benchmark labels for five open-source projects.
  They do not show productivity gains in real triage. Labels are historical and partly noisy, and
  the balanced class mix is not the real-world mix.
* One LLM (DeepSeek non-thinking chat) at temperature 0. DeepSeek offers no seed, so repeated trials
  can differ. Provider-side prompt caching lowers cost and latency for repeated prefixes.
* Length limits use characters (about 4 characters per token) instead of the token limits planned
  in D2 (see the traceability table in the report).
* The retriever is lexical (TF-IDF), not a neural embedding model, to keep setup light on Windows.
* Training and test issues come from the same five projects. The study does not test transfer to
  unseen repositories.

## 11. Tests

`tests/` (pytest, offline, no API key needed; `run_all.bat` runs them as Stage 1):
text processing, response validator (11 failure types), API adapter retries and fatal errors with
a fake SDK client, metrics against scikit-learn, bootstrap reproducibility, McNemar/Holm values,
label and test-set isolation, and an end-to-end resumable run with the offline mock client.
The mock client (`--provider mock`) is a keyword stub used only for tests and dry runs. Its runs
are written to `*_MOCK` folders and are never reported as results.
