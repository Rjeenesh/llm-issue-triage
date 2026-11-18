# experiments/

Files that define the experiment. `setup.bat` regenerates all of them deterministically
(`python -m triage prepare`); they are included so the selections can be inspected without running anything.

| File | Content |
|---|---|
| `eval_subset_ids.csv` | the 300 test issues of the main experiment: 20 per repository x class, NumPy seed 7 |
| `demo_ids.csv` | 5 issues used by `run_experiment_demo.bat` (one per repository, cycling classes) |
| `pilot_ids.csv` | 30 TRAINING issues for the pilot (seed 43), disjoint from the fixed examples |
| `test_all_ids.csv` | all 1,500 test issues (optional `full_test` run, baselines) |
| `fixed_examples.json` | the 15 frozen examples of strategy B: one per repository x class (seed 42), from the overlap-free training pool, title+body <= 2,048 characters |
| `dataset_manifest.json` | dataset audit: file hashes, counts per repository/class, empty bodies, duplicates, train/test overlap, selections |

Experiment configurations (strategies, trials, seeds) are in `config/experiment_*.json`; prompt
templates in `prompts/`. Retrieval (strategies C and D) is computed per issue at run time from the
training pool listed in `data/processed/example_pool.csv`; the examples actually used are stored
with every request in `results/raw/<run>/outcomes.jsonl` (field `examples`).
