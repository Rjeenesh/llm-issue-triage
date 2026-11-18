"""Non-LLM comparison methods (new in Deliverable 3, requested in the D2 feedback).

  tfidf_lr_per_repo  TF-IDF + logistic regression, one model per repository (NLBSE protocol)
  tfidf_lr_pooled    TF-IDF + logistic regression, one model for all five repositories
  knn3_vote          majority label of the 3 nearest training issues found by the example
                     retriever - shows how much the LLM adds beyond retrieval itself
  constant_bug       always "bug" - scoring-pipeline sanity check only

All models are trained on the same overlap-free training pool the retriever indexes. The
regularisation strength C is chosen by 5-fold stratified cross-validation on training data only
(macro-F1); test labels are never used for any choice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline

from .common import RESULTS_DIR, data_config, get_logger, write_json
from .data import load_labels, load_processed, to_record
from .retrieval import ExampleRetriever, issue_text

log = get_logger()
C_GRID = [0.1, 1.0, 10.0, 100.0, 1000.0]


def make_model(tfidf: dict) -> GridSearchCV:
    p = dict(tfidf)
    p["ngram_range"] = tuple(p["ngram_range"])
    pipe = make_pipeline(TfidfVectorizer(**p), LogisticRegression(max_iter=5000, random_state=0))
    return GridSearchCV(pipe, {"logisticregression__C": C_GRID}, scoring="f1_macro",
                        cv=StratifiedKFold(5, shuffle=True, random_state=0), n_jobs=1)


def run_baselines() -> pd.DataFrame:
    tfidf = data_config()["retrieval"]["tfidf"]
    retriever = ExampleRetriever.from_prepared()
    pool = retriever.pool
    test = load_processed("test").fillna({"title": "", "body": ""})
    labels = load_labels()
    x_test = [issue_text(t, b) for t, b in zip(test["title"], test["body"])]
    rows, selection = [], {}

    log.info(f"Training TF-IDF + logistic regression (pooled) on {len(pool)} training issues ...")
    m = make_model(tfidf).fit([issue_text(t, b) for t, b in zip(pool["title"], pool["body"])], pool["label"])
    selection["tfidf_lr_pooled"] = {"C": m.best_params_["logisticregression__C"],
                                    "cv_macro_f1": round(m.best_score_, 4), "train_n": len(pool)}
    rows.append(pd.DataFrame({"issue_id": test["issue_id"], "method": "tfidf_lr_pooled",
                              "predicted": m.predict(x_test)}))

    per_repo = []
    for repo in sorted(pool["repo"].unique()):
        tr = pool[pool["repo"] == repo]
        te = test[test["repo"] == repo]
        m = make_model(tfidf).fit([issue_text(t, b) for t, b in zip(tr["title"], tr["body"])], tr["label"])
        selection[f"tfidf_lr_per_repo/{repo}"] = {"C": m.best_params_["logisticregression__C"],
                                                  "cv_macro_f1": round(m.best_score_, 4), "train_n": len(tr)}
        per_repo.append(pd.DataFrame({"issue_id": te["issue_id"], "method": "tfidf_lr_per_repo",
                                      "predicted": m.predict([issue_text(t, b) for t, b in zip(te["title"], te["body"])])}))
    rows.append(pd.concat(per_repo))
    log.info("Trained per-repository TF-IDF + logistic regression models")

    knn = [retriever.neighbour_vote(to_record(r)) for _, r in test.iterrows()]
    rows.append(pd.DataFrame({"issue_id": test["issue_id"], "method": "knn3_vote", "predicted": knn}))
    rows.append(pd.DataFrame({"issue_id": test["issue_id"], "method": "constant_bug", "predicted": "bug"}))

    preds = pd.concat(rows, ignore_index=True)
    preds["reference"] = preds["issue_id"].map(labels)
    preds["repo"] = preds["issue_id"].map(dict(zip(test["issue_id"], test["repo"])))
    out = RESULTS_DIR / "baselines"
    out.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out / "baseline_predictions.csv", index=False)
    write_json(out / "baseline_model_selection.json", selection)
    log.info(f"Baseline predictions for {test.shape[0]} test issues written to results/baselines/")
    return preds
