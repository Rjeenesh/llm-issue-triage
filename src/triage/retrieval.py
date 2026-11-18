"""Example retriever (new in Deliverable 3).

Selects demonstrations for each target issue automatically instead of using one frozen set.

  * Index: the overlap-free, deduplicated TRAINING pool only (1,496 issues). Test issues are
    never indexed, so a test issue can never be shown to the model as an example.
  * Representation: TF-IDF (word 1-2 grams, sublinear tf) fitted on the pool only.
  * Similarity: cosine between the target and pool issues of the same repository.
  * Strategies:
      retrieved_balanced  the most similar pool issue of EACH class (bug, feature, question);
                          same class mix and order as the fixed strategy, so only relevance differs
      retrieved_topk      the k most similar pool issues of any class, least similar first
  * Ties are broken by source row number, so retrieval is fully deterministic.
  * Any pool issue with the same text key as the target is excluded (defensive leakage guard).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .common import LABELS, PROCESSED_DIR, TriageError, data_config
from .data import IssueRecord, load_labels, load_processed


@dataclass
class RetrievedExample:
    issue_id: str
    repo: str
    label: str
    title: str
    body: str
    similarity: float

    def summary(self) -> dict:
        return {"issue_id": self.issue_id, "repo": self.repo, "label": self.label,
                "similarity": round(self.similarity, 4), "title": self.title}


def issue_text(title: str, body: str) -> str:
    return f"{title}\n{body}"


class ExampleRetriever:
    def __init__(self, pool: pd.DataFrame, tfidf_params: dict | None = None,
                 same_repository_only: bool = True):
        required = {"issue_id", "repo", "row", "label", "title", "body", "text_key"}
        missing = required - set(pool.columns)
        if missing:
            raise TriageError(f"retrieval pool is missing columns {missing}")
        if (pool["issue_id"].str.startswith("test-")).any():
            raise TriageError("retrieval pool must not contain test issues")
        self.pool = pool.sort_values("row").reset_index(drop=True)
        p = dict(tfidf_params or {})
        if "ngram_range" in p:
            p["ngram_range"] = tuple(p["ngram_range"])
        self.vectorizer = TfidfVectorizer(**p)
        self.matrix = self.vectorizer.fit_transform(
            [issue_text(t, b) for t, b in zip(self.pool["title"], self.pool["body"])])
        self.same_repository_only = same_repository_only
        self.repos = set(self.pool["repo"])

    @classmethod
    def from_prepared(cls) -> "ExampleRetriever":
        cfg = data_config()["retrieval"]
        ids = pd.read_csv(PROCESSED_DIR / "example_pool.csv", dtype=str)["issue_id"]
        train = load_processed("train")
        pool = train[train["issue_id"].isin(set(ids))].copy()
        labels = load_labels()
        pool["label"] = pool["issue_id"].map(labels)
        pool["title"] = pool["title"].fillna("")
        pool["body"] = pool["body"].fillna("")
        return cls(pool, cfg["tfidf"], cfg["same_repository_only"])

    # -- core ----------------------------------------------------------------
    def similarities(self, issue: IssueRecord) -> pd.DataFrame:
        q = self.vectorizer.transform([issue_text(issue.title, issue.body)])
        sims = (self.matrix @ q.T).toarray().ravel()          # rows are L2-normalised: dot = cosine
        cand = self.pool.assign(similarity=sims)
        if self.same_repository_only and issue.repo in self.repos:
            cand = cand[cand["repo"] == issue.repo]
        if issue.text_key:
            cand = cand[cand["text_key"] != issue.text_key]
        cand = cand[cand["issue_id"] != issue.issue_id]
        return cand.sort_values(["similarity", "row"], ascending=[False, True])

    def _to_examples(self, df: pd.DataFrame) -> list[RetrievedExample]:
        return [RetrievedExample(r.issue_id, r.repo, r.label, r.title, r.body, float(r.similarity))
                for r in df.itertuples()]

    def balanced(self, issue: IssueRecord) -> list[RetrievedExample]:
        ranked = self.similarities(issue)
        picks = []
        for label in LABELS:
            cand = ranked[ranked["label"] == label]
            if cand.empty:
                raise TriageError(f"no pool example with label {label} for repository {issue.repo}")
            picks.append(cand.iloc[[0]])
        return self._to_examples(pd.concat(picks))

    def top_k(self, issue: IssueRecord, k: int = 3) -> list[RetrievedExample]:
        best = self.similarities(issue).head(k)
        return list(reversed(self._to_examples(best)))       # least similar first, most similar last

    def neighbour_vote(self, issue: IssueRecord, k: int = 3) -> str:
        """Retrieval-only baseline: majority label of the k nearest; ties go to the nearest."""
        best = self._to_examples(self.similarities(issue).head(k))
        counts = {lab: 0 for lab in LABELS}
        for ex in best:
            counts[ex.label] += 1
        top = max(counts.values())
        tied = {lab for lab, c in counts.items() if c == top}
        for ex in best:                                       # nearest first
            if ex.label in tied:
                return ex.label
        return best[0].label


def mean_similarity(examples: list[RetrievedExample]) -> float:
    return float(np.mean([e.similarity for e in examples])) if examples else float("nan")
