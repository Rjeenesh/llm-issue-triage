"""Data loader and input validator.

Responsibilities (Deliverable 2, components "Data loader" and "Input validator"):
  * download the pinned NLBSE'24 CSV files and verify their SHA-256 hashes
  * read them with backslash escape handling, keep source row numbers, assign stable IDs
  * normalise text for inference (line endings, outer whitespace) and build duplicate keys
  * audit the data (counts, empty bodies, duplicates, train/test overlap)
  * keep reference labels in a separate label store, away from the inference records
  * select the frozen few-shot examples, the pilot set, the evaluation subset and the demo set

Inference code receives ``IssueRecord`` objects, which have no label field.
"""
from __future__ import annotations

import re
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (EXPERIMENTS_DIR, LABELS, PROCESSED_DIR, ROOT, TriageError, data_config,
                     get_logger, load_json, sha256_file, sha256_text, write_json)

log = get_logger()


# --------------------------------------------------------------------------- records
@dataclass(frozen=True)
class IssueRecord:
    """Inference-safe issue: deliberately has NO label field."""
    issue_id: str
    repo: str
    title: str
    body: str
    text_key: str = ""
    split: str = "input"
    row: int = 0
    flags: tuple = field(default_factory=tuple)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["flags"] = list(self.flags)
        return d


# --------------------------------------------------------------------------- text helpers
def normalize_text(text) -> str:
    """Inference normalisation: unify line endings and trim outer whitespace. Templates,
    code blocks and error messages are preserved (D2 section 12, step 6)."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    return str(text).replace("\r\n", "\n").replace("\r", "\n").strip()


def text_key(title: str, body: str) -> str:
    """Duplicate-detection key: title + newline + body, all whitespace collapsed, case kept."""
    collapsed = re.sub(r"\s+", " ", f"{title}\n{body}").strip()
    return sha256_text(collapsed)


def shorten_middle(text: str, head: int, tail: int) -> tuple[str, int]:
    """Keep the first ``head`` and last ``tail`` characters; mark the removed middle span."""
    if len(text) <= head + tail:
        return text, 0
    removed = len(text) - head - tail
    marker = f"\n[... {removed} characters omitted ...]\n"
    return text[:head] + marker + text[len(text) - tail:], removed


def prepare_target(title: str, body: str, limits: dict) -> tuple[str, str, list[str]]:
    """Apply the fixed target limits used identically in every strategy."""
    flags = []
    t = normalize_text(title)
    b = normalize_text(body)
    if not b:
        flags.append("title_only")
    if len(t) > limits["target_title_max_chars"]:
        t = t[: limits["target_title_max_chars"]]
        flags.append("title_truncated")
    b, removed = shorten_middle(b, limits["target_body_head_chars"], limits["target_body_tail_chars"])
    if removed:
        flags.append(f"body_middle_removed:{removed}")
    return t, b, flags


def prepare_example(title: str, body: str, max_chars: int) -> tuple[str, str]:
    """Shorten a demonstration so title + body is at most ``max_chars`` characters."""
    t = normalize_text(title)[: max_chars // 4]
    b = normalize_text(body)
    budget = max(max_chars - len(t), 0)
    if len(b) > budget:
        marker_room = 40
        half = max((budget - marker_room) // 2, 0)
        b, _ = shorten_middle(b, half, half)
    return t, b


# --------------------------------------------------------------------------- loading
def ensure_raw_files(download: bool = True) -> dict:
    """Make sure both CSV files exist and match the pinned hashes."""
    cfg = data_config()
    info = {}
    for split, spec in cfg["files"].items():
        path = ROOT / spec["path"]
        if not path.exists():
            if not download:
                raise TriageError(f"Missing {path}. Run setup.bat first.")
            path.parent.mkdir(parents=True, exist_ok=True)
            log.info(f"Downloading {split} split from the pinned NLBSE'24 revision ...")
            try:
                urllib.request.urlretrieve(spec["url"], path)
            except Exception as e:  # network problem: give an actionable message
                if path.exists():
                    path.unlink()
                raise TriageError(
                    f"Could not download {spec['url']} ({e}). Check the internet connection, or "
                    f"download the file manually and save it as {path}."
                ) from e
        digest = sha256_file(path)
        if digest != spec["sha256"]:
            raise TriageError(
                f"{path} has SHA-256 {digest}, expected {spec['sha256']}. Delete the file and run "
                "setup.bat again so the pinned revision is downloaded."
            )
        info[split] = {"path": spec["path"], "sha256": digest}
    return info


def load_split(split: str) -> pd.DataFrame:
    cfg = data_config()
    path = ROOT / cfg["files"][split]["path"]
    df = pd.read_csv(path, escapechar="\\", dtype=str, keep_default_na=False)
    expected = ["repo", "created_at", "label", "title", "body"]
    if list(df.columns) != expected:
        raise TriageError(f"{path} has columns {list(df.columns)}, expected {expected}")
    bad = sorted(set(df["label"]) - set(LABELS))
    if bad:
        raise TriageError(f"{path} contains unsupported labels: {bad}")
    df.insert(0, "row", np.arange(1, len(df) + 1))
    df.insert(0, "split", split)
    df.insert(0, "issue_id", [f"{split}-{r:04d}" for r in df["row"]])
    df["title"] = df["title"].map(normalize_text)
    df["body"] = df["body"].map(normalize_text)
    df["text_key"] = [text_key(t, b) for t, b in zip(df["title"], df["body"])]
    empty = (df["title"] == "") & (df["body"] == "")
    if empty.any():
        raise TriageError(f"{path} has wholly empty issues at rows {df.loc[empty, 'row'].tolist()}")
    return df


def to_record(row) -> IssueRecord:
    return IssueRecord(issue_id=row["issue_id"], repo=row["repo"], title=row["title"],
                       body=row["body"], text_key=row["text_key"], split=row["split"],
                       row=int(row["row"]))


# --------------------------------------------------------------------------- audit
def audit(train: pd.DataFrame, test: pd.DataFrame, hashes: dict) -> dict:
    shared = set(train["text_key"]) & set(test["text_key"])

    def split_info(df):
        cells = df.groupby(["repo", "label"]).size().unstack(fill_value=0)
        return {
            "rows": int(len(df)),
            "per_repo_label": {r: {k: int(v) for k, v in cells.loc[r].items()} for r in cells.index},
            "empty_body_rows": df.loc[df["body"] == "", "row"].tolist(),
            "extra_duplicate_rows": int(df["text_key"].duplicated().sum()),
            "duplicate_rows": df.loc[df["text_key"].duplicated(keep=False), "row"].tolist(),
            "rows_shared_with_other_split": df.loc[df["text_key"].isin(shared), "row"].tolist(),
            "max_body_chars": int(df["body"].str.len().max()),
            "created_at_range": [df["created_at"].min(), df["created_at"].max()],
        }

    return {"dataset": data_config()["dataset"], "revision": data_config()["revision"],
            "files": hashes, "shared_text_groups": len(shared),
            "train": split_info(train), "test": split_info(test)}


# --------------------------------------------------------------------------- selections
def example_pool(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Training rows usable as demonstrations: no text shared with test, deduplicated."""
    shared = set(test["text_key"])
    pool = train[~train["text_key"].isin(shared)]
    pool = pool.sort_values("row").drop_duplicates("text_key", keep="first")
    return pool.reset_index(drop=True)


def select_fixed_examples(pool: pd.DataFrame, seed: int, max_chars: int) -> pd.DataFrame:
    """One example per repository and class (D2 section 12, step 4)."""
    rng = np.random.default_rng(seed)
    eligible = pool[(pool["body"] != "") & ((pool["title"].str.len() + pool["body"].str.len()) <= max_chars)]
    picks = []
    for repo in sorted(pool["repo"].unique()):
        for label in LABELS:
            cand = eligible[(eligible["repo"] == repo) & (eligible["label"] == label)].sort_values("row")
            if cand.empty:
                raise TriageError(f"No eligible fixed example for {repo}/{label}; revise example_max_chars")
            picks.append(cand.iloc[int(rng.integers(len(cand)))])
    return pd.DataFrame(picks).reset_index(drop=True)


def stratified_sample(df: pd.DataFrame, per_cell: int, seed: int) -> pd.DataFrame:
    """``per_cell`` rows per repository x class, visiting cells in a fixed order."""
    rng = np.random.default_rng(seed)
    picks = []
    for repo in sorted(df["repo"].unique()):
        for label in LABELS:
            cand = df[(df["repo"] == repo) & (df["label"] == label)].sort_values("row")
            idx = rng.choice(len(cand), size=min(per_cell, len(cand)), replace=False)
            picks.append(cand.iloc[sorted(idx)])
    return pd.concat(picks).reset_index(drop=True)


def demo_subset(eval_subset: pd.DataFrame, n: int) -> pd.DataFrame:
    """One issue per repository, cycling through the classes: covers every repo and class."""
    rows = []
    for i, repo in enumerate(sorted(eval_subset["repo"].unique())[:n]):
        label = LABELS[i % len(LABELS)]
        cand = eval_subset[(eval_subset["repo"] == repo) & (eval_subset["label"] == label)]
        rows.append(cand.sort_values("row").iloc[0])
    return pd.DataFrame(rows).reset_index(drop=True)


# --------------------------------------------------------------------------- prepare
def prepare(download: bool = True) -> dict:
    """Build every processed file the experiment needs. Deterministic and idempotent."""
    cfg = data_config()
    hashes = ensure_raw_files(download=download)
    train, test = load_split("train"), load_split("test")
    report = audit(train, test, hashes)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    inference_cols = ["issue_id", "split", "row", "repo", "created_at", "title", "body", "text_key"]
    for name, df in (("train", train), ("test", test)):
        df[inference_cols].to_json(PROCESSED_DIR / f"issues_{name}.jsonl", orient="records",
                                   lines=True, force_ascii=False)
    # label store: separate file, read only by the evaluator and baselines
    pd.concat([train, test])[["issue_id", "label"]].to_csv(PROCESSED_DIR / "labels.csv", index=False, lineterminator="\n")

    pool = example_pool(train, test)
    pool[["issue_id", "repo", "row", "text_key"]].to_csv(PROCESSED_DIR / "example_pool.csv", index=False, lineterminator="\n")
    fixed = select_fixed_examples(pool, cfg["seeds"]["fixed_examples"], cfg["limits"]["example_max_chars"])
    remaining = pool[~pool["issue_id"].isin(fixed["issue_id"])]
    pilot = stratified_sample(remaining, cfg["pilot_per_cell"], cfg["seeds"]["pilot"])
    eval_subset = stratified_sample(test, cfg["eval_subset_per_cell"], cfg["seeds"]["eval_subset"])
    demo = demo_subset(eval_subset, cfg["demo_size"])

    write_json(EXPERIMENTS_DIR / "fixed_examples.json", [
        {"issue_id": r.issue_id, "repo": r.repo, "label": r.label, "title": r.title, "body": r.body}
        for r in fixed.itertuples()])
    for name, df in (("pilot", pilot), ("eval_subset", eval_subset), ("demo", demo)):
        df[["issue_id", "repo", "row"]].to_csv(EXPERIMENTS_DIR / f"{name}_ids.csv", index=False, lineterminator="\n")
    test[["issue_id", "repo", "row"]].to_csv(EXPERIMENTS_DIR / "test_all_ids.csv", index=False, lineterminator="\n")

    report["selections"] = {
        "example_pool_rows": int(len(pool)),
        "fixed_examples": fixed["issue_id"].tolist(),
        "pilot": {"n": int(len(pilot)), "seed": cfg["seeds"]["pilot"]},
        "eval_subset": {"n": int(len(eval_subset)), "per_cell": cfg["eval_subset_per_cell"],
                        "seed": cfg["seeds"]["eval_subset"]},
        "demo": demo["issue_id"].tolist(),
    }
    write_json(PROCESSED_DIR / "audit.json", report)
    write_json(EXPERIMENTS_DIR / "dataset_manifest.json", report)
    log.info(f"Prepared data: {len(train)} train / {len(test)} test rows, pool {len(pool)}, "
             f"eval subset {len(eval_subset)}, pilot {len(pilot)}, demo {len(demo)}")
    return report


# --------------------------------------------------------------------------- access
def is_prepared() -> bool:
    need = [PROCESSED_DIR / "issues_train.jsonl", PROCESSED_DIR / "issues_test.jsonl",
            PROCESSED_DIR / "labels.csv", EXPERIMENTS_DIR / "fixed_examples.json",
            EXPERIMENTS_DIR / "eval_subset_ids.csv"]
    return all(p.exists() for p in need)


def load_processed(split: str) -> pd.DataFrame:
    if not is_prepared():
        raise TriageError("Processed data not found. Run setup.bat (it runs 'prepare').")
    return pd.read_json(PROCESSED_DIR / f"issues_{split}.jsonl", lines=True, dtype={"body": str, "title": str})


def load_labels() -> dict[str, str]:
    """Reference labels. Only evaluation, baselines and example selection may call this."""
    df = pd.read_csv(PROCESSED_DIR / "labels.csv", dtype=str)
    return dict(zip(df["issue_id"], df["label"]))


def load_subjects(subject_set: str) -> list[IssueRecord]:
    ids = pd.read_csv(EXPERIMENTS_DIR / f"{subject_set}_ids.csv", dtype={"issue_id": str})["issue_id"]
    split = "train" if subject_set == "pilot" else "test"
    df = load_processed(split).set_index("issue_id")
    df["issue_id"] = df.index
    df["title"] = df["title"].fillna("")
    df["body"] = df["body"].fillna("")
    return [to_record(df.loc[i]) for i in ids]


def load_fixed_examples() -> list[dict]:
    return load_json(EXPERIMENTS_DIR / "fixed_examples.json")
