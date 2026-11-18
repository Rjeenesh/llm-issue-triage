"""Evaluator and statistical analysis.

Reads results/raw/<run>/outcomes.jsonl, joins the separate label store AFTER inference, and
writes every table, figure and statistic used in the final report to results/<run>/.

Definitions (D2 section 15, carried forward):
  completed outcome   the model returned a response (valid or not); infrastructure failures and
                      API-rejected requests are not completed and have no prediction
  quality metrics     per trial, on issues completed by EVERY analysed strategy (common set);
                      invalid outputs stay in that set as wrong predictions
  end-to-end success  correct / scheduled issues, counting every technical failure as unsuccessful
  consistency         among issues with a valid output in all trials, share with the same label in
                      all trials; strict consistency uses all scheduled issues as denominator
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (LABELS, RAW_RESULTS_DIR, RESULTS_DIR, STRATEGIES, STRATEGY_NAMES, TriageError,
                     EXPERIMENTS_DIR, get_logger, load_json, write_json, write_text)
from .data import load_labels, load_processed
from .metrics import ClusterBootstrap, accuracy, confusion, encode, holm, macro_f1, mcnemar_exact, scores
from .store import read_jsonl

log = get_logger()
NOT_COMPLETED = {"infrastructure_failure", "request_error"}
BASELINES = ["tfidf_lr_pooled", "tfidf_lr_per_repo", "knn3_vote", "constant_bug"]
PRIMARY_BASELINE = "tfidf_lr_pooled"   # higher 5-fold CV macro-F1 on training data
LLM_PAIRS = [("retrieved_balanced", "fixed_3shot", "RQ2 (primary)"),
             ("retrieved_balanced", "zero_shot", "RQ2"),
             ("fixed_3shot", "zero_shot", "RQ2"),
             ("retrieved_topk", "retrieved_balanced", "RQ2")]


# ----------------------------------------------------------------------------- loading
def load_outcomes(run_name: str) -> pd.DataFrame:
    recs = read_jsonl(RAW_RESULTS_DIR / run_name / "outcomes.jsonl")
    if not recs:
        raise TriageError(f"No outcomes in results/raw/{run_name}. Run the experiment first.")
    df = pd.DataFrame(recs)
    df = df.drop_duplicates(["issue_id", "strategy", "trial"], keep="last")   # retried runs: last wins
    return df


def load_baselines() -> pd.DataFrame | None:
    p = RESULTS_DIR / "baselines" / "baseline_predictions.csv"
    return pd.read_csv(p, dtype=str) if p.exists() else None


# ----------------------------------------------------------------------------- formatting
def fmt(x, digits=1, pct=True):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{x * 100:.{digits}f}" if pct else f"{x:.{digits}f}"


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- analysis
def analyze(run_name: str, n_resamples: int = 2000) -> Path:
    out = RESULTS_DIR / run_name
    out.mkdir(parents=True, exist_ok=True)
    manifest = load_json(RAW_RESULTS_DIR / run_name / "run_manifest.json")
    cfg = manifest["config"]
    strategies = [s for s in STRATEGIES if s in cfg["strategies"]]
    trials = list(range(1, len(cfg["trial_seeds"]) + 1))
    labels = load_labels()
    ids = pd.read_csv(EXPERIMENTS_DIR / f"{cfg['subject_set']}_ids.csv", dtype=str)["issue_id"].tolist()
    split = "train" if cfg["subject_set"] == "pilot" else "test"
    meta = load_processed(split).set_index("issue_id").loc[ids]
    subj = pd.DataFrame({"issue_id": ids, "repo": meta["repo"].values, "text_key": meta["text_key"].values,
                         "title": meta["title"].values, "reference": [labels[i] for i in ids]})
    n_sched = len(subj)
    y = encode(subj["reference"])
    oc = load_outcomes(run_name)
    log.info(f"Analysing run '{run_name}': {n_sched} subjects, strategies {strategies}, trials {trials}, "
             f"{len(oc)} recorded logical runs")

    # long table: one row per scheduled issue x strategy x trial (missing = not run)
    grid = pd.MultiIndex.from_product([ids, strategies, trials], names=["issue_id", "strategy", "trial"]).to_frame(index=False)
    long = grid.merge(oc, on=["issue_id", "strategy", "trial"], how="left", suffixes=("", "_oc"))
    long["final_status"] = long["final_status"].fillna("not_run")
    long["reference"] = long["issue_id"].map(labels)
    long["repo"] = long["issue_id"].map(dict(zip(subj["issue_id"], subj["repo"])))
    long["completed"] = ~long["final_status"].isin(NOT_COMPLETED | {"not_run"})
    long["valid"] = long["final_status"] == "valid"
    long["correct"] = long["valid"] & (long["predicted_label"] == long["reference"])
    keep = ["issue_id", "repo", "strategy", "trial", "final_status", "predicted_label", "reference", "correct",
            "prompt_tokens", "completion_tokens", "cache_hit_tokens", "cache_miss_tokens", "latency_s",
            "retries", "estimated_cost_usd", "model_returned", "validation_detail"]
    long[keep].to_csv(out / "predictions_long.csv", index=False)

    def pred_array(strategy, trial):
        d = long[(long["strategy"] == strategy) & (long["trial"] == trial)].set_index("issue_id").loc[ids]
        p = encode(d["predicted_label"].where(d["valid"], None))
        return p, d["completed"].to_numpy(bool)

    P = {(s, t): pred_array(s, t) for s in strategies for t in trials}
    common = {t: np.logical_and.reduce([P[(s, t)][1] for s in strategies]) for t in trials}

    base = load_baselines()
    bpred = {}
    if base is not None:
        for m in BASELINES:
            d = base[base["method"] == m].set_index("issue_id")
            if set(ids) <= set(d.index):
                bpred[m] = encode(d.loc[ids, "predicted"])

    # ---- metrics per trial and summary --------------------------------------------------
    rows = []
    for s in strategies:
        for t in trials:
            p, comp = P[(s, t)]
            d = long[(long["strategy"] == s) & (long["trial"] == t)]
            mask = common[t]
            sc = scores(y[mask], p[mask])
            rows.append({"strategy": s, "trial": t, "scheduled": n_sched, "completed": int(comp.sum()),
                         "valid": int(d["valid"].sum()), "invalid_output": int((d["final_status"] == "invalid_output").sum()),
                         "empty_output": int((d["final_status"] == "empty_output").sum()),
                         "incomplete_output": int((d["final_status"] == "incomplete_output").sum()),
                         "infrastructure_failure": int((d["final_status"] == "infrastructure_failure").sum()),
                         "request_error": int((d["final_status"] == "request_error").sum()),
                         "not_run": int((d["final_status"] == "not_run").sum()),
                         "common_set_n": int(mask.sum()),
                         "valid_output_rate": (d["valid"].sum() / comp.sum()) if comp.sum() else np.nan,
                         "end_to_end_success": float((d["correct"]).sum() / n_sched), **sc})
    by_trial = pd.DataFrame(rows)
    by_trial.to_csv(out / "metrics_by_trial.csv", index=False)

    metric_cols = ["accuracy", "macro_f1"] + [f"{l}_{m}" for l in LABELS for m in ("precision", "recall", "f1")] \
        + ["valid_output_rate", "end_to_end_success"]
    summ = by_trial.groupby("strategy")[metric_cols].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reindex(strategies).reset_index()
    summ.insert(1, "trials", len(trials))
    brow = []
    for m, p in bpred.items():
        sc = scores(y, p)
        brow.append({"strategy": m, "trials": 1, **{f"{k}_mean": sc[k] for k in metric_cols if k in sc},
                     "valid_output_rate_mean": 1.0, "end_to_end_success_mean": sc["accuracy"]})
    summary = pd.concat([summ, pd.DataFrame(brow)], ignore_index=True)
    summary.to_csv(out / "metrics_summary.csv", index=False)

    # ---- per repository -----------------------------------------------------------------
    rep_rows = []
    for repo in sorted(subj["repo"].unique()):
        r = (subj["repo"] == repo).to_numpy()
        for s in strategies:
            vals = [macro_f1(y[r & common[t]], P[(s, t)][0][r & common[t]]) for t in trials]
            rep_rows.append({"repo": repo, "method": s, "macro_f1_mean": np.mean(vals),
                             "macro_f1_sd": np.std(vals, ddof=1) if len(vals) > 1 else np.nan, "n": int(r.sum())})
        for m, p in bpred.items():
            rep_rows.append({"repo": repo, "method": m, "macro_f1_mean": macro_f1(y[r], p[r]), "macro_f1_sd": np.nan,
                             "n": int(r.sum())})
    per_repo = pd.DataFrame(rep_rows)
    per_repo.to_csv(out / "per_repo_macro_f1.csv", index=False)

    # ---- consistency ----------------------------------------------------------------------
    cons_rows = []
    if len(trials) > 1:
        for s in strategies:
            preds = np.stack([P[(s, t)][0] for t in trials])
            all_valid = (preds != 3).all(axis=0)
            same = (preds == preds[0]).all(axis=0)
            cons_rows.append({"strategy": s, "eligible_n": int(all_valid.sum()),
                              "consistency": float((same & all_valid).sum() / all_valid.sum()) if all_valid.any() else np.nan,
                              "strict_consistency": float((same & all_valid).sum() / n_sched),
                              "consistent_and_correct": float((same & all_valid & (preds[0] == y)).sum() / n_sched),
                              "consistent_but_wrong": float((same & all_valid & (preds[0] != y)).sum() / n_sched)})
    consistency = pd.DataFrame(cons_rows)
    consistency.to_csv(out / "consistency.csv", index=False)

    # ---- resources -------------------------------------------------------------------------
    res_rows = []
    for s in strategies:
        d = long[(long["strategy"] == s) & long["completed"]]
        pt = pd.to_numeric(d["prompt_tokens"], errors="coerce")
        ct = pd.to_numeric(d["completion_tokens"], errors="coerce")
        hit = pd.to_numeric(d["cache_hit_tokens"], errors="coerce")
        lat = pd.to_numeric(d["latency_s"], errors="coerce")
        cost = pd.to_numeric(d["estimated_cost_usd"], errors="coerce")
        dd = long[long["strategy"] == s]
        res_rows.append({"strategy": s, "responses": int(len(d)),
                         "prompt_tokens_mean": pt.mean(), "prompt_tokens_median": pt.median(), "prompt_tokens_sd": pt.std(),
                         "prompt_tokens_min": pt.min(), "prompt_tokens_max": pt.max(),
                         "completion_tokens_mean": ct.mean(), "total_prompt_tokens": pt.sum(),
                         "cache_hit_share": (hit.sum() / pt.sum()) if pt.sum() else np.nan,
                         "latency_median_s": lat.median(), "latency_mean_s": lat.mean(), "latency_max_s": lat.max(),
                         "retries_total": int(pd.to_numeric(dd["retries"], errors="coerce").fillna(0).sum()),
                         "infrastructure_failures": int((dd["final_status"] == "infrastructure_failure").sum()),
                         "missing_usage": int(pt.isna().sum()),
                         "estimated_cost_usd": cost.sum(min_count=1)})
    resources = pd.DataFrame(res_rows)
    resources.to_csv(out / "resources.csv", index=False)

    # ---- confusion matrices -----------------------------------------------------------------
    cms = {}
    for s in strategies:
        cm = sum(confusion(y[common[t]], P[(s, t)][0][common[t]]) for t in trials) / len(trials)
        cms[s] = cm                                  # mean counts per trial, comparable with baselines
    for m in (PRIMARY_BASELINE,):
        if m in bpred:
            cms[m] = confusion(y, bpred[m])
    cm_rows = []
    for name, cm in cms.items():
        for i, lab in enumerate(LABELS):
            cm_rows.append({"method": name, "reference": lab, **{f"pred_{c}": round(float(v), 2) for c, v in
                                                                 zip(LABELS + ["invalid"], cm[i])}})
    # (LLM rows are mean counts per trial)
    pd.DataFrame(cm_rows).to_csv(out / "confusion_matrices.csv", index=False)

    # ---- statistics ---------------------------------------------------------------------------
    stats_rows = []
    boot = ClusterBootstrap(subj["text_key"], (subj["repo"] + "|" + subj["reference"]).tolist(), n_resamples)
    family = [(a, b, rq) for a, b, rq in LLM_PAIRS if a in strategies and b in strategies]
    if PRIMARY_BASELINE in bpred:
        family += [(s, PRIMARY_BASELINE, "RQ1") for s in strategies]
    for a, b, rq in family:
        def paired(t):
            pa, ca = P[(a, t)]
            if b in bpred:
                pb, cb = bpred[b], np.ones(n_sched, bool)
            else:
                pb, cb = P[(b, t)]
            return pa, pb, ca & cb

        pairs = [paired(t) for t in trials]

        def stat_f1(w, pairs=pairs):
            return float(np.mean([macro_f1(y, pa, w * m) - macro_f1(y, pb, w * m) for pa, pb, m in pairs]))

        def stat_acc(w, pairs=pairs):
            return float(np.mean([accuracy(y, pa, w * m) - accuracy(y, pb, w * m) for pa, pb, m in pairs]))

        f1_obs, f1_lo, f1_hi = boot.interval(stat_f1)
        acc_obs, acc_lo, acc_hi = boot.interval(stat_acc)
        pa, pb, m = paired(trials[0])
        mc = mcnemar_exact((pa == y)[m], (pb == y)[m])
        stats_rows.append({"rq": rq, "comparison": f"{a} - {b}", "a": a, "b": b,
                           "macro_f1_diff_pp": f1_obs * 100, "macro_f1_ci_low_pp": f1_lo * 100, "macro_f1_ci_high_pp": f1_hi * 100,
                           "accuracy_diff_pp": acc_obs * 100, "accuracy_ci_low_pp": acc_lo * 100, "accuracy_ci_high_pp": acc_hi * 100,
                           "mcnemar_trial": trials[0], **mc})
    stats = pd.DataFrame(stats_rows)
    if not stats.empty:
        stats["p_holm"] = holm(stats["p_value"].tolist())
        stats["significant_holm_0.05"] = stats["p_holm"] < 0.05
        stats["ci_excludes_zero"] = (stats["macro_f1_ci_low_pp"] > 0) | (stats["macro_f1_ci_high_pp"] < 0)
    stats.to_csv(out / "statistical_tests.csv", index=False)

    tok_rows = []
    for a, b, rq in [p for p in LLM_PAIRS if p[0] in strategies and p[1] in strategies]:
        def tok(t, s):
            d = long[(long["strategy"] == s) & (long["trial"] == t)].set_index("issue_id").loc[ids]
            return pd.to_numeric(d["prompt_tokens"], errors="coerce").to_numpy(float)

        toks = [(tok(t, a), tok(t, b)) for t in trials]

        def stat_tok(w, toks=toks):
            vals = []
            for ta, tb in toks:
                m = ~np.isnan(ta) & ~np.isnan(tb)
                ww = w * m
                vals.append(np.sum(ww * np.nan_to_num(ta - tb)) / ww.sum() if ww.sum() else np.nan)
            return float(np.nanmean(vals))
        obs, lo, hi = boot.interval(stat_tok)
        tok_rows.append({"comparison": f"{a} - {b}", "mean_prompt_token_diff": obs, "ci_low": lo, "ci_high": hi})
    pd.DataFrame(tok_rows).to_csv(out / "token_differences.csv", index=False)

    # ---- review export (maintainers) ------------------------------------------------------------
    rev = subj[["issue_id", "repo", "title", "reference"]].copy()
    for s in strategies:
        rev[f"label_{s}_trial1"] = [None if v == 3 else LABELS[v] for v in P[(s, trials[0])][0]]
    if PRIMARY_BASELINE in bpred:
        rev[f"label_{PRIMARY_BASELINE}"] = [LABELS[v] for v in bpred[PRIMARY_BASELINE]]
    rev["human_label"], rev["human_note"] = "", ""
    rev.to_csv(out / "review_export.csv", index=False)

    figures(out, strategies, cms, per_repo, long)
    write_summary(out, run_name, manifest, n_sched, trials, by_trial, summary, per_repo, consistency,
                  resources, stats, pd.DataFrame(tok_rows), n_resamples)
    log.info(f"Analysis for '{run_name}' written to {out}")
    return out


def baseline_full_test() -> Path:
    """Baseline metrics on all 1,500 test issues (comparable with published NLBSE'24 results)."""
    base = load_baselines()
    if base is None:
        raise TriageError("Run baselines first")
    rows = []
    for m in BASELINES:
        d = base[base["method"] == m]
        y, p = encode(d["reference"]), encode(d["predicted"])
        sc = scores(y, p)
        repo_f1 = [macro_f1(encode(g["reference"]), encode(g["predicted"])) for _, g in d.groupby("repo")]
        rows.append({"method": m, "n": len(d), "accuracy": sc["accuracy"], "macro_f1": sc["macro_f1"],
                     "mean_of_repo_macro_f1": float(np.mean(repo_f1)),
                     **{f"{l}_f1": sc[f"{l}_f1"] for l in LABELS}})
    df = pd.DataFrame(rows)
    out = RESULTS_DIR / "baselines" / "baseline_metrics_full_test.csv"
    df.to_csv(out, index=False)
    log.info("Baseline metrics on the full test set: " + "; ".join(
        f"{r.method} macro-F1 {r.macro_f1:.3f}" for r in df.itertuples()))
    return out


# ----------------------------------------------------------------------------- figures
def figures(out: Path, strategies, cms, per_repo, long) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(cms)
    fig, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.3), squeeze=False)
    vmax = max(cm.sum(axis=1).max() for cm in cms.values())
    for ax, name in zip(axes[0], names):
        cm = cms[name]
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                v = cm[i, j]
                ax.text(j, i, f"{v:.0f}" if float(v).is_integer() else f"{v:.1f}", ha="center", va="center",
                        color="white" if cm[i, j] > vmax * 0.6 else "black", fontsize=9)
        ax.set_xticks(range(4), ["bug", "feat.", "quest.", "invalid"], fontsize=8)
        ax.set_yticks(range(3), LABELS, fontsize=8)
        ax.set_title(STRATEGY_NAMES.get(name, name), fontsize=8)
        ax.set_xlabel("predicted", fontsize=8)
    axes[0][0].set_ylabel("reference", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_confusion_matrices.png", dpi=150)
    plt.close(fig)

    methods = [m for m in strategies + [PRIMARY_BASELINE, "knn3_vote"] if m in set(per_repo["method"])]
    repos = sorted(per_repo["repo"].unique())
    fig, ax = plt.subplots(figsize=(8, 3.6))
    width = 0.8 / max(len(methods), 1)
    for k, m in enumerate(methods):
        vals = [per_repo[(per_repo["repo"] == r) & (per_repo["method"] == m)]["macro_f1_mean"].iloc[0] for r in repos]
        ax.bar(np.arange(len(repos)) + k * width, vals, width, label=STRATEGY_NAMES.get(m, m))
    ax.set_xticks(np.arange(len(repos)) + width * (len(methods) - 1) / 2, [r.split("/")[1] for r in repos], fontsize=8)
    ax.set_ylabel("macro-F1")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig_per_repo_macro_f1.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.2))
    data = [pd.to_numeric(long[long["strategy"] == s]["prompt_tokens"], errors="coerce").dropna() for s in strategies]
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(strategies) + 1), [STRATEGY_NAMES[s].split(" ")[0] for s in strategies])
    ax.set_ylabel("prompt tokens per request")
    fig.tight_layout()
    fig.savefig(out / "fig_prompt_tokens.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- summary
def write_summary(out, run_name, manifest, n_sched, trials, by_trial, summary, per_repo, consistency,
                  resources, stats, tokdiff, n_resamples=2000) -> None:
    L = [f"# Results summary: run `{run_name}`", "",
         f"Model requested: `{manifest.get('model_requested')}` via {manifest.get('provider')}; "
         f"parameters `{json.dumps(manifest.get('params'))}`.",
         f"Subjects: {n_sched} issues (`experiments/{manifest['config']['subject_set']}_ids.csv`); "
         f"trials: {len(trials)} (seeds {manifest['config']['trial_seeds']}).", ""]
    if manifest.get("provider") == "mock":
        L += ["**MOCK RUN: predictions come from a keyword stub, not an LLM. Not experimental results.**", ""]
    L += ["## Outcome counts per trial", "", md_table(by_trial[["strategy", "trial", "scheduled", "completed", "valid",
          "invalid_output", "empty_output", "incomplete_output", "infrastructure_failure", "common_set_n"]]), ""]
    t = pd.DataFrame({
        "method": [STRATEGY_NAMES.get(m, m) for m in summary["strategy"]],
        "accuracy %": [f"{fmt(a)} ± {fmt(b)}" if not pd.isna(b) else fmt(a) for a, b in zip(summary["accuracy_mean"], summary.get("accuracy_std", np.nan))],
        "macro-F1 %": [f"{fmt(a)} ± {fmt(b)}" if not pd.isna(b) else fmt(a) for a, b in zip(summary["macro_f1_mean"], summary.get("macro_f1_std", np.nan))],
        **{f"{l} F1 %": [fmt(v) for v in summary[f"{l}_f1_mean"]] for l in LABELS},
        "valid %": [fmt(v) for v in summary["valid_output_rate_mean"]]})
    L += ["## Classification quality (mean ± SD over trials; baselines are deterministic)", "", md_table(t), ""]
    pr = per_repo.pivot(index="repo", columns="method", values="macro_f1_mean").map(lambda v: fmt(v))
    L += ["## Macro-F1 % per repository", "", md_table(pr.reset_index()), ""]
    if not consistency.empty:
        c = consistency.copy()
        for col in ["consistency", "strict_consistency", "consistent_and_correct", "consistent_but_wrong"]:
            c[col] = c[col].map(fmt)
        L += ["## Repeated-run consistency (%)", "", md_table(c), ""]
    r = resources[["strategy", "responses", "prompt_tokens_mean", "prompt_tokens_median", "completion_tokens_mean",
                   "cache_hit_share", "latency_median_s", "retries_total", "infrastructure_failures",
                   "estimated_cost_usd"]].copy()
    for col in ["prompt_tokens_mean", "prompt_tokens_median", "completion_tokens_mean"]:
        r[col] = r[col].map(lambda v: fmt(v, 0, False))
    r["cache_hit_share"] = r["cache_hit_share"].map(fmt)
    r["latency_median_s"] = r["latency_median_s"].map(lambda v: fmt(v, 2, False))
    r["estimated_cost_usd"] = r["estimated_cost_usd"].map(lambda v: fmt(v, 4, False))
    L += ["## Resource use", "", md_table(r), ""]
    if not stats.empty:
        s = stats[["rq", "comparison", "macro_f1_diff_pp", "macro_f1_ci_low_pp", "macro_f1_ci_high_pp",
                   "accuracy_diff_pp", "a_only_correct", "b_only_correct", "p_value", "p_holm"]].copy()
        for col in ["macro_f1_diff_pp", "macro_f1_ci_low_pp", "macro_f1_ci_high_pp", "accuracy_diff_pp"]:
            s[col] = s[col].map(lambda v: fmt(v, 1, False))
        for col in ["p_value", "p_holm"]:
            s[col] = s[col].map(lambda v: f"{v:.4f}")
        L += ["## Paired comparisons", "",
              "Differences are A minus B in percentage points, averaged over trials; 95% CI from a "
              f"stratified cluster bootstrap ({n_resamples} resamples, seed 2026). McNemar exact test on "
              "trial 1; p_holm is Holm-adjusted over all listed comparisons.", "", md_table(s), ""]
    if not tokdiff.empty:
        L += ["## Prompt-token differences (A minus B, mean per issue, 95% CI)", "",
              md_table(tokdiff.round(1)), ""]
    L += ["Figures: fig_confusion_matrices.png, fig_per_repo_macro_f1.png, fig_prompt_tokens.png.", ""]
    write_text(out / "summary.md", "\n".join(L))


def analyze_all() -> list[str]:
    done = []
    if not RAW_RESULTS_DIR.exists():
        return done
    for d in sorted(RAW_RESULTS_DIR.iterdir()):
        if d.is_dir() and not d.name.startswith("_") and (d / "outcomes.jsonl").exists():
            analyze(d.name)
            done.append(d.name)
    return done
