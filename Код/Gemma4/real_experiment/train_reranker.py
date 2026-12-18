#!/usr/bin/env python3
"""
Train and evaluate a small supervised file reranker on the cached SWE-bench Lite
repositories.

This is NOT the counterfactual URG retriever from the paper. It is a real,
reproducible baseline/upper bound for the retrieval stage:
  - features come from BM25, symbol/path matching, and the repository graph;
  - labels are gold patch files (available for training issues);
  - evaluation is leave-one-repository-out, so the model is tested on a repo
    it has never seen.

Outputs:
  results/reranker_features.csv
  results/reranker_oof_predictions.csv
  results/reranker_summary.csv
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from run_retrieval import DATA, REPOS, OUT, RepoIndex, parse_gold_files, tokenize  # noqa: E402

SMALL_REPOS = {
    "pallets/flask",
    "mwaskom/seaborn",
    "psf/requests",
    "pydata/xarray",
    "pylint-dev/pylint",
}


def feature_row(index: RepoIndex, issue: dict, path: str, gold: set[str]) -> dict:
    assert index.bm25 is not None
    q_list = tokenize(issue["problem_statement"])
    q_tokens = set(q_list)
    bm25 = index.bm25.score(q_list, path)
    sym_hits = sum(1 for sym in index.symbols.get(path, set()) if set(tokenize(sym)) & q_tokens)
    path_tokens = set(tokenize(path))
    path_hits = len(path_tokens & q_tokens)
    base_name = Path(path).name
    name_hits = len(set(tokenize(base_name)) & q_tokens)
    test_in = len(index.tests.get(path, set()))
    import_in = sum(1 for deps in index.imports.values() if path in deps)
    import_out = len(index.imports.get(path, set()))
    depth = path.count("/")
    return {
        "instance_id": issue["instance_id"],
        "repo": issue["repo"],
        "path": path,
        "label": int(path in gold),
        "bm25": bm25,
        "symbol_hits": sym_hits,
        "path_hits": path_hits,
        "name_hits": name_hits,
        "test_in_degree": test_in,
        "import_in_degree": import_in,
        "import_out_degree": import_out,
        "is_test": int(path.startswith("tests/") or Path(path).name.startswith("test_")),
        "is_docs": int(path.startswith("docs/") or path.endswith((".rst", ".md"))),
        "depth": depth,
        "log_len": float(np.log1p(len(index.files.get(path, "")))),
    }


def build_features(issues: list[dict]) -> pd.DataFrame:
    rows: list[dict] = []
    cache: dict[str, RepoIndex] = {}
    for i, issue in enumerate(issues, 1):
        repo_dir = REPOS / issue["instance_id"]
        if not repo_dir.exists():
            print(f"skip {issue['instance_id']}: repo not cached")
            continue
        print(f"[{i}/{len(issues)}] features {issue['instance_id']} ({issue['repo']})")
        if issue["instance_id"] not in cache:
            cache[issue["instance_id"]] = RepoIndex.build(repo_dir)
        index = cache[issue["instance_id"]]
        gold = parse_gold_files(issue["patch"])
        for path in index.files:
            rows.append(feature_row(index, issue, path, gold))
    return pd.DataFrame(rows)


def add_normalized_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["bm25", "symbol_hits", "path_hits", "name_hits", "test_in_degree", "import_in_degree", "import_out_degree"]:
        grouped = df.groupby("instance_id")[col]
        mean = grouped.transform("mean")
        std = grouped.transform("std").replace(0, 1).fillna(1)
        df[f"{col}_z"] = (df[col] - mean) / std
    for col in ["bm25", "symbol_hits", "path_hits", "name_hits"]:
        df[f"{col}_rank"] = df.groupby("instance_id")[col].rank(ascending=False, method="min")
        df[f"{col}_rr"] = 1.0 / df[f"{col}_rank"]
    return df


def evaluate_rankings(df: pd.DataFrame, score_col: str, method_name: str) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    for instance_id, group in df.groupby("instance_id"):
        ranked = group.sort_values(score_col, ascending=False)["path"].tolist()
        gold = set(group.loc[group["label"] == 1, "path"])
        ranks = [ranked.index(path) + 1 for path in gold if path in ranked]
        best = min(ranks) if ranks else None
        rows.append({
            "instance_id": instance_id,
            "repo": group["repo"].iloc[0],
            "method": method_name,
            "rank": best,
            "hit@1": int(best is not None and best <= 1),
            "hit@5": int(best is not None and best <= 5),
            "hit@10": int(best is not None and best <= 10),
            "mrr": 0.0 if best is None else 1.0 / best,
        })
    n = len(rows)
    summary = {
        "method": method_name,
        "n": n,
        "hit@1": sum(r["hit@1"] for r in rows) / n,
        "hit@5": sum(r["hit@5"] for r in rows) / n,
        "hit@10": sum(r["hit@10"] for r in rows) / n,
        "mrr": sum(r["mrr"] for r in rows) / n,
    }
    return rows, summary


def main() -> None:
    issues = [
        json.loads(line)
        for line in DATA.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["repo"] in SMALL_REPOS
    ]
    print(f"issues: {len(issues)}")
    df = build_features(issues)
    if df.empty:
        raise SystemExit("no features; run run_retrieval.py --all-small first")
    df = add_normalized_features(df)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "reranker_features.csv", index=False)
    print(f"features: {len(df)} rows, {df['label'].sum()} positive")

    feature_cols = [
        "bm25_z", "symbol_hits_z", "path_hits_z", "name_hits_z",
        "test_in_degree_z", "import_in_degree_z", "import_out_degree_z",
        "bm25_rr", "symbol_hits_rr", "path_hits_rr", "name_hits_rr",
        "is_test", "is_docs", "depth", "log_len",
    ]
    no_graph_cols = [
        "bm25_z", "symbol_hits_z", "path_hits_z", "name_hits_z",
        "bm25_rr", "symbol_hits_rr", "path_hits_rr", "name_hits_rr",
        "is_test", "is_docs", "depth", "log_len",
    ]

    groups = df["repo"].to_numpy()
    n_splits = len(set(groups))
    gkf = GroupKFold(n_splits=n_splits)
    oof = df[["instance_id", "repo", "path", "label"]].copy()
    oof["score_full"] = 0.0
    oof["score_no_graph"] = 0.0

    for fold, (train_idx, test_idx) in enumerate(gkf.split(df, groups=groups), 1):
        train = df.iloc[train_idx]
        test = df.iloc[test_idx]
        test_repo = sorted(test["repo"].unique())
        print(f"fold {fold}/{n_splits}: test={test_repo}, train_rows={len(train)}, test_rows={len(test)}")

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=3000, C=1.0, solver="liblinear"),
        )
        model.fit(train[feature_cols], train["label"])
        oof.loc[test.index, "score_full"] = model.predict_proba(test[feature_cols])[:, 1]

        model_no_graph = make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=3000, C=1.0, solver="liblinear"),
        )
        model_no_graph.fit(train[no_graph_cols], train["label"])
        oof.loc[test.index, "score_no_graph"] = model_no_graph.predict_proba(test[no_graph_cols])[:, 1]

    oof.to_csv(OUT / "reranker_oof_predictions.csv", index=False)

    all_rows: list[dict] = []
    summaries: list[dict] = []

    for col, name in [
        ("bm25", "BM25"),
        ("score_no_graph", "Reranker (no graph features)"),
        ("score_full", "Reranker (with graph features)"),
    ]:
        if col == "bm25":
            # Raw BM25 is not in oof; merge it back for the same issues.
            source = df[["instance_id", "repo", "path", "label", "bm25"]].rename(columns={"bm25": "score"})
            rows, summary = evaluate_rankings(source, "score", name)
        else:
            source = oof.rename(columns={col: "score"})
            rows, summary = evaluate_rankings(source, "score", name)
        all_rows.extend(rows)
        summaries.append(summary)

    with (OUT / "reranker_oof_rows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    with (OUT / "reranker_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    print("\nSUMMARY (leave-one-repository-out)")
    print("-" * 92)
    print(f"{'method':<32} {'n':>3} {'hit@1':>8} {'hit@5':>8} {'hit@10':>8} {'MRR':>8}")
    for row in summaries:
        print(f"{row['method']:<32} {row['n']:>3} {row['hit@1']:>8.3f} {row['hit@5']:>8.3f} {row['hit@10']:>8.3f} {row['mrr']:>8.3f}")
    print("-" * 92)
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
