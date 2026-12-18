#!/usr/bin/env python3
"""
Real (but small) SWE-bench Lite retrieval experiment.

What it does:
  - downloads/clones the repositories at each issue's base commit;
  - builds a file index and a lightweight symbol/import/test graph;
  - ranks files with BM25, static graph, and graph with propagation;
  - measures Recall@1/5/10 and MRR against the gold patch files.

It does NOT run the SWE-bench Docker evaluator and does NOT run an LLM.
Those steps need a GPU/model and are prepared separately.

Usage:
    python real_experiment/run_retrieval.py --repos pallets/flask
    python real_experiment/run_retrieval.py --repos pallets/flask,psf/requests
    python real_experiment/run_retrieval.py --all-small
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "swebench_lite_test.jsonl"
REPOS = ROOT / "repos"
OUT = ROOT / "results"

TEXT_EXTENSIONS = {
    ".py", ".pyi", ".rst", ".md", ".txt", ".toml", ".cfg", ".ini",
    ".yaml", ".yml", ".json", ".sh", ".c", ".h", ".cpp", ".js", ".ts",
}
SKIP_DIRS = {".git", "__pycache__", ".tox", ".mypy_cache", ".pytest_cache", "node_modules", "build", "dist"}

TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this",
    "to", "was", "were", "with", "when", "where", "which", "will", "should",
    "instead", "not", "but", "into", "than", "then", "there", "their",
    "can", "could", "would", "does", "do", "did", "we", "you", "i", "our",
}


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in TOKEN_RE.findall(text):
        raw = CAMEL_RE.sub(" ", raw)
        for part in raw.replace("_", " ").lower().split():
            if part and part not in STOPWORDS and len(part) > 1:
                tokens.append(part)
    return tokens


class BM25:
    def __init__(self, documents: dict[str, str], k1: float = 1.5, b: float = 0.75) -> None:
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.tokens = {path: tokenize(text) for path, text in documents.items()}
        self.doc_freq: Counter[str] = Counter()
        for toks in self.tokens.values():
            self.doc_freq.update(set(toks))
        self.avgdl = sum(len(t) for t in self.tokens.values()) / max(len(self.tokens), 1)
        self.n_docs = len(self.tokens)

    def idf(self, term: str) -> float:
        df = self.doc_freq.get(term, 0)
        return math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def score(self, query_tokens: Iterable[str], path: str) -> float:
        toks = self.tokens[path]
        if not toks:
            return 0.0
        counts = Counter(toks)
        dl = len(toks)
        score = 0.0
        for term in query_tokens:
            if term not in counts:
                continue
            tf = counts[term]
            denom = tf + self.k1 * (1.0 - self.b + self.b * dl / max(self.avgdl, 1e-9))
            score += self.idf(term) * (tf * (self.k1 + 1.0)) / denom
        return score

    def rank(self, query: str, top_k: int = 20) -> list[tuple[str, float]]:
        q = tokenize(query)
        scored = [(path, self.score(q, path)) for path in self.documents]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


def module_to_paths(module: str, from_file: str) -> set[str]:
    """Best-effort resolution of a Python import name to repository paths."""
    paths: set[str] = set()
    if not module:
        return paths
    module = module.strip()
    if module.startswith("."):
        dots = len(module) - len(module.lstrip("."))
        rest = module[dots:].replace(".", "/")
        base = Path(from_file).parent
        for _ in range(max(0, dots - 1)):
            base = base.parent
        if rest:
            paths.add(str(base / (rest + ".py")).replace("\\", "/"))
            paths.add(str(base / rest / "__init__.py").replace("\\", "/"))
        else:
            paths.add(str(base / "__init__.py").replace("\\", "/"))
        return paths
    rel = module.replace(".", "/")
    paths.add(rel + ".py")
    paths.add(rel + "/__init__.py")
    # common src layout
    paths.add("src/" + rel + ".py")
    paths.add("src/" + rel + "/__init__.py")
    return paths


def parse_python(path: str, text: str) -> tuple[set[str], set[str]]:
    symbols: set[str] = set()
    imports: set[str] = set()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return symbols, imports
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                prefix = "." * node.level
                imports.add(prefix + node.module)
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                symbols.add(func.id)
            elif isinstance(func, ast.Attribute):
                symbols.add(func.attr)
    return symbols, imports


@dataclass
class RepoIndex:
    root: Path
    files: dict[str, str] = field(default_factory=dict)
    symbols: dict[str, set[str]] = field(default_factory=dict)
    imports: dict[str, set[str]] = field(default_factory=dict)
    tests: dict[str, set[str]] = field(default_factory=dict)
    bm25: BM25 | None = None

    @classmethod
    def build(cls, root: Path) -> "RepoIndex":
        index = cls(root=root)
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for name in filenames:
                full = Path(dirpath) / name
                if full.suffix.lower() not in TEXT_EXTENSIONS:
                    continue
                try:
                    if full.stat().st_size > 1_000_000:
                        continue
                    text = full.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                rel = str(full.relative_to(root)).replace("\\", "/")
                index.files[rel] = text
        index.bm25 = BM25(index.files)
        for rel, text in index.files.items():
            if rel.endswith(".py"):
                syms, imps = parse_python(rel, text)
            else:
                syms, imps = set(), set()
            index.symbols[rel] = syms
            resolved: set[str] = set()
            for imp in imps:
                for candidate in module_to_paths(imp, rel):
                    if candidate in index.files:
                        resolved.add(candidate)
            index.imports[rel] = resolved
            if rel.startswith("tests/") or Path(rel).name.startswith("test_"):
                for target in resolved:
                    index.tests.setdefault(target, set()).add(rel)
        return index

    def rank_bm25(self, query: str, top_k: int = 20) -> list[tuple[str, float]]:
        assert self.bm25 is not None
        return self.bm25.rank(query, top_k=top_k)

    def rank_static(self, query: str, top_k: int = 20) -> list[tuple[str, float]]:
        """BM25 + symbol/path match, no graph propagation."""
        assert self.bm25 is not None
        q = set(tokenize(query))
        scored: list[tuple[str, float]] = []
        for path in self.files:
            base = self.bm25.score(q, path)
            symbol_hits = sum(1 for sym in self.symbols.get(path, set()) if set(tokenize(sym)) & q)
            path_hits = len(set(tokenize(path)) & q)
            scored.append((path, base + 1.5 * symbol_hits + 0.5 * path_hits))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def rank_graph(self, query: str, top_k: int = 20) -> list[tuple[str, float]]:
        """Static score plus test and import propagation."""
        assert self.bm25 is not None
        q = set(tokenize(query))
        direct: dict[str, float] = {}
        for path in self.files:
            base = self.bm25.score(q, path)
            symbol_hits = sum(1 for sym in self.symbols.get(path, set()) if set(tokenize(sym)) & q)
            path_hits = len(set(tokenize(path)) & q)
            direct[path] = base + 1.5 * symbol_hits + 0.5 * path_hits
        propagated = dict(direct)
        for target, test_files in self.tests.items():
            for test_file in test_files:
                if direct.get(test_file, 0.0) > 0:
                    propagated[target] = propagated.get(target, 0.0) + 0.3 * direct[test_file]
        for path, deps in self.imports.items():
            for dep in deps:
                propagated[dep] = propagated.get(dep, 0.0) + 0.1 * direct.get(path, 0.0)
        scored = sorted(propagated.items(), key=lambda item: item[1], reverse=True)
        return scored[:top_k]


def parse_gold_files(patch: str) -> set[str]:
    gold: set[str] = set()
    for line in patch.splitlines():
        if line.startswith("+++ b/"):
            path = line[6:].strip()
            if path != "/dev/null":
                gold.add(path)
        elif line.startswith("--- a/"):
            path = line[6:].strip()
            if path != "/dev/null":
                gold.add(path)
    return gold


def ensure_repo(repo: str, commit: str, dest: Path) -> None:
    marker = dest / ".git" / "URG_READY"
    if marker.exists():
        return
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"

    def run(args: list[str], timeout: int = 600) -> subprocess.CompletedProcess:
        proc = subprocess.run(args, cwd=dest, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        if proc.returncode != 0:
            raise RuntimeError(f"{' '.join(args)}\n{proc.stderr[-2000:]}")
        return proc

    run(["git", "init", "-q"])
    run(["git", "remote", "add", "origin", f"https://github.com/{repo}.git"])
    try:
        run(["git", "fetch", "--depth", "1", "origin", commit], timeout=900)
    except RuntimeError:
        # Fallback: shallow clone default branch, then fetch the commit.
        run(["git", "fetch", "--depth", "1", "origin", "HEAD"], timeout=900)
        run(["git", "fetch", "--depth", "1", "origin", commit], timeout=900)
    run(["git", "checkout", "--detach", "FETCH_HEAD", "-q"], timeout=300)
    marker.write_text("ready", encoding="utf-8")


def evaluate_issue(index: RepoIndex, issue: dict) -> dict[str, dict]:
    gold = parse_gold_files(issue["patch"])
    if not gold:
        return {}
    results: dict[str, dict] = {}
    for method, ranker in {
        "bm25": index.rank_bm25,
        "static": index.rank_static,
        "graph": index.rank_graph,
    }.items():
        ranked = [path for path, _score in ranker(issue["problem_statement"], top_k=20)]
        ranks = [ranked.index(path) + 1 for path in gold if path in ranked]
        best = min(ranks) if ranks else None
        results[method] = {
            "rank": best,
            "hit@1": bool(best is not None and best <= 1),
            "hit@5": bool(best is not None and best <= 5),
            "hit@10": bool(best is not None and best <= 10),
            "full@10": all(path in ranked[:10] for path in gold),
            "mrr": 0.0 if best is None else 1.0 / best,
            "gold": "|".join(sorted(gold)),
            "top1": ranked[0] if ranked else "",
            "top5": "|".join(ranked[:5]),
        }
    return results


def summarize(rows: list[dict]) -> list[dict]:
    summary = []
    for method in ["bm25", "static", "graph"]:
        subset = [r for r in rows if r["method"] == method]
        n = len(subset)
        if not n:
            continue
        summary.append({
            "method": method,
            "n": n,
            "hit@1": sum(r["hit@1"] for r in subset) / n,
            "hit@5": sum(r["hit@5"] for r in subset) / n,
            "hit@10": sum(r["hit@10"] for r in subset) / n,
            "full@10": sum(r["full@10"] for r in subset) / n,
            "mrr": sum(r["mrr"] for r in subset) / n,
        })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repos", default="pallets/flask")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--all-small", action="store_true")
    args = parser.parse_args()

    small = ["pallets/flask", "mwaskom/seaborn", "psf/requests", "pydata/xarray", "pylint-dev/pylint"]
    repos = small if args.all_small else [r.strip() for r in args.repos.split(",") if r.strip()]

    all_rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
    selected = [r for r in all_rows if r["repo"] in repos]
    if args.limit:
        selected = selected[: args.limit]
    print(f"selected {len(selected)} issues from {len(set(r['repo'] for r in selected))} repos")

    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    index_cache: dict[tuple[str, str], RepoIndex] = {}

    for i, issue in enumerate(selected, 1):
        repo = issue["repo"]
        commit = issue["base_commit"]
        key = (repo, commit)
        print(f"[{i}/{len(selected)}] {issue['instance_id']} {repo}@{commit[:8]}")
        try:
            if key not in index_cache:
                dest = REPOS / issue["instance_id"]
                ensure_repo(repo, commit, dest)
                index_cache[key] = RepoIndex.build(dest)
                print(f"  indexed {len(index_cache[key].files)} files")
            index = index_cache[key]
            result = evaluate_issue(index, issue)
            for method, data in result.items():
                rows.append({"instance_id": issue["instance_id"], "repo": repo, "method": method, **data})
            print("  " + " | ".join(f"{m}: rank={d['rank']}" for m, d in result.items()))
        except Exception as exc:  # noqa: BLE001
            print(f"  ERROR: {type(exc).__name__}: {exc}")
            rows.append({"instance_id": issue["instance_id"], "repo": repo, "method": "error", "error": str(exc)[:500]})

    if rows:
        with (OUT / "swebench_lite_retrieval_rows.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    summary = summarize(rows)
    if summary:
        with (OUT / "swebench_lite_retrieval_summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
            writer.writeheader()
            writer.writerows(summary)

    print("\nSUMMARY")
    print("-" * 88)
    print(f"{'method':<8} {'n':>4} {'hit@1':>8} {'hit@5':>8} {'hit@10':>8} {'full@10':>8} {'MRR':>8}")
    for row in summary:
        print(f"{row['method']:<8} {row['n']:>4} {row['hit@1']:>8.3f} {row['hit@5']:>8.3f} {row['hit@10']:>8.3f} {row['full@10']:>8.3f} {row['mrr']:>8.3f}")
    print("-" * 88)
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
