#!/usr/bin/env python3
"""
mini_experiment.py
==================

Минимальный, полностью автономный стенд для статьи
"Utility-Aware Repository Graphs for Local Coding Agents".

Что делает:
  1. Создаёт маленький учебный репозиторий с тремя настоящими багами.
  2. Сравнивает два способа выбора файлов:
       - BM25 по тексту файлов;
       - графовый retrieval (символы + импорты + связи с тестами).
  3. Считает recall@1/3/5 и MRR.
  4. Прогоняет evaluation-цикл:
       - oracle  — применяет заранее известный правильный патч (проверка harness);
       - none    — ничего не меняет (нижняя граница);
       - hf      — просит HuggingFace-модель исправить файл и запускает тесты.

Запуск без сторонних библиотек:
    python mini_experiment.py --stage all
    python mini_experiment.py --stage agent --agent oracle
    python mini_experiment.py --stage agent --agent hf --model Qwen/Qwen2.5-Coder-1.5B-Instruct

Важно: это учебный smoke-test, а не финальный эксперимент статьи.
Для статьи нужны SWE-bench Lite / Verified и настоящая Gemma-модель.
"""

from __future__ import annotations

import argparse
import ast
import csv
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


# ---------------------------------------------------------------------------
# 1. Учебный мини-репозиторий
# ---------------------------------------------------------------------------

BASE_FILES: dict[str, str] = {
    "shop/__init__.py": "",
    "shop/pricing.py": textwrap.dedent(
        '''\
        """Pricing helpers for the checkout flow."""


        def apply_discount(price: float, percent: float) -> float:
            """Apply a percentage discount to a price.

            BUG: percent is subtracted as an absolute amount.
            """
            if percent < 0 or percent > 100:
                raise ValueError("percent must be between 0 and 100")
            return price - percent


        def calculate_total(prices: list[float]) -> float:
            """Return the sum of prices."""
            return sum(prices)
        '''
    ),
    "shop/tax.py": textwrap.dedent(
        '''\
        """Sales tax helpers."""


        def tax_for(amount: float, rate: float) -> float:
            """Return tax for amount at the given rate (0..1).

            BUG: the result is not rounded to cents.
            """
            if rate < 0:
                raise ValueError("rate must be non-negative")
            return amount * rate
        '''
    ),
    "shop/cart.py": textwrap.dedent(
        '''\
        """Shopping cart implementation."""


        class Cart:
            def __init__(self) -> None:
                self.items: list[tuple[str, float, int]] = []

            def add(self, name: str, price: float, quantity: int = 1) -> None:
                self.items.append((name, price, quantity))

            def total(self) -> float:
                """Return the cart total.

                BUG: quantity is ignored.
                """
                return sum(price for _name, price, _quantity in self.items)
        '''
    ),
    "shop/legacy_pricing.py": textwrap.dedent(
        '''\
        """Deprecated pricing helpers kept for old imports.

        Do not use in new code. This file intentionally duplicates the
        apply_discount name to create a realistic retrieval distractor.
        """


        def apply_discount(price: float, percent: float) -> float:
            return price - (price * percent / 100.0)
        '''
    ),
    "api/__init__.py": "",
    "api/checkout.py": textwrap.dedent(
        '''\
        """Checkout API that wires the pricing, tax, and cart modules."""

        from shop.cart import Cart
        from shop.pricing import apply_discount
        from shop.tax import tax_for


        def checkout_total(prices: list[float], discount_percent: float, tax_rate: float) -> float:
            subtotal = sum(prices)
            discounted = apply_discount(subtotal, discount_percent)
            return round(discounted + tax_for(discounted, tax_rate), 2)


        def build_cart(items: list[tuple[str, float, int]]) -> Cart:
            cart = Cart()
            for name, price, quantity in items:
                cart.add(name, price, quantity)
            return cart
        '''
    ),
    "tests/__init__.py": "",
    "tests/test_pricing.py": textwrap.dedent(
        '''\
        import unittest

        from shop.pricing import apply_discount


        class PricingTest(unittest.TestCase):
            def test_percentage_discount_on_checkout_total(self) -> None:
                # A 10% discount on a $200 item must be $180, not $190.
                self.assertAlmostEqual(apply_discount(200.0, 10.0), 180.0)

            def test_zero_discount(self) -> None:
                self.assertAlmostEqual(apply_discount(50.0, 0.0), 50.0)


        if __name__ == "__main__":
            unittest.main()
        '''
    ),
    "tests/test_tax.py": textwrap.dedent(
        '''\
        import unittest

        from shop.tax import tax_for


        class TaxTest(unittest.TestCase):
            def test_tax_is_rounded_to_cents(self) -> None:
                # 19.99 * 0.2 = 3.998, invoices must show 4.00.
                self.assertEqual(tax_for(19.99, 0.2), 4.0)


        if __name__ == "__main__":
            unittest.main()
        '''
    ),
    "tests/test_cart.py": textwrap.dedent(
        '''\
        import unittest

        from shop.cart import Cart


        class CartTest(unittest.TestCase):
            def test_quantity_is_multiplied(self) -> None:
                cart = Cart()
                cart.add("apple", 2.5, 3)
                self.assertAlmostEqual(cart.total(), 7.5)


        if __name__ == "__main__":
            unittest.main()
        '''
    ),
    "README.md": textwrap.dedent(
        """\
        # Mini shop

        A tiny repository used by `mini_experiment.py` to demonstrate
        issue-conditioned file retrieval and a patch-evaluation loop.
        """
    ),
}

ISSUES: list[dict] = [
    {
        "id": "issue-001",
        "problem_statement": (
            "The checkout total is wrong when a percentage discount is used. "
            "For a $200 item with 10% off, the cart shows $190 instead of $180. "
            "The discount helper seems to subtract the percentage as a fixed "
            "dollar amount instead of applying a percentage."
        ),
        "gold_file": "shop/pricing.py",
        "test_module": "tests.test_pricing",
        "gold_files": {
            "shop/pricing.py": textwrap.dedent(
                '''\
                """Pricing helpers for the checkout flow."""


                def apply_discount(price: float, percent: float) -> float:
                    """Apply a percentage discount to a price."""
                    if percent < 0 or percent > 100:
                        raise ValueError("percent must be between 0 and 100")
                    return price * (1.0 - percent / 100.0)


                def calculate_total(prices: list[float]) -> float:
                    """Return the sum of prices."""
                    return sum(prices)
                '''
            )
        },
    },
    {
        "id": "issue-002",
        "problem_statement": (
            "Sales tax is not rounded to cents. tax_for(19.99, 0.2) returns "
            "3.998, but invoices must show 4.00. Please round the tax amount "
            "to two decimal places."
        ),
        "gold_file": "shop/tax.py",
        "test_module": "tests.test_tax",
        "gold_files": {
            "shop/tax.py": textwrap.dedent(
                '''\
                """Sales tax helpers."""


                def tax_for(amount: float, rate: float) -> float:
                    """Return tax for amount at the given rate (0..1)."""
                    if rate < 0:
                        raise ValueError("rate must be non-negative")
                    return round(amount * rate, 2)
                '''
            )
        },
    },
    {
        "id": "issue-003",
        "problem_statement": (
            "The cart total ignores quantity. Adding 3 apples at $2.50 each "
            "returns $2.50 instead of $7.50. The total should multiply each "
            "price by its quantity."
        ),
        "gold_file": "shop/cart.py",
        "test_module": "tests.test_cart",
        "gold_files": {
            "shop/cart.py": textwrap.dedent(
                '''\
                """Shopping cart implementation."""


                class Cart:
                    def __init__(self) -> None:
                        self.items: list[tuple[str, float, int]] = []

                    def add(self, name: str, price: float, quantity: int = 1) -> None:
                        self.items.append((name, price, quantity))

                    def total(self) -> float:
                        """Return the cart total, including quantities."""
                        return sum(price * quantity for _name, price, quantity in self.items)
                '''
            )
        },
    },
]


# ---------------------------------------------------------------------------
# 2. Токенизация и BM25
# ---------------------------------------------------------------------------

TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this",
    "to", "was", "were", "with", "when", "where", "which", "will", "should",
    "instead", "not", "but", "into", "than", "then", "there", "their",
}


def tokenize(text: str) -> list[str]:
    """Split identifiers, snake_case, camelCase and normal words."""
    tokens: list[str] = []
    for raw in TOKEN_RE.findall(text):
        raw = CAMEL_RE.sub(" ", raw)
        for part in raw.replace("_", " ").lower().split():
            if part and part not in STOPWORDS:
                tokens.append(part)
    return tokens


class BM25:
    """Small dependency-free BM25 implementation."""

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

    def rank(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        q = tokenize(query)
        scored = [(path, self.score(q, path)) for path in self.documents]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


# ---------------------------------------------------------------------------
# 3. Мини-граф: символы, импорты, тесты
# ---------------------------------------------------------------------------

@dataclass
class FileGraph:
    files: dict[str, str]
    symbols: dict[str, set[str]] = None  # type: ignore[assignment]
    imports: dict[str, set[str]] = None  # type: ignore[assignment]
    tests: dict[str, set[str]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.symbols is None:
            self.symbols = {}
        if self.imports is None:
            self.imports = {}
        if self.tests is None:
            self.tests = {}


def _module_to_path(module: str) -> str:
    return module.replace(".", "/") + ".py"


def parse_python_file(path: str, content: str) -> tuple[set[str], set[str]]:
    """Return (symbols, imported_module_paths) for one file."""
    symbols: set[str] = set()
    imported: set[str] = set()
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return symbols, imported

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(_module_to_path(alias.name))
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(_module_to_path(node.module))
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                symbols.add(func.id)
            elif isinstance(func, ast.Attribute):
                symbols.add(func.attr)
    return symbols, imported


def build_graph(files: dict[str, str]) -> FileGraph:
    graph = FileGraph(files=files)
    for path, content in files.items():
        symbols, imported = parse_python_file(path, content)
        graph.symbols[path] = symbols
        graph.imports[path] = {p for p in imported if p in files}
        if path.startswith("tests/"):
            for target in graph.imports[path]:
                graph.tests.setdefault(target, set()).add(path)
    return graph


def rank_graph(query: str, graph: FileGraph, bm25: BM25, top_k: int = 5) -> list[tuple[str, float]]:
    """A transparent toy graph score: BM25 + symbol match + test/import propagation."""
    q_tokens = set(tokenize(query))
    direct: dict[str, float] = {}
    for path in graph.files:
        base = bm25.score(q_tokens, path)
        symbol_hits = 0
        for symbol in graph.symbols.get(path, set()):
            sym_tokens = set(tokenize(symbol))
            if sym_tokens & q_tokens:
                symbol_hits += 1
        path_tokens = set(tokenize(path))
        path_hits = len(path_tokens & q_tokens)
        direct[path] = base + 1.5 * symbol_hits + 0.5 * path_hits

    propagated = dict(direct)
    # A test that matches the issue makes the file it tests more relevant.
    for target, test_files in graph.tests.items():
        for test_file in test_files:
            if direct.get(test_file, 0.0) > 0:
                propagated[target] = propagated.get(target, 0.0) + 0.5 * direct[test_file]
    # A relevant file makes its imported dependencies somewhat relevant.
    for path, deps in graph.imports.items():
        for dep in deps:
            propagated[dep] = propagated.get(dep, 0.0) + 0.2 * direct.get(path, 0.0)

    scored = sorted(propagated.items(), key=lambda item: item[1], reverse=True)
    return scored[:top_k]


# ---------------------------------------------------------------------------
# 4. Retrieval-метрики
# ---------------------------------------------------------------------------

def evaluate_retrieval(issues: list[dict], files: dict[str, str]) -> list[dict]:
    bm25 = BM25(files)
    graph = build_graph(files)

    methods = {
        "bm25": lambda q: bm25.rank(q, top_k=5),
        "graph": lambda q: rank_graph(q, graph, bm25, top_k=5),
    }

    rows: list[dict] = []
    for issue in issues:
        for method_name, ranker in methods.items():
            ranked = [path for path, _score in ranker(issue["problem_statement"])]
            gold = issue["gold_file"]
            rank = ranked.index(gold) + 1 if gold in ranked else None
            rows.append(
                {
                    "issue_id": issue["id"],
                    "method": method_name,
                    "gold_file": gold,
                    "rank": rank,
                    "top1": ranked[0] if ranked else "",
                    "top3": " | ".join(ranked[:3]),
                    "reciprocal_rank": 0.0 if rank is None else 1.0 / rank,
                }
            )
    return rows


def summarize_retrieval(rows: list[dict]) -> list[dict]:
    summary: list[dict] = []
    for method in sorted({row["method"] for row in rows}):
        subset = [row for row in rows if row["method"] == method]
        n = len(subset)
        summary.append(
            {
                "method": method,
                "n": n,
                "recall@1": sum(1 for r in subset if r["rank"] == 1) / n,
                "recall@3": sum(1 for r in subset if r["rank"] is not None and r["rank"] <= 3) / n,
                "recall@5": sum(1 for r in subset if r["rank"] is not None and r["rank"] <= 5) / n,
                "mrr": sum(r["reciprocal_rank"] for r in subset) / n,
            }
        )
    return summary


# ---------------------------------------------------------------------------
# 5. Evaluation loop: oracle / none / HF model
# ---------------------------------------------------------------------------

def build_mini_repo(root: Path) -> None:
    if root.exists():
        shutil.rmtree(root)
    for rel_path, content in BASE_FILES.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def run_test(repo: Path, test_module: str) -> tuple[bool, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo)
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", test_module],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    output = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode == 0, output


def apply_oracle(repo: Path, issue: dict) -> None:
    for rel_path, content in issue["gold_files"].items():
        target = repo / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def extract_code(text: str) -> str:
    match = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return (match.group(1) if match else text).strip()


def load_hf_model(model_id: str, load_in_4bit: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    kwargs: dict = {"device_map": "auto"}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    else:
        kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return tokenizer, model


def generate_file_fix(tokenizer, model, issue: str, path: str, content: str) -> str:
    import torch

    prompt = textwrap.dedent(
        f"""\
        You are a careful software engineer. Fix the bug described below.

        Return ONLY the complete corrected content of the file `{path}`.
        Do not use markdown fences. Do not add explanations.

        ISSUE:
        {issue}

        FILE `{path}`:
        {content}
        """
    )
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = prompt
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=600,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return extract_code(generated)


def evaluate_agent(
    issues: list[dict],
    agent: str,
    method: str,
    output_dir: Path,
    model_id: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    load_in_4bit: bool = False,
    limit: int | None = None,
) -> list[dict]:
    files = BASE_FILES
    bm25 = BM25(files)
    graph = build_graph(files)
    ranker = (lambda q: bm25.rank(q, top_k=1)) if method == "bm25" else (
        lambda q: rank_graph(q, graph, bm25, top_k=1)
    )

    tokenizer = model = None
    if agent == "hf":
        print(f"[hf] loading model: {model_id} (4bit={load_in_4bit})")
        tokenizer, model = load_hf_model(model_id, load_in_4bit)

    rows: list[dict] = []
    selected = issues[:limit] if limit else issues
    for issue in selected:
        with tempfile.TemporaryDirectory(prefix="urg_mini_") as tmp:
            repo = Path(tmp) / "repo"
            build_mini_repo(repo)
            status = "not_run"
            error = ""
            try:
                if agent == "none":
                    pass
                elif agent == "oracle":
                    apply_oracle(repo, issue)
                elif agent == "hf":
                    ranked = ranker(issue["problem_statement"])
                    path = ranked[0][0] if ranked else issue["gold_file"]
                    content = (repo / path).read_text(encoding="utf-8")
                    fixed = generate_file_fix(tokenizer, model, issue["problem_statement"], path, content)
                    if not fixed.strip():
                        raise RuntimeError("model returned empty file content")
                    (repo / path).write_text(fixed, encoding="utf-8")
                else:
                    raise ValueError(f"unknown agent: {agent}")

                passed, output = run_test(repo, issue["test_module"])
                status = "resolved" if passed else "failed"
                error = "" if passed else output[-1500:]
            except Exception as exc:  # noqa: BLE001 - keep the harness alive
                status = "error"
                error = f"{type(exc).__name__}: {exc}"

            rows.append(
                {
                    "issue_id": issue["id"],
                    "agent": agent,
                    "method": method,
                    "status": status,
                    "error": error.replace("\n", " ")[:500],
                }
            )
            print(f"[{agent}/{method}] {issue['id']}: {status}")

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / f"agent_{agent}_{method}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["issue_id", "agent", "method", "status", "error"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


# ---------------------------------------------------------------------------
# 6. CLI
# ---------------------------------------------------------------------------

def print_retrieval_table(summary: list[dict]) -> None:
    print("\nRetrieval summary")
    print("-" * 72)
    print(f"{'method':<10} {'n':>3} {'R@1':>7} {'R@3':>7} {'R@5':>7} {'MRR':>7}")
    for row in summary:
        print(
            f"{row['method']:<10} {row['n']:>3} "
            f"{row['recall@1']:>7.2f} {row['recall@3']:>7.2f} "
            f"{row['recall@5']:>7.2f} {row['mrr']:>7.2f}"
        )
    print("-" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal URG smoke-test experiment")
    parser.add_argument("--stage", choices=["retrieval", "agent", "all"], default="all")
    parser.add_argument("--agent", choices=["none", "oracle", "hf"], default="oracle")
    parser.add_argument("--method", choices=["bm25", "graph"], default="graph")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.stage in {"retrieval", "all"}:
        rows = evaluate_retrieval(ISSUES, BASE_FILES)
        summary = summarize_retrieval(rows)
        with (args.output_dir / "retrieval_results.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        with (args.output_dir / "retrieval_summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
            writer.writeheader()
            writer.writerows(summary)
        print_retrieval_table(summary)
        print(f"Saved: {args.output_dir / 'retrieval_results.csv'}")

    if args.stage in {"agent", "all"}:
        agents = ["none", "oracle"] if args.stage == "all" and args.agent == "oracle" else [args.agent]
        for agent in agents:
            evaluate_agent(
                ISSUES,
                agent=agent,
                method=args.method,
                output_dir=args.output_dir,
                model_id=args.model,
                load_in_4bit=args.load_in_4bit,
                limit=args.limit,
            )


if __name__ == "__main__":
    main()
