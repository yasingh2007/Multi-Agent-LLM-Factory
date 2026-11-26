from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.metrics import (  # noqa: E402
    aggregate_metrics,
    compression_ratio,
    rouge_l_f1,
    summarize_row_metrics,
    token_bag_f1,
    token_recall,
    tokenize,
)


def test_tokenize_alphanumeric():
    assert tokenize("Hello, World 123") == ["hello", "world", "123"]


def test_token_bag_f1_identical():
    text = "the cat sat on the mat"
    assert token_bag_f1(text, text) == 1.0


def test_token_bag_f1_disjoint():
    assert token_bag_f1("alpha beta", "gamma delta") == 0.0


def test_compression_ratio():
    assert compression_ratio("abcd", "ab") == 0.5


def test_token_recall_partial():
    assert token_recall("a b c d e", "c d x") == 0.4


def test_rouge_l_substring():
    assert rouge_l_f1("the quick brown fox", "quick brown") > 0.5


def test_summarize_row_metrics_keys():
    m = summarize_row_metrics("input text here", "shorter summary")
    assert set(m) == {"compression_ratio", "token_recall", "token_f1", "rouge_l_f1"}
    assert 0 <= m["token_f1"] <= 1


def test_aggregate_metrics_empty():
    assert aggregate_metrics([]) == {}


def test_aggregate_metrics_mean():
    rows = [{"x": 1.0}, {"x": 3.0}]
    agg = aggregate_metrics(rows)
    assert agg["x"]["mean"] == 2.0
    assert agg["x"]["min"] == 1.0
    assert agg["x"]["max"] == 3.0