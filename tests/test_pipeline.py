"""
tests/test_pipeline.py

Unit tests for src/data_pipeline.py

Run with:
    pytest tests/test_pipeline.py -v
"""

import pandas as pd
import pytest

from src.data_pipeline import clean_text, _stratified_split
from src.config import LABELS


# ---------------------------------------------------------------------------
# clean_text
# ---------------------------------------------------------------------------


class TestCleanText:
    def test_lowercase(self):
        assert clean_text("Hello World") == "hello world"

    def test_strips_html_tags(self):
        result = clean_text("<b>Bold</b> and <i>italic</i>")
        assert "<b>" not in result
        assert "bold" in result
        assert "italic" in result

    def test_removes_urls(self):
        result = clean_text("Visit https://example.com for more info")
        assert "https://" not in result
        assert "example.com" not in result

    def test_collapses_whitespace(self):
        result = clean_text("too   many    spaces")
        assert "  " not in result

    def test_strips_newlines(self):
        result = clean_text("line one\nline two\r\nline three")
        assert "\n" not in result
        assert "\r" not in result

    def test_empty_string(self):
        assert clean_text("") == ""

    def test_non_string_input(self):
        # Should not raise — converts to str
        result = clean_text(None)
        assert isinstance(result, str)

    def test_preserves_meaningful_text(self):
        result = clean_text("You are an idiot!")
        assert "you are an idiot" in result


# ---------------------------------------------------------------------------
# _stratified_split
# ---------------------------------------------------------------------------


def _make_dummy_df(n: int = 200) -> pd.DataFrame:
    """Create a minimal DataFrame matching the expected schema."""
    import numpy as np

    rng = np.random.default_rng(42)
    data = {"comment_text": [f"comment {i}" for i in range(n)]}
    for label in LABELS:
        # Simulate heavy class imbalance
        data[label] = (rng.random(n) < 0.1).astype(int)
    return pd.DataFrame(data)


class TestStratifiedSplit:
    def test_split_sizes(self):
        df = _make_dummy_df(200)
        train, val, test = _stratified_split(df)
        total = len(train) + len(val) + len(test)
        assert total == len(df)

    def test_approx_80_10_10(self):
        df = _make_dummy_df(1000)
        train, val, test = _stratified_split(df)
        assert 750 <= len(train) <= 850
        assert 75 <= len(val) <= 125
        assert 75 <= len(test) <= 125

    def test_no_overlap(self):
        df = _make_dummy_df(300)
        train, val, test = _stratified_split(df)
        # Reset index so we can compare
        train_idx = set(train.index)
        val_idx = set(val.index)
        test_idx = set(test.index)
        assert train_idx.isdisjoint(val_idx)
        assert train_idx.isdisjoint(test_idx)
        assert val_idx.isdisjoint(test_idx)

    def test_all_label_columns_preserved(self):
        df = _make_dummy_df(200)
        train, val, test = _stratified_split(df)
        for split in (train, val, test):
            for label in LABELS:
                assert label in split.columns

    def test_comment_text_preserved(self):
        df = _make_dummy_df(200)
        train, val, test = _stratified_split(df)
        for split in (train, val, test):
            assert "comment_text" in split.columns


# ---------------------------------------------------------------------------
# run_pipeline — integration smoke test (skipped if CSV not present)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not __import__("pathlib").Path("data/train.csv").exists(),
    reason="data/train.csv not present (download from Kaggle first)",
)
def test_run_pipeline_smoke():
    from src.data_pipeline import run_pipeline
    import pathlib

    train, val, test = run_pipeline("data/train.csv", use_langchain=False)

    # Basic shape checks
    assert len(train) > 0
    assert len(val) > 0
    assert len(test) > 0

    for split in (train, val, test):
        assert "comment_text" in split.columns
        for label in LABELS:
            assert label in split.columns

    # Parquet files written
    assert pathlib.Path("data/processed/train_clean.parquet").exists()
    assert pathlib.Path("data/processed/val_clean.parquet").exists()
    assert pathlib.Path("data/processed/test_clean.parquet").exists()
