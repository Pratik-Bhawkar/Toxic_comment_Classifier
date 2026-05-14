"""
tests/test_inference.py

Unit tests for src/inference.py

Tests run WITHOUT any real model checkpoints by mocking the model loaders.

Run with:
    pytest tests/test_inference.py -v
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.config import LABELS


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _make_fake_engine():
    """
    Build a ToxicInferenceEngine with all model loading bypassed,
    but _get_raw_probs returning deterministic probabilities.
    """
    from src.inference import ToxicInferenceEngine

    engine = ToxicInferenceEngine.__new__(ToxicInferenceEngine)
    engine.model_type = "baseline"
    engine.device = "cpu"
    engine.thresholds = {
        "toxic": 0.5,
        "severe_toxic": 0.5,
        "obscene": 0.5,
        "threat": 0.35,
        "insult": 0.5,
        "identity_hate": 0.4,
    }
    engine._pytorch_model = None
    engine._keras_model = None
    engine._sklearn_model = None

    # Inject a fake _get_raw_probs
    def fake_probs(texts):
        n = len(texts)
        arr = np.zeros((n, len(LABELS)), dtype=np.float32)
        # Force first text to be "toxic"
        arr[0, 0] = 0.9  # toxic prob = 0.9
        return arr

    engine._get_raw_probs = fake_probs
    return engine


# ---------------------------------------------------------------------------
# predict()
# ---------------------------------------------------------------------------


class TestPredict:
    def setup_method(self):
        self.engine = _make_fake_engine()

    def test_single_string_input(self):
        results = self.engine.predict("hello world", log_to_mongo=False)
        assert isinstance(results, list)
        assert len(results) == 1

    def test_list_input(self):
        results = self.engine.predict(["hello", "world"], log_to_mongo=False)
        assert len(results) == 2

    def test_result_keys(self):
        results = self.engine.predict("test comment", log_to_mongo=False)
        r = results[0]
        assert "text" in r
        assert "predictions" in r
        assert "is_any_toxic" in r

    def test_all_labels_present(self):
        results = self.engine.predict("test", log_to_mongo=False)
        preds = results[0]["predictions"]
        for label in LABELS:
            assert label in preds

    def test_return_probs_false_by_default(self):
        results = self.engine.predict("test", log_to_mongo=False)
        assert "probabilities" not in results[0]

    def test_return_probs_true(self):
        results = self.engine.predict("test", return_probs=True, log_to_mongo=False)
        assert "probabilities" in results[0]
        for label in LABELS:
            assert label in results[0]["probabilities"]

    def test_is_any_toxic_true(self):
        """First comment has prob=0.9 for 'toxic' (threshold=0.5) → is_any_toxic=True."""
        results = self.engine.predict("bad comment", log_to_mongo=False)
        assert results[0]["is_any_toxic"] is True

    def test_is_any_toxic_false(self):
        """Second comment has all probs=0 → is_any_toxic=False."""
        results = self.engine.predict(["bad", "clean"], log_to_mongo=False)
        assert results[1]["is_any_toxic"] is False

    def test_predictions_are_bool(self):
        results = self.engine.predict("test", log_to_mongo=False)
        for label, val in results[0]["predictions"].items():
            assert isinstance(val, bool), f"{label} prediction should be bool"

    def test_probabilities_are_float(self):
        results = self.engine.predict("test", return_probs=True, log_to_mongo=False)
        for label, val in results[0]["probabilities"].items():
            assert isinstance(val, float), f"{label} probability should be float"


# ---------------------------------------------------------------------------
# update_threshold()
# ---------------------------------------------------------------------------


class TestUpdateThreshold:
    def setup_method(self):
        self.engine = _make_fake_engine()

    def test_update_valid_label(self, tmp_path, monkeypatch):
        from src import config

        monkeypatch.setattr(
            config.settings, "threshold_config", tmp_path / "thresholds.json"
        )
        self.engine.update_threshold("threat", 0.25)
        assert self.engine.thresholds["threat"] == 0.25

    def test_persists_to_json(self, tmp_path, monkeypatch):
        import json
        from src import config

        thresh_path = tmp_path / "thresholds.json"
        monkeypatch.setattr(config.settings, "threshold_config", thresh_path)
        self.engine.update_threshold("insult", 0.6)
        data = json.loads(thresh_path.read_text())
        assert data["insult"] == 0.6

    def test_invalid_label_raises(self):
        with pytest.raises(ValueError, match="Unknown label"):
            self.engine.update_threshold("not_a_label", 0.5)

    def test_out_of_range_threshold_raises(self):
        with pytest.raises(ValueError, match="in \[0, 1\]"):
            self.engine.update_threshold("toxic", 1.5)


# ---------------------------------------------------------------------------
# batch_predict_csv()
# ---------------------------------------------------------------------------


class TestBatchPredictCSV:
    def setup_method(self):
        self.engine = _make_fake_engine()

    def test_output_csv_created(self, tmp_path):
        import pandas as pd

        df = pd.DataFrame({"comment_text": ["hello", "world", "test"]})
        in_path = str(tmp_path / "input.csv")
        out_path = str(tmp_path / "output.csv")
        df.to_csv(in_path, index=False)

        result = self.engine.batch_predict_csv(in_path, out_path)
        assert (tmp_path / "output.csv").exists()

    def test_output_has_prediction_columns(self, tmp_path):
        import pandas as pd

        df = pd.DataFrame({"comment_text": ["hello", "world"]})
        in_path = str(tmp_path / "input.csv")
        out_path = str(tmp_path / "output.csv")
        df.to_csv(in_path, index=False)

        result = self.engine.batch_predict_csv(in_path, out_path)
        for label in LABELS:
            assert f"pred_{label}" in result.columns
            assert f"prob_{label}" in result.columns
        assert "is_any_toxic" in result.columns

    def test_row_count_matches(self, tmp_path):
        import pandas as pd

        n = 5
        df = pd.DataFrame({"comment_text": [f"comment {i}" for i in range(n)]})
        in_path = str(tmp_path / "input.csv")
        out_path = str(tmp_path / "output.csv")
        df.to_csv(in_path, index=False)

        result = self.engine.batch_predict_csv(in_path, out_path)
        assert len(result) == n
