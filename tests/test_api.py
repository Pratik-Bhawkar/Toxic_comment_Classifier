"""
tests/test_api.py

Integration tests for src/api.py using FastAPI's TestClient.
The inference engine is mocked so no real models are needed.

Run with:
    pytest tests/test_api.py -v
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.config import LABELS


# ---------------------------------------------------------------------------
# Fixture: mock engine + test client
# ---------------------------------------------------------------------------


def _make_mock_engine():
    """Build a MagicMock that looks like ToxicInferenceEngine."""
    engine = MagicMock()
    engine.model_type = "ensemble"
    engine.thresholds = {l: 0.5 for l in LABELS}
    engine.thresholds["threat"] = 0.35

    def fake_predict(texts, return_probs=False, log_to_mongo=True):
        results = []
        for text in texts:
            prob_dict = {l: 0.1 for l in LABELS}
            prob_dict["toxic"] = 0.9  # always flag as toxic in tests
            pred_dict = {
                l: prob_dict[l] >= engine.thresholds.get(l, 0.5)
                for l in LABELS
            }
            r = {
                "text": text,
                "predictions": pred_dict,
                "is_any_toxic": any(pred_dict.values()),
            }
            if return_probs:
                r["probabilities"] = prob_dict
            results.append(r)
        return results

    engine.predict.side_effect = fake_predict
    return engine


@pytest.fixture
def client():
    """Return a TestClient with the engine pre-populated."""
    import src.api as api_module

    mock_engine = _make_mock_engine()

    with patch.object(api_module, "_engine", mock_engine):
        # Also mock mongo build_indexes and startup event
        with patch("src.api.build_indexes", return_value=None):
            with TestClient(api_module.app, raise_server_exceptions=True) as c:
                yield c


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------


class TestHealthEndpoint:
    def test_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_response_has_status_ok(self, client):
        data = client.get("/health").json()
        assert data["status"] == "ok"

    def test_response_has_model_version(self, client):
        data = client.get("/health").json()
        assert "model_version" in data

    def test_response_has_labels(self, client):
        data = client.get("/health").json()
        assert "labels" in data
        assert set(data["labels"]) == set(LABELS)


# ---------------------------------------------------------------------------
# POST /predict
# ---------------------------------------------------------------------------


class TestPredictEndpoint:
    def test_returns_200(self, client):
        resp = client.post("/predict", json={"text": "You are awful!"})
        assert resp.status_code == 200

    def test_response_has_predictions(self, client):
        data = client.post("/predict", json={"text": "test"}).json()
        assert "predictions" in data

    def test_all_labels_in_predictions(self, client):
        data = client.post("/predict", json={"text": "test"}).json()
        for label in LABELS:
            assert label in data["predictions"]

    def test_predictions_are_bool(self, client):
        data = client.post("/predict", json={"text": "test"}).json()
        for label in LABELS:
            assert isinstance(data["predictions"][label], bool)

    def test_is_any_toxic_present(self, client):
        data = client.post("/predict", json={"text": "test"}).json()
        assert "is_any_toxic" in data

    def test_latency_ms_present(self, client):
        data = client.post("/predict", json={"text": "test"}).json()
        assert "latency_ms" in data
        assert data["latency_ms"] >= 0

    def test_return_probs_false_no_probabilities(self, client):
        data = client.post(
            "/predict", json={"text": "test", "return_probs": False}
        ).json()
        assert data.get("probabilities") is None

    def test_return_probs_true_includes_probabilities(self, client):
        data = client.post(
            "/predict", json={"text": "test", "return_probs": True}
        ).json()
        assert "probabilities" in data
        for label in LABELS:
            assert label in data["probabilities"]

    def test_empty_text_rejected(self, client):
        resp = client.post("/predict", json={"text": ""})
        assert resp.status_code == 422

    def test_missing_text_rejected(self, client):
        resp = client.post("/predict", json={})
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# POST /predict/batch
# ---------------------------------------------------------------------------


class TestBatchPredictEndpoint:
    def test_returns_200(self, client):
        resp = client.post("/predict/batch", json={"texts": ["hello", "world"]})
        assert resp.status_code == 200

    def test_result_count_matches_input(self, client):
        texts = ["a", "b", "c"]
        data = client.post("/predict/batch", json={"texts": texts}).json()
        assert data["total"] == len(texts)
        assert len(data["results"]) == len(texts)

    def test_empty_list_rejected(self, client):
        resp = client.post("/predict/batch", json={"texts": []})
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# GET /thresholds
# ---------------------------------------------------------------------------


class TestThresholdsEndpoint:
    def test_get_returns_200(self, client):
        resp = client.get("/thresholds")
        assert resp.status_code == 200

    def test_all_labels_present(self, client):
        data = client.get("/thresholds").json()
        for label in LABELS:
            assert label in data["thresholds"]


# ---------------------------------------------------------------------------
# PATCH /thresholds
# ---------------------------------------------------------------------------


class TestUpdateThresholdEndpoint:
    def test_valid_update(self, client):
        import src.api as api_module

        # mock update_threshold on the engine
        with patch.object(
            api_module._engine, "update_threshold", return_value=None
        ):
            resp = client.patch(
                "/thresholds", json={"label": "threat", "threshold": 0.25}
            )
        assert resp.status_code == 200

    def test_invalid_label_422(self, client):
        resp = client.patch(
            "/thresholds", json={"label": "not_a_label", "threshold": 0.5}
        )
        assert resp.status_code == 422

    def test_threshold_out_of_range_422(self, client):
        resp = client.patch(
            "/thresholds", json={"label": "toxic", "threshold": 1.5}
        )
        assert resp.status_code == 422
