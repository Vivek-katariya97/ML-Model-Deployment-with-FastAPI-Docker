"""API behaviour with a stand-in model, so these run without training."""

import json

import joblib
import pytest
from fastapi.testclient import TestClient

from ml_api import main
from ml_api.config import FEATURES
from ml_api.schemas import EXAMPLE


class FakeModel:
    """Calls a sample malignant when its first feature (radius) is above 15."""

    def predict_proba(self, rows):
        return [[0.1, 0.9] if row[0] > 15 else [0.8, 0.2] for row in rows]


@pytest.fixture
def client(tmp_path, monkeypatch):
    joblib.dump(FakeModel(), tmp_path / "model.joblib")
    (tmp_path / "metadata.json").write_text(json.dumps({
        "model": "fake", "trained_at": "2026-01-01", "sklearn_version": "0", "threshold": 0.5,
        "features": list(FEATURES), "training_ranges": {name: [0, 2000] for name in FEATURES},
        "train_rows": 1, "test_rows": 1, "cv_roc_auc": {}, "test_metrics": {}, "confusion_matrix": {},
    }))
    monkeypatch.setattr(main, "ARTIFACT_DIR", tmp_path)
    with TestClient(main.app) as c:
        yield c


def test_health_and_info(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/model/info").json()["features"] == list(FEATURES)


def test_predict(client):
    resp = client.post("/predict", json=EXAMPLE)
    assert resp.status_code == 200
    assert resp.json() == {
        "prediction": "malignant", "probability_malignant": 0.9, "out_of_range_features": []
    }


def test_batch_keeps_order(client):
    samples = [EXAMPLE, {**EXAMPLE, "radius": 10}]
    body = client.post("/predict/batch", json={"samples": samples}).json()
    assert [p["prediction"] for p in body["predictions"]] == ["malignant", "benign"]


def test_flags_values_outside_training_range(client):
    body = client.post("/predict", json={**EXAMPLE, "area": 9999}).json()
    assert body["out_of_range_features"] == ["area"]


@pytest.mark.parametrize("bad", [
    {**EXAMPLE, "radius": "abc"},
    {**EXAMPLE, "radius": -1},
    {**EXAMPLE, "unknown": 1},
    {k: v for k, v in EXAMPLE.items() if k != "radius"},
])
def test_rejects_invalid_input(client, bad):
    assert client.post("/predict", json=bad).status_code == 422


def test_rejects_empty_batch(client):
    assert client.post("/predict/batch", json={"samples": []}).status_code == 422


def test_refuses_to_start_without_a_model(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "ARTIFACT_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="ml_api.train"):
        with TestClient(main.app):
            pass
