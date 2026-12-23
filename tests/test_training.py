"""Trains the real model and serves it. Skipped where scikit-learn cannot load."""

import pytest

pytest.importorskip("sklearn.ensemble", exc_type=ImportError)

from fastapi.testclient import TestClient  # noqa: E402
from sklearn.datasets import load_breast_cancer  # noqa: E402

from ml_api import main  # noqa: E402
from ml_api.config import FEATURES  # noqa: E402
from ml_api.train import train  # noqa: E402


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    path = tmp_path_factory.mktemp("artifacts")
    return path, train(path)


def test_model_quality(trained):
    _, metadata = trained
    assert metadata["test_metrics"]["roc_auc"] > 0.95
    assert metadata["test_metrics"]["recall"] > 0.85


def test_api_serves_the_trained_model(trained, monkeypatch):
    monkeypatch.setattr(main, "ARTIFACT_DIR", trained[0])
    data = load_breast_cancer(as_frame=True)
    rows = data.data[list(FEATURES.values())].rename(columns={v: k for k, v in FEATURES.items()})
    with TestClient(main.app) as client:
        resp = client.post("/predict/batch", json={"samples": rows.to_dict("records")})
    assert resp.status_code == 200
    # Guards against flipped labels or a wrong feature order between training and serving.
    expected = ["malignant" if t == 0 else "benign" for t in data.target]
    got = [p["prediction"] for p in resp.json()["predictions"]]
    assert sum(a == b for a, b in zip(got, expected)) / len(expected) > 0.9
