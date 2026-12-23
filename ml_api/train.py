"""Train, compare and save the model.

    python -m ml_api.train

Candidates are compared with cross-validation on the training split only. The
test split is used once, to report how the chosen model does on unseen data.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml_api.config import ARTIFACT_DIR, FEATURES, THRESHOLD

SEED = 42


def load_data():
    data = load_breast_cancer(as_frame=True)
    X = data.data[list(FEATURES.values())].to_numpy()
    y = (data.target == 0).astype(int).to_numpy()  # scikit-learn uses 0 for malignant; here 1 = malignant
    return X, y


def candidates():
    return {
        # Scaling is part of the pipeline, so the API applies exactly what training did.
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
    }


def train(output_dir: Path = ARTIFACT_DIR) -> dict:
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = candidates()
    cv_scores = {
        name: float(cross_val_score(model, X_train, y_train, cv=folds, scoring="roc_auc").mean())
        for name, model in models.items()
    }
    best = max(cv_scores, key=cv_scores.get)
    model = models[best].fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predicted = (probabilities >= THRESHOLD).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_test, predicted).ravel())
    metadata = {
        "model": best,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "threshold": THRESHOLD,
        "features": list(FEATURES),
        "training_ranges": {
            name: [float(X_train[:, i].min()), float(X_train[:, i].max())] for i, name in enumerate(FEATURES)
        },
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "cv_roc_auc": {name: round(score, 4) for name, score in cv_scores.items()},
        "test_metrics": {
            "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
            "precision": round(float(precision_score(y_test, predicted)), 4),
            "recall": round(float(recall_score(y_test, predicted)), 4),
            "f1": round(float(f1_score(y_test, predicted)), 4),
        },
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "model.joblib")
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
