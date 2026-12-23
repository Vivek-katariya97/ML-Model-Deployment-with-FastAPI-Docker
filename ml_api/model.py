"""Load the trained model and turn feature values into predictions."""

import json
from pathlib import Path
from typing import Dict, List, Sequence

import joblib


class ModelService:
    def __init__(self, model, metadata: dict):
        self.model = model
        self.metadata = metadata

    @classmethod
    def load(cls, artifact_dir: Path) -> "ModelService":
        model_path = artifact_dir / "model.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"{model_path} not found. Train it first: python -m ml_api.train")
        metadata = json.loads((artifact_dir / "metadata.json").read_text(encoding="utf-8"))
        return cls(joblib.load(model_path), metadata)

    def predict(self, samples: Sequence[Dict[str, float]]) -> List[dict]:
        rows = [[sample[name] for name in self.metadata["features"]] for sample in samples]
        probabilities = self.model.predict_proba(rows)
        return [
            {
                "prediction": "malignant" if float(p[1]) >= self.metadata["threshold"] else "benign",
                "probability_malignant": round(float(p[1]), 4),
                "out_of_range_features": self._out_of_range(sample),
            }
            for sample, p in zip(samples, probabilities)
        ]

    def _out_of_range(self, sample: Dict[str, float]) -> List[str]:
        """Features outside what the model saw in training, where it is least reliable."""
        ranges = self.metadata["training_ranges"]
        return [name for name, (low, high) in ranges.items() if not low <= sample[name] <= high]
