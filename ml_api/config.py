import os
from pathlib import Path

ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", Path(__file__).resolve().parent.parent / "artifacts"))

# API field name -> column name in the scikit-learn dataset. The order is the model's input order.
FEATURES = {
    "radius": "mean radius",
    "texture": "mean texture",
    "perimeter": "mean perimeter",
    "area": "mean area",
    "smoothness": "mean smoothness",
    "compactness": "mean compactness",
    "concavity": "mean concavity",
    "concave_points": "mean concave points",
    "symmetry": "mean symmetry",
    "fractal_dimension": "mean fractal dimension",
}
THRESHOLD = 0.5
