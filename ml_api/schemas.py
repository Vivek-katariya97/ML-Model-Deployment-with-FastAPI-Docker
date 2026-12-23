from typing import Annotated, Dict, List, Literal

from pydantic import BaseModel, ConfigDict, Field

Measurement = Annotated[float, Field(ge=0, allow_inf_nan=False)]

EXAMPLE = {
    "radius": 17.99, "texture": 10.38, "perimeter": 122.8, "area": 1001.0, "smoothness": 0.1184,
    "compactness": 0.2776, "concavity": 0.3001, "concave_points": 0.1471, "symmetry": 0.2419,
    "fractal_dimension": 0.07871,
}


class Measurements(BaseModel):
    """Mean cell-nucleus measurements for one sample."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": EXAMPLE})

    radius: Measurement
    texture: Measurement
    perimeter: Measurement
    area: Measurement
    smoothness: Measurement
    compactness: Measurement
    concavity: Measurement
    concave_points: Measurement
    symmetry: Measurement
    fractal_dimension: Measurement


class BatchRequest(BaseModel):
    samples: List[Measurements] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    prediction: Literal["benign", "malignant"]
    probability_malignant: float
    out_of_range_features: List[str]


class BatchResponse(BaseModel):
    predictions: List[Prediction]


class ModelInfo(BaseModel):
    model: str
    trained_at: str
    sklearn_version: str
    threshold: float
    features: List[str]
    train_rows: int
    test_rows: int
    cv_roc_auc: Dict[str, float]
    test_metrics: Dict[str, float]
    confusion_matrix: Dict[str, int]
