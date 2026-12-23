from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from ml_api.config import ARTIFACT_DIR
from ml_api.model import ModelService
from ml_api.schemas import BatchRequest, BatchResponse, Measurements, ModelInfo, Prediction


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Fail at startup if the model is missing, rather than running and rejecting every request.
    app.state.service = ModelService.load(ARTIFACT_DIR)
    yield


app = FastAPI(
    title="Tumour Classification API",
    description="Serves a scikit-learn model. A learning project, not a medical device.",
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    """The app only starts once the model is loaded, so a response means it is ready."""
    return {"status": "ok"}


@app.get("/model/info", response_model=ModelInfo)
def model_info(request: Request):
    return request.app.state.service.metadata


@app.post("/predict", response_model=Prediction)
def predict(sample: Measurements, request: Request):
    return request.app.state.service.predict([sample.model_dump()])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest, request: Request):
    return {"predictions": request.app.state.service.predict([s.model_dump() for s in batch.samples])}
