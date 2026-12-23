# ML Model Deployment with FastAPI & Docker

[![CI](https://github.com/Vivek-katariya97/ML-Model-Deployment-with-FastAPI-Docker/actions/workflows/ci.yml/badge.svg)](https://github.com/Vivek-katariya97/ML-Model-Deployment-with-FastAPI-Docker/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A REST API that serves a trained scikit-learn model, from training to a tested Docker container. The model classifies tumours as benign or malignant from ten cell measurements, using the public Wisconsin breast cancer dataset.

> This is a learning project, not a medical device.

## How it works

```mermaid
flowchart LR
    A[Dataset<br/>569 samples] --> B[Train / test split<br/>455 / 114]
    B --> C[5-fold CV<br/>compare 2 models]
    C --> D[Best model +<br/>metadata.json]
    D --> E[FastAPI service<br/>loads at startup]
    F[JSON request] --> G[Pydantic<br/>validation]
    G --> E
    E --> H[Prediction +<br/>probability]
```

### Key design decisions
- **The model is trained inside the Docker image.** It always matches the installed scikit-learn version, and no binary model file is stored in git.
- **No model, no startup.** If the model is missing, the app stops with a clear error instead of reporting healthy and failing every request.
- **Preprocessing travels with the model.** Scaling is part of the scikit-learn pipeline, so serving applies exactly what training did.
- **Unusual inputs are flagged.** Values outside the range seen in training are listed in `out_of_range_features`, because predictions are least reliable there.

## Results

Models were compared with cross-validation on the training data only. The test set was used once, for the chosen model.

| Model | Cross-validated ROC-AUC |
|---|---|
| **Logistic regression (chosen)** | **0.985** |
| Random forest | 0.984 |

| Test set (114 samples) | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic regression | 0.984 | 0.886 | 0.929 | 0.907 |

It found 39 of 42 malignant samples, missed 3, and raised 5 false alarms. The two models score almost the same, and logistic regression is the simpler one to serve and explain. In real screening, the 0.5 threshold would be lowered to miss fewer malignant cases.

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/predict` | Predict one sample |
| `POST` | `/predict/batch` | Predict up to 1,000 samples |
| `GET` | `/model/info` | Model type, metrics and training details |
| `GET` | `/health` | Readiness check |
| `GET` | `/docs` | Interactive Swagger docs |

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"radius": 17.99, "texture": 10.38, "perimeter": 122.8, "area": 1001.0,
       "smoothness": 0.1184, "compactness": 0.2776, "concavity": 0.3001,
       "concave_points": 0.1471, "symmetry": 0.2419, "fractal_dimension": 0.07871}'
```

```json
{"prediction": "malignant", "probability_malignant": 0.9991, "out_of_range_features": []}
```

Missing fields, unknown fields, text and negative numbers are rejected with a `422` that names the problem.

## Run it

### With Docker

```bash
docker build -t ml-api .
docker run -p 8000:8000 ml-api
```

### Without Docker

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m ml_api.train             # takes a few seconds
uvicorn ml_api.main:app --reload
```

Open http://localhost:8000/docs to try it in the browser.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
ruff check .
```

The tests cover validation, batch order, startup without a model, model quality, and the trained model served through the API. CI also builds the Docker image, starts it and makes a real prediction.

## Project structure

```
├── ml_api/
│   ├── config.py     # feature names, threshold, paths
│   ├── train.py      # compare, evaluate and save the model
│   ├── model.py      # load the model and predict
│   ├── schemas.py    # request and response validation
│   └── main.py       # FastAPI endpoints
├── tests/
├── Dockerfile
└── .github/workflows/ci.yml
```

## Limitations
- The dataset is small and comes from one source, so real-world performance would differ.
- There is no authentication, rate limiting or prediction logging.

## Roadmap
- [ ] Deploy a public demo
- [ ] Log predictions and monitor for data drift
- [ ] Track experiments and model versions with MLflow

## License
MIT
