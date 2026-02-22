from collections import deque
import os
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_FILE = os.path.join(BASE_DIR, "model_bisindo.pkl")
SCALER_FILE = os.path.join(BASE_DIR, "scaler_bisindo.pkl")

if not os.path.exists(MODEL_FILE) or not os.path.exists(SCALER_FILE):
    raise RuntimeError("model_bisindo.pkl atau scaler_bisindo.pkl tidak ditemukan di root proyek")

model = joblib.load(MODEL_FILE)
scaler = joblib.load(SCALER_FILE)

app = FastAPI(title="BISINDO API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

prediction_buffer = deque(maxlen=10)

class PredictRequest(BaseModel):
    features: list[float] = Field(min_length=84, max_length=84)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(req: PredictRequest):
    try:
        input_data = np.array(req.features, dtype=np.float32).reshape(1, -1)
        input_scaled = scaler.transform(input_data)
        raw_prediction = model.predict(input_scaled)[0]
        prediction_buffer.append(str(raw_prediction))
        stable_prediction = max(set(prediction_buffer), key=prediction_buffer.count)
        return {
            "prediction": str(raw_prediction),
            "stable_prediction": stable_prediction,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
