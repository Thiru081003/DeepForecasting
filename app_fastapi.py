# app_fastapi.py
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import numpy as np
from stage5_save_and_infer import load_model, predict_from_numpy

app = FastAPI(title="TimeSeries-Attention-Inference")

# Load model once at startup
MODEL_PATH = "attention_model.pt"
model, device = load_model(MODEL_PATH)

class PredictRequest(BaseModel):
    sequence: list  # list of lists: [[f1,f2,...], [f1,f2,...], ...] length = seq_len

class PredictResponse(BaseModel):
    prediction: float

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    seq = np.array(req.sequence, dtype=float)
    if seq.ndim != 2:
        return {"prediction": None}
    pred = predict_from_numpy(model, device, seq)
    # if batch of 1, pred is scalar or array of length 1
    return {"prediction": float(np.atleast_1d(pred)[0])}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
