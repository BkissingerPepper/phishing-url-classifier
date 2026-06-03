"""FastAPI service exposing the phishing classifier.

Run with:
    uvicorn app.api:app --reload

Then POST to /predict with {"url": "http://..."} or open /docs for the
interactive Swagger UI.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.predict import predict

app = FastAPI(
    title="Phishing URL Classifier",
    description="Lexical-feature phishing detector. Educational use only.",
    version="0.1.0",
)


class URLRequest(BaseModel):
    url: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
def predict_endpoint(req: URLRequest) -> dict:
    if not req.url.strip():
        raise HTTPException(status_code=400, detail="url must not be empty")
    try:
        return predict(req.url)
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Model not found. Train one first: python -m src.train",
        )
