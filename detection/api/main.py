# api/main.py
"""
FastAPI inference endpoint for fraud detection.

Endpoints:
    POST /predict          – score a single transaction
    POST /predict/batch    – score up to 100 transactions
    GET  /health           – liveness probe

Security measures applied here:
  • Input validation via Pydantic (type coercion + bounds checking).
  • Raw identifiers tokenised before any ML processing.
  • No raw identifiers returned in responses.
  • Model predictions never logged with PII.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from config.settings import get_settings
from data.feature_engineering import PaySimPipeline
from model.ann import FraudANN
from security.key_manager import KeyManager
from tokenization.tokenizer import HMACTokenizer
from vault.token_vault import TokenVault

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

settings = get_settings()

# ── App lifecycle ──────────────────────────────────────────────────────────────

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model + pipeline once at startup."""
    logger.info("Loading fraud detection model…")

    km        = KeyManager(settings.master_key_bytes)
    tokenizer = HMACTokenizer(settings.hmac_secret_bytes)
    vault     = TokenVault(km, tokenizer, settings.db_url)
    pipeline  = PaySimPipeline(vault, scaler_path=settings.SCALER_PATH)
    pipeline.load_scaler()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Infer input_dim from scaler
    input_dim = pipeline._scaler.n_features_in_
    model     = FraudANN(input_dim=input_dim).to(device)
    model.load_state_dict(torch.load(settings.MODEL_PATH, map_location=device))
    model.eval()

    _state.update({"model": model, "pipeline": pipeline, "device": device})
    logger.info("Model loaded. API ready.")
    yield
    _state.clear()


app = FastAPI(
    title="Fraud Detection API",
    version="1.0.0",
    lifespan=lifespan,
)

# ── Schemas ───────────────────────────────────────────────────────────────────

VALID_TYPES = {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}


class TransactionIn(BaseModel):
    step:           int   = Field(..., ge=1,  description="Hour of simulation")
    type:           str   = Field(...,        description="Transaction type")
    amount:         float = Field(..., ge=0,  description="Transaction amount")
    nameOrig:       str   = Field(...,        description="Originator account ID")
    oldbalanceOrg:  float = Field(..., ge=0)
    newbalanceOrig: float = Field(..., ge=0)
    nameDest:       str   = Field(...,        description="Destination account ID")
    oldbalanceDest: float = Field(..., ge=0)
    newbalanceDest: float = Field(..., ge=0)

    @field_validator("type")
    @classmethod
    def validate_type(cls, v: str) -> str:
        if v.upper() not in VALID_TYPES:
            raise ValueError(f"type must be one of {VALID_TYPES}")
        return v.upper()


class PredictionOut(BaseModel):
    token_orig:    str
    token_dest:    str
    fraud_prob:    float
    is_fraud:      bool
    risk_level:    Literal["LOW", "MEDIUM", "HIGH"]


class BatchIn(BaseModel):
    transactions: list[TransactionIn] = Field(..., max_length=100)


class BatchOut(BaseModel):
    predictions: list[PredictionOut]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _score(transactions: list[TransactionIn]) -> list[PredictionOut]:
    pipeline: PaySimPipeline = _state["pipeline"]
    model:    FraudANN       = _state["model"]
    device                   = _state["device"]
    vault: TokenVault        = pipeline._vault
    tokenizer: HMACTokenizer = vault._tokenizer

    # Tokenise identifiers
    results = []
    for tx in transactions:
        token_orig = vault.store(tx.nameOrig)
        token_dest = vault.store(tx.nameDest)

        # Build a single-row DataFrame the pipeline understands
        row = tx.model_dump()
        df  = pd.DataFrame([row])
        X   = pipeline.transform(df)

        tensor = torch.tensor(X, dtype=torch.float32).to(device)
        prob   = model.predict_proba(tensor).item()

        risk = "LOW" if prob < 0.3 else ("MEDIUM" if prob < 0.7 else "HIGH")
        results.append(
            PredictionOut(
                token_orig=token_orig,
                token_dest=token_dest,
                fraud_prob=round(prob, 6),
                is_fraud=prob >= 0.5,
                risk_level=risk,
            )
        )
    return results


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": "model" in _state}


@app.post("/predict", response_model=PredictionOut)
async def predict(tx: TransactionIn):
    try:
        return _score([tx])[0]
    except Exception as exc:
        logger.exception("Prediction error")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/predict/batch", response_model=BatchOut)
async def predict_batch(batch: BatchIn):
    try:
        preds = _score(batch.transactions)
        return BatchOut(predictions=preds)
    except Exception as exc:
        logger.exception("Batch prediction error")
        raise HTTPException(status_code=500, detail=str(exc)) from exc