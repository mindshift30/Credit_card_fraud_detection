"""Python inference API for the Vercel-hosted fraud demo."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.pipeline import Pipeline

from features import RAW_COLUMNS, build_features


LOGGER = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", "fraud_pipeline.pkl"))
if not MODEL_PATH.is_absolute():
    MODEL_PATH = ROOT / MODEL_PATH
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_CSV_ROWS = 10_000
CSV_CHUNK_SIZE = 5_000

app = FastAPI(title="Transaction Risk Desk API", version="1.0.0")
origins = [origin.strip() for origin in os.getenv("ALLOWED_ORIGINS", "*").split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class TransactionRequest(BaseModel):
    trans_date_trans_time: str
    category: str = Field(min_length=1, max_length=100)
    amt: float = Field(ge=0, le=1_000_000_000)
    city_pop: int = Field(ge=0, le=2_147_483_647)
    customer_age: int = Field(ge=18, le=120)
    lat: float = Field(ge=-90, le=90)
    long: float = Field(ge=-180, le=180)
    merch_lat: float = Field(ge=-90, le=90)
    merch_long: float = Field(ge=-180, le=180)


@lru_cache(maxsize=1)
def get_pipeline() -> Pipeline:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Deploy fraud_pipeline.pkl with the API."
        )
    return joblib.load(MODEL_PATH)


def predict_risks(features: pd.DataFrame) -> np.ndarray:
    pipeline = get_pipeline()
    fraud_indices = np.flatnonzero(pipeline.classes_ == 1)
    if len(fraud_indices) != 1:
        raise RuntimeError("The model does not contain exactly one fraud class.")
    return pipeline.predict_proba(features)[:, int(fraud_indices[0])] * 100


def score_frame(frame: pd.DataFrame, row_offset: int = 0) -> list[dict[str, object]]:
    features = build_features(frame)
    risks = predict_risks(features)
    timestamps = pd.to_datetime(frame["trans_date_trans_time"], errors="raise")
    return [
        {
            "row_number": row_offset + index + 1,
            "transaction_time": str(timestamps.iloc[index]),
            "category": str(features["category"].iloc[index]),
            "amount": float(features["amt"].iloc[index]),
            "customer_age": int(features["customer_age"].iloc[index]),
            "city_population": int(features["city_pop"].iloc[index]),
            "distance_km": float(features["distance_km"].iloc[index]),
            "risk_score": float(risks[index]),
        }
        for index in range(len(frame))
    ]


def check_model() -> None:
    try:
        get_pipeline()
    except (FileNotFoundError, OSError, EOFError, ValueError) as error:
        LOGGER.exception("Unable to load the fraud model.")
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.get("/api/health")
def health() -> dict[str, str]:
    check_model()
    return {"status": "ok"}


@app.get("/api/categories")
def categories() -> dict[str, list[str]]:
    check_model()
    pipeline = get_pipeline()
    values = pipeline.named_steps["preprocess"].named_transformers_["category"].categories_[0]
    return {"categories": [str(value) for value in values]}


@app.post("/api/score")
def score_transaction(transaction: TransactionRequest) -> dict[str, float]:
    check_model()
    try:
        frame = pd.DataFrame([transaction.model_dump()])
        risk = float(score_frame(frame)[0]["risk_score"])
    except (ValueError, TypeError, KeyError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"risk_score": risk}


@app.post("/api/score/csv")
async def score_csv(file: Annotated[UploadFile, File()]) -> dict[str, list[dict[str, object]]]:
    try:
        check_model()
        content = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"CSV exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.",
            )
        csv = pd.read_csv(
            BytesIO(content),
            usecols=lambda column: column in {*RAW_COLUMNS, "customer_age"},
            chunksize=CSV_CHUNK_SIZE,
        )
        results: list[dict[str, object]] = []
        for chunk in csv:
            if len(results) + len(chunk) > MAX_CSV_ROWS:
                raise HTTPException(
                    status_code=413,
                    detail=f"CSV exceeds the {MAX_CSV_ROWS:,}-transaction limit.",
                )
            results.extend(score_frame(chunk, row_offset=len(results)))
    except HTTPException:
        raise
    except (ValueError, TypeError, KeyError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise HTTPException(status_code=400, detail=f"Could not score CSV: {error}") from error
    finally:
        await file.close()

    if not results:
        raise HTTPException(status_code=400, detail="The uploaded CSV has no transactions to score.")
    return {"rows": results}
