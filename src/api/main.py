"""
main.py
-------
FastAPI application for the Absenteeism Predictor.

Endpoints
---------
GET  /health          -> API status
POST /predict         -> Single employee absence risk prediction
POST /predict/batch   -> Batch prediction (up to 200 records)

Run locally:
    uvicorn src.api.main:app --reload
"""

import logging

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import (
    BatchEmployeeRequest,
    BatchPredictionResponse,
    EmployeeRecord,
    HealthResponse,
    PredictionResponse,
)
from src.models.absenteeism_model import get_model

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Absenteeism Predictor API",
    description=(
        "Predicts whether an employee is at **high risk** of excessive absenteeism "
        "using a Logistic Regression model trained on workplace absence data. "
        "Features include reason for absence, transportation expense, BMI, age, "
        "education, children, pets, and calendar information."
    ),
    version="1.0.0",
    contact={"name": "Your Name", "url": "https://github.com/your-username"},
    license_info={"name": "MIT"},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------
@app.on_event("startup")
async def startup_event() -> None:
    """Pre-load the model so the first request is not slow."""
    try:
        get_model()
        logger.info("AbsenteeismModel loaded successfully on startup.")
    except FileNotFoundError as e:
        logger.error("Could not load model: %s", e)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["Utility"],
)
async def health() -> HealthResponse:
    """Returns API status and whether the ML model is loaded."""
    try:
        get_model()
        model_loaded = True
    except FileNotFoundError:
        model_loaded = False

    return HealthResponse(
        status="ok" if model_loaded else "degraded",
        model_loaded=model_loaded,
        version="1.0.0",
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict absenteeism risk for one employee",
    tags=["Prediction"],
)
async def predict(record: EmployeeRecord) -> PredictionResponse:
    """
    Predict whether a single employee is at high risk of excessive absenteeism.

    Returns the raw probability, a binary prediction (0/1), and a
    human-readable risk label ('High Risk' / 'Low Risk').
    """
    try:
        model  = get_model()
        result = model.predict_single(record.model_dump(by_alias=False))
        return PredictionResponse(**result)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception:
        logger.exception("Unexpected error during prediction.")
        raise HTTPException(status_code=500, detail="Internal server error.")


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    summary="Predict absenteeism risk for multiple employees",
    tags=["Prediction"],
)
async def predict_batch(request: BatchEmployeeRequest) -> BatchPredictionResponse:
    """
    Predict absenteeism risk for a **batch** of up to 200 employee records.

    Returns individual predictions plus aggregate high/low risk counts.
    """
    try:
        model   = get_model()
        results = [
            PredictionResponse(**model.predict_single(r.model_dump(by_alias=False)))
            for r in request.records
        ]
        high_risk = sum(1 for r in results if r.prediction == 1)
        return BatchPredictionResponse(
            results=results,
            total=len(results),
            high_risk_count=high_risk,
            low_risk_count=len(results) - high_risk,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception:
        logger.exception("Unexpected error during batch prediction.")
        raise HTTPException(status_code=500, detail="Internal server error.")
