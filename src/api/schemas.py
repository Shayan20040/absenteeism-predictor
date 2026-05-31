"""
schemas.py
----------
Pydantic models for the Absenteeism Predictor API.

Every field matches a column in the raw Absenteeism_data.csv so the
API accepts the same input format that the model was trained on.
"""

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class EmployeeRecord(BaseModel):
    """A single employee record for absence risk prediction."""

    Reason_for_Absence: int = Field(
        ..., ge=0, le=28,
        description="ICD-10 absence reason code (0-28).",
        examples=[15],
        alias="Reason for Absence",
    )
    Date: str = Field(
        ...,
        description="Date in DD/MM/YYYY format.",
        examples=["07/07/2015"],
    )
    Transportation_Expense: int = Field(
        ..., ge=0,
        description="Monthly transportation expense (currency units).",
        examples=[289],
        alias="Transportation Expense",
    )
    Distance_to_Work: int = Field(
        ..., ge=0,
        description="Distance from home to work (km).",
        examples=[36],
        alias="Distance to Work",
    )
    Age: int = Field(..., ge=18, le=70, description="Employee age.", examples=[33])
    Daily_Work_Load_Average: float = Field(
        ..., ge=0,
        description="Average daily workload (minutes).",
        examples=[239.554],
        alias="Daily Work Load Average",
    )
    Body_Mass_Index: float = Field(
        ..., ge=10, le=60,
        description="Body Mass Index.",
        examples=[30.0],
        alias="Body Mass Index",
    )
    Education: int = Field(
        ..., ge=1, le=4,
        description="Education level: 1=high school, 2=graduate, 3=postgraduate, 4=master/doctor.",
        examples=[1],
    )
    Children: int = Field(..., ge=0, description="Number of children.", examples=[2])
    Pets: int = Field(..., ge=0, description="Number of pets.", examples=[1])

    model_config = {"populate_by_name": True}


class BatchEmployeeRequest(BaseModel):
    """A batch of employee records (max 200)."""
    records: list[EmployeeRecord] = Field(..., min_length=1, max_length=200)


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------

class PredictionResponse(BaseModel):
    """Prediction result for one employee record."""
    probability: float = Field(description="Probability of excessive absenteeism (0-1).")
    prediction:  int   = Field(description="Binary prediction: 1=excessive, 0=normal.")
    risk_label:  str   = Field(description="'High Risk' or 'Low Risk'.")


class BatchPredictionResponse(BaseModel):
    """Prediction results for a batch of employee records."""
    results:         list[PredictionResponse]
    total:           int = Field(description="Number of records processed.")
    high_risk_count: int = Field(description="Number predicted as High Risk.")
    low_risk_count:  int = Field(description="Number predicted as Low Risk.")


class HealthResponse(BaseModel):
    """API health-check response."""
    status:       str
    model_loaded: bool
    version:      str
