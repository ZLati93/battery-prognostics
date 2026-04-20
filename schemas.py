from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum

class BatteryType(str, Enum):
    B0005 = "B0005"
    B0006 = "B0006"
    B0007 = "B0007"
    B0018 = "B0018"
    B0020 = "B0020"
    B0032 = "B0032"
    B0050 = "B0050"
    B0052 = "B0052"
    B0053 = "B0053"
    B0054 = "B0054"
    B0055 = "B0055"
    B0056 = "B0056"
    B0057 = "B0057"
    B0058 = "B0058"
    B0061 = "B0061"

class PredictionRequest(BaseModel):
    """
    Request payload for battery prediction.
    Single cycle data point.
    """
    battery_id: BatteryType = Field(default= BatteryType.B0005, description="Battery identifier")
    cycle: int = Field(default=0, ge=0, description="Cycle number")
    voltage: float = Field(default=3.7, ge=2.5, le=4.5, description="Voltage (V)")
    temperature: float = Field(default=25.0, ge=0.0, le=60.0, description="Temperature (C)")

class SOHResponse(BaseModel):
    """
    Response for SOH prediction.
    """
    soh: float = Field(..., ge=0.0, le=100.0, description="State of Health (%)")

class RULResponse(BaseModel):
    """
    Response for RUL prediction.
    """
    rul: int = Field(..., ge=0, description="Remaining Useful Life (cycles)")

class CombinedResponse(BaseModel):
    """
    Combined SOH and RUL response.
    """
    soh: float = Field(..., ge=0.0, le=100.0, description="State of Health (%)")
    rul: int = Field(..., ge=0, description="Remaining Useful Life (cycles)")
    status: str = "success"

# For batch predictions (future)
class BatchPredictionRequest(BaseModel):
    requests: list[PredictionRequest]

class BatchSOHResponse(BaseModel):
    predictions: list[SOHResponse]
    mean_soh: float
    std_soh: float

