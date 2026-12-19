from __future__ import annotations

from pydantic import BaseModel, Field

from drift_monitor.metrics import DriftStatus


class FeatureInput(BaseModel):
    reference: list[float] = Field(..., min_length=2)
    current: list[float] = Field(..., min_length=2)


class AnalyzeRequest(BaseModel):
    features: dict[str, FeatureInput] = Field(..., min_length=1)
    bins: int = Field(default=10, ge=2, le=100)
    psi_warning: float = Field(default=0.1, gt=0.0)
    psi_drift: float = Field(default=0.25, gt=0.0)
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)


class FeatureReport(BaseModel):
    psi: float
    ks_statistic: float
    ks_p_value: float
    status: DriftStatus


class AnalyzeResponse(BaseModel):
    overall_status: DriftStatus
    features: dict[str, FeatureReport]
