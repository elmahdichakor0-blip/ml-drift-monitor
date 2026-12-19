from __future__ import annotations

from fastapi import FastAPI, HTTPException

from drift_monitor.metrics import DriftStatus, evaluate_feature_drift
from drift_monitor.schemas import AnalyzeRequest, AnalyzeResponse, FeatureReport

app = FastAPI(
    title="ML Drift Monitor",
    version="0.1.0",
    description="Minimal statistical data drift monitoring API using PSI and KS-test.",
)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze_drift(payload: AnalyzeRequest) -> AnalyzeResponse:
    if payload.psi_warning >= payload.psi_drift:
        raise HTTPException(
            status_code=422,
            detail="psi_warning must be strictly lower than psi_drift.",
        )

    reports: dict[str, FeatureReport] = {}
    statuses: list[DriftStatus] = []

    for name, feature in payload.features.items():
        try:
            result = evaluate_feature_drift(
                reference=feature.reference,
                current=feature.current,
                bins=payload.bins,
                psi_warning=payload.psi_warning,
                psi_drift=payload.psi_drift,
                alpha=payload.alpha,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid data for feature '{name}': {exc}",
            ) from exc

        reports[name] = FeatureReport(
            psi=result.psi,
            ks_statistic=result.ks_statistic,
            ks_p_value=result.ks_p_value,
            status=result.status,
        )
        statuses.append(result.status)

    if "DRIFT" in statuses:
        overall: DriftStatus = "DRIFT"
    elif "WARNING" in statuses:
        overall = "WARNING"
    else:
        overall = "OK"

    return AnalyzeResponse(overall_status=overall, features=reports)
