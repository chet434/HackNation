"""FastAPI v1 route handlers for AlarmSense diagnosis, simulation, and catalog endpoints."""

import time
from typing import Any
from fastapi import APIRouter, Body, HTTPException, Query, Request, status
import numpy as np
import pandas as pd

from app.config import (
    DEFAULT_WINDOW_SIZE,
    FAULT_METADATA,
    SENSOR_COLS,
    TARGET_FAULTS,
    get_sensor_label,
)
from app.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    FaultCatalogItem,
    FaultCatalogResponse,
    HealthResponse,
    SimulateRequest,
    SimulateResponse,
)
from app.services.alarm_engine import consolidate_alarm_flood
from app.services.causality import compute_causal_links
from app.services.playbooks import get_playbook
from app.services.predictor import PredictorService

router = APIRouter(tags=["AlarmSense API v1"])


def _get_predictor(request: Request) -> PredictorService:
    """Retrieve preloaded PredictorService from application state."""
    predictor: PredictorService | None = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="PredictorService is not initialized.",
        )
    return predictor


def _run_full_analysis(
    window_df: pd.DataFrame,
    predictor: PredictorService,
) -> dict[str, Any]:
    """Execute alarm flood consolidation, XGBoost + TreeSHAP diagnosis, and playbook lookup."""
    t0 = time.perf_counter()

    alarm_report = consolidate_alarm_flood(
        window_df=window_df,
        baseline=predictor.baseline,
        top_k=5,
    )
    prediction = predictor.predict_window(window_df=window_df, top_k=3)

    fault_id = prediction["predicted_fault_id"]
    fault_meta = FAULT_METADATA[fault_id]
    playbook = get_playbook(fault_id)

    first_tag = alarm_report["first_triggered_tag"]
    first_triggered_label = get_sensor_label(first_tag) if first_tag else None
    candidate_sensors = (
        ([first_tag] if first_tag else [])
        + [alarm["tag"] for alarm in alarm_report["priority_alarms"]]
        + [ev["sensor"] for ev in prediction["shap_evidence"]]
    )
    causal_links = compute_causal_links(
        window_df=window_df,
        candidate_sensors=candidate_sensors,
        max_links=5,
    )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return {
        "raw_alarm_count": alarm_report["raw_alarm_count"],
        "confirmed_alarm_count": alarm_report["confirmed_alarm_count"],
        "priority_alarms": alarm_report["priority_alarms"],
        "first_triggered_tag": first_tag,
        "first_triggered_label": first_triggered_label,
        "reduction_pct": alarm_report["reduction_pct"],
        "root_cause": {
            "fault_id": fault_id,
            "name": fault_meta["name"],
            "equipment_unit": playbook["equipment_unit"],
            "severity_level": playbook["severity_level"],
            "confidence": prediction["confidence"],
            "summary": playbook["summary"],
        },
        "top_causes": prediction["top_causes"],
        "shap_evidence": prediction["shap_evidence"],
        "causal_links": causal_links,
        "recommended_actions": playbook["recommended_actions"],
        "latency_ms": latency_ms,
    }


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    """Return service readiness, artifact status, and number of supported fault classes."""
    predictor = getattr(request.app.state, "predictor", None)
    model_loaded = predictor is not None
    return HealthResponse(
        status="ok" if model_loaded else "degraded",
        model_loaded=model_loaded,
        supported_faults=len(TARGET_FAULTS),
        fault_ids=list(TARGET_FAULTS),
    )


@router.get("/faults", response_model=FaultCatalogResponse)
def list_faults() -> FaultCatalogResponse:
    """Return metadata and operator playbooks for Normal (0) and all 11 supported faults."""
    items: list[FaultCatalogItem] = []
    for fault_id in TARGET_FAULTS:
        meta = FAULT_METADATA[fault_id]
        playbook = get_playbook(fault_id)
        items.append(
            FaultCatalogItem(
                fault_id=fault_id,
                name=meta["name"],
                unit=meta["unit"],
                type=meta["type"],
                description=meta["description"],
                equipment_unit=playbook["equipment_unit"],
                severity_level=playbook["severity_level"],
                summary=playbook["summary"],
                recommended_actions=playbook["recommended_actions"],
            )
        )
    return FaultCatalogResponse(total=len(items), faults=items)


@router.post("/simulate/{fault_id}", response_model=SimulateResponse)
def simulate_fault(
    fault_id: int,
    request: Request,
    step_index: int | None = Query(default=None, ge=0),
    window_size: int | None = Query(default=None, ge=DEFAULT_WINDOW_SIZE, le=500),
    body: SimulateRequest | None = Body(default=None),
) -> SimulateResponse:
    """Slice an unseen test episode window for fault_id and run full diagnosis."""
    if fault_id not in FAULT_METADATA:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unsupported fault_id {fault_id}. Supported: {TARGET_FAULTS}",
        )

    predictor = _get_predictor(request)
    episodes_by_fault: dict[int, list[pd.DataFrame]] = getattr(
        request.app.state, "test_episodes_by_fault", {}
    )
    fault_episodes = episodes_by_fault.get(fault_id, [])

    effective_step = step_index if step_index is not None else (body.step_index if body else 0)
    effective_window = (
        window_size
        if window_size is not None
        else (body.window_size if body else DEFAULT_WINDOW_SIZE)
    )

    eligible_episodes = [ep for ep in fault_episodes if len(ep) >= effective_window]
    if not eligible_episodes:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"No test episodes available for fault_id={fault_id} with length >= {effective_window}.",
        )

    ep_df = eligible_episodes[0]
    ep_id = int(ep_df["episode_id"].iloc[0])
    max_start = len(ep_df) - effective_window
    start_idx = min(effective_step, max_start)

    window_df = ep_df.iloc[start_idx : start_idx + effective_window].reset_index(drop=True)
    analysis = _run_full_analysis(window_df=window_df, predictor=predictor)

    # Collect trend snippet for key driving sensors (first-triggered + SHAP + priority alarms)
    candidate_tags: list[str] = []
    if analysis["first_triggered_tag"]:
        candidate_tags.append(analysis["first_triggered_tag"])
    for ev in analysis["shap_evidence"]:
        if ev["sensor"] not in candidate_tags and ev["sensor"] in window_df.columns:
            candidate_tags.append(ev["sensor"])
    for alarm in analysis["priority_alarms"]:
        if alarm["tag"] not in candidate_tags and alarm["tag"] in window_df.columns:
            candidate_tags.append(alarm["tag"])
    for fallback_col in SENSOR_COLS[:3]:
        if fallback_col not in candidate_tags:
            candidate_tags.append(fallback_col)

    trend_tags = candidate_tags[:5]
    sensor_trends: dict[str, list[float]] = {
        tag: [round(float(val), 4) for val in window_df[tag].tolist()]
        for tag in trend_tags
    }

    return SimulateResponse(
        **analysis,
        simulated_fault_id=fault_id,
        episode_id=ep_id,
        step_index=start_idx,
        window_size=effective_window,
        episode_total_steps=len(ep_df),
        sensor_trends=sensor_trends,
    )


@router.post("/analyze", response_model=AnalyzeResponse)
def analyze_window(
    request: Request,
    payload: AnalyzeRequest | list[dict[str, float]] = Body(...),
) -> AnalyzeResponse:
    """Analyze a custom 20+ row sensor window for alarm consolidation and fault root cause."""
    predictor = _get_predictor(request)

    if isinstance(payload, AnalyzeRequest):
        rows = payload.window
    else:
        rows = payload
        if len(rows) < DEFAULT_WINDOW_SIZE:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Window must contain at least {DEFAULT_WINDOW_SIZE} rows, got {len(rows)}.",
            )
        required = set(SENSOR_COLS)
        for idx, row in enumerate(rows):
            missing = required.difference(row.keys())
            if missing:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=f"Row {idx} missing required sensor columns (e.g. {sorted(missing)[:5]}).",
                )

    window_df = pd.DataFrame(rows, columns=SENSOR_COLS, dtype=np.float32)
    analysis = _run_full_analysis(window_df=window_df, predictor=predictor)
    return AnalyzeResponse(**analysis)
