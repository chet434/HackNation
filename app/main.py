"""FastAPI application entrypoint with lifespan preloading for AlarmSense."""

from collections import defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd

from app.config import PARQUET_PATH, TARGET_FAULTS
from app.routes import router as api_v1_router
from app.services.predictor import PredictorService
from app.services.tep_loader import load_tep_parquet, split_episodes


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Preload ML artifacts, TreeSHAP explainer, and unseen test episodes at startup."""
    predictor = PredictorService()

    df = load_tep_parquet(path=PARQUET_PATH, target_faults=TARGET_FAULTS)
    _, _, test_df = split_episodes(df, train_ratio=0.70, val_ratio=0.15, seed=42)

    test_episodes_by_fault: dict[int, list[pd.DataFrame]] = defaultdict(list)
    for _, ep_df in test_df.groupby("episode_id", sort=True):
        fault_status = int(ep_df["STATUS"].iloc[0])
        test_episodes_by_fault[fault_status].append(ep_df.reset_index(drop=True))

    app.state.predictor = predictor
    app.state.test_df = test_df
    app.state.test_episodes_by_fault = dict(test_episodes_by_fault)

    yield

    app.state.predictor = None
    app.state.test_df = None
    app.state.test_episodes_by_fault = {}


def create_app() -> FastAPI:
    """Create and configure the AlarmSense FastAPI application."""
    application = FastAPI(
        title="AlarmSense API",
        description=(
            "ISA-18.2 Alarm Flood Consolidation, XGBoost Root-Cause Diagnosis, "
            "and TreeSHAP Explainability API for the Tennessee Eastman Process."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(api_v1_router, prefix="/api/v1")
    return application


app = create_app()
