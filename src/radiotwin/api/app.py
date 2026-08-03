"""HTTP interface to the trained coverage model."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException

from radiotwin import __version__
from radiotwin.api.schemas import (
    CellSummary,
    HealthResponse,
    ModelResponse,
    PredictRequest,
    PredictResponse,
    RadioMapPoint,
    RadioMapRequest,
    RadioMapResponse,
)
from radiotwin.config import load_config
from radiotwin.serving.predictor import Predictor
from radiotwin.serving.radio_map import CellCatalog, predict_point, radio_map, raster_paths

LOGGER = logging.getLogger(__name__)
ARTIFACT_ERROR = "Model artifacts are unavailable. Run the documented pipeline and retry."

app = FastAPI(
    title="RadioTwin Vienna",
    description="LTE and 5G NR signal-strength prediction for Vienna.",
    version=__version__,
)


@lru_cache(maxsize=1)
def _state() -> dict[str, Any]:
    config = load_config()
    predictor = Predictor.load(config.paths.models, config.paths.processed, config.paths.reports)
    return {
        "config": config,
        "predictor": predictor,
        "catalog": CellCatalog.from_processed(config.paths.processed),
        "rasters": raster_paths(config),
    }


def _loaded() -> dict[str, Any]:
    try:
        return _state()
    except Exception as error:
        LOGGER.exception("Model artifact loading failed")
        raise HTTPException(status_code=503, detail=ARTIFACT_ERROR) from error


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        state = _state()
    except Exception:
        LOGGER.exception("Model health check failed")
        return HealthResponse(
            status="degraded",
            model_loaded=False,
            device="unknown",
            detail=ARTIFACT_ERROR,
        )
    predictor = state["predictor"]
    return HealthResponse(
        status="ok",
        model_loaded=True,
        device=predictor.device.type,
        dataset_samples=predictor.metadata.get("samples"),
        serving_model=predictor.serving_model,
    )


@app.get("/model", response_model=ModelResponse)
def model() -> ModelResponse:
    state = _loaded()
    predictor = state["predictor"]
    registry = predictor.registry
    return ModelResponse(
        serving_model=predictor.serving_model,
        validation_mae_db=registry.get("validation_mae"),
        test_metrics=registry.get("test_metrics"),
        interval_coverage=registry.get("conformal", {}).get("coverage"),
        supported_rats=sorted(predictor.metadata.get("rat_counts", {})),
        features=[
            *predictor.preprocessor.continuous_features,
            *predictor.preprocessor.categorical_features,
        ],
        dataset=registry.get("dataset", {}),
    )


@app.get("/cells", response_model=list[CellSummary])
def cells(
    rat: str | None = None,
    operator: str | None = None,
    band: str | None = None,
    limit: int = 100,
) -> list[CellSummary]:
    state = _loaded()
    catalog: CellCatalog = state["catalog"]
    listing = catalog.listing()
    for column, value in (("rat", rat), ("operator", operator), ("band", band)):
        if value:
            listing = listing.loc[listing[column].eq(value)]
    listing = listing.sort_values("samples", ascending=False).head(max(1, min(limit, 1000)))
    return [
        CellSummary(
            cell_key=str(row["cell_key"]),
            rat=str(row["rat"]),
            operator=str(row["operator"]),
            band=str(row["band"]),
            frequency_mhz=float(row["frequency_khz"]) / 1000.0,
            latitude=float(row["tx_latitude"]),
            longitude=float(row["tx_longitude"]),
            height_m=float(row["tx_height_m"]),
            azimuth_deg=float(row["azimuth_deg"]),
            beams=catalog.beams.get(str(row["cell_key"]), []),
            samples=int(row["samples"]),
            median_rsrp_dbm=float(row["median_rsrp_dbm"]),
            max_measured_distance_m=float(row["max_distance_m"]),
        )
        for _, row in listing.iterrows()
    ]


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    state = _loaded()
    try:
        result = predict_point(
            state["predictor"],
            state["catalog"],
            state["rasters"],
            request.cell_key,
            request.longitude,
            request.latitude,
            state["config"].data.profile_points,
            state["config"].data.min_distance_m,
            state["config"].data.max_distance_m,
        )
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return PredictResponse(**result)


@app.post("/radio-map", response_model=RadioMapResponse)
def radio_map_endpoint(request: RadioMapRequest) -> RadioMapResponse:
    state = _loaded()
    limits = state["config"].radio_map
    estimated = (2 * request.radius_m / request.spacing_m + 1) ** 2 * 0.79
    if estimated > limits.max_points:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Requested grid is about {int(estimated):,} points, above the "
                f"{limits.max_points:,} limit. Increase spacing_m or reduce radius_m."
            ),
        )
    try:
        grid = radio_map(
            state["predictor"],
            state["catalog"],
            state["rasters"],
            request.cell_key,
            request.radius_m,
            request.spacing_m,
            state["config"].data.profile_points,
            state["config"].data.min_distance_m,
            state["config"].data.max_distance_m,
        )
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return RadioMapResponse(
        cell_key=request.cell_key,
        model=state["predictor"].serving_model,
        radius_m=request.radius_m,
        spacing_m=request.spacing_m,
        points=[
            RadioMapPoint(
                latitude=float(row["latitude"]),
                longitude=float(row["longitude"]),
                beam_index=int(row["beam_index"]),
                distance_m=float(row["distance_m"]),
                rsrp_dbm=float(row["rsrp_dbm"]),
                interval_lower_dbm=float(row["interval_lower_dbm"]),
                interval_upper_dbm=float(row["interval_upper_dbm"]),
            )
            for row in grid.to_dict("records")
        ],
    )
