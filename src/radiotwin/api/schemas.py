from __future__ import annotations

from pydantic import BaseModel, Field

from radiotwin.features.geometry import LATITUDE_RANGE, LONGITUDE_RANGE


class PredictRequest(BaseModel):
    cell_key: str = Field(description="Cell identifier as returned by /cells, e.g. 'LTE:159756'.")
    latitude: float = Field(ge=LATITUDE_RANGE[0], le=LATITUDE_RANGE[1])
    longitude: float = Field(ge=LONGITUDE_RANGE[0], le=LONGITUDE_RANGE[1])


class PredictResponse(BaseModel):
    cell_key: str
    rat: str
    operator: str
    band: str
    beam_index: int
    frequency_mhz: float
    distance_m: float
    bearing_deg: float
    sector_offset_deg: float
    line_of_sight: bool
    blocked_fraction: float
    max_obstruction_m: float
    rsrp_dbm: float
    interval_lower_dbm: float
    interval_upper_dbm: float
    model: str


class RadioMapRequest(BaseModel):
    cell_key: str
    radius_m: float = Field(default=800.0, gt=0, le=5000)
    spacing_m: float = Field(default=25.0, ge=10, le=200)


class RadioMapPoint(BaseModel):
    latitude: float
    longitude: float
    beam_index: int
    distance_m: float
    rsrp_dbm: float
    interval_lower_dbm: float
    interval_upper_dbm: float


class RadioMapResponse(BaseModel):
    cell_key: str
    model: str
    radius_m: float
    spacing_m: float
    points: list[RadioMapPoint]


class CellSummary(BaseModel):
    cell_key: str
    rat: str
    operator: str
    band: str
    frequency_mhz: float
    latitude: float
    longitude: float
    height_m: float
    azimuth_deg: float
    beams: list[int]
    samples: int
    median_rsrp_dbm: float
    max_measured_distance_m: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    dataset_samples: int | None = None
    serving_model: str | None = None
    detail: str | None = None


class ModelResponse(BaseModel):
    serving_model: str
    validation_mae_db: float | None = None
    test_metrics: dict[str, float | dict[str, float | int | str]] | None = None
    interval_coverage: float | None = None
    supported_rats: list[str]
    features: list[str]
    dataset: dict[str, object]
