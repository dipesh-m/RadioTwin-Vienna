from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class PathsConfig(BaseModel):
    raw: Path = Path("data/raw")
    processed: Path = Path("data/processed")
    models: Path = Path("models")
    reports: Path = Path("reports")


class DataConfig(BaseModel):
    receiver_grid_m: int = Field(default=20, gt=0)
    split_tile_m: int = Field(default=250, gt=0)
    profile_points: int = Field(default=64, gt=1)
    min_distance_m: float = Field(default=5.0, gt=0)
    max_distance_m: float = Field(default=30000.0, gt=0)
    seed: int = 42


class TrainingConfig(BaseModel):
    epochs: int = Field(default=60, gt=0)
    batch_size: int = Field(default=512, gt=0)
    patience: int = Field(default=8, gt=0)
    learning_rate: float = Field(default=1e-3, gt=0)
    hidden_dim: int = Field(default=192, gt=0)
    dropout: float = Field(default=0.15, ge=0, lt=1)
    weight_decay: float = Field(default=1e-4, ge=0)
    workers: int = Field(default=0, ge=0)
    seeds: list[int] = Field(default_factory=lambda: [42, 43, 44])
    xgb_estimators: int = Field(default=1200, gt=0)


class RadioMapConfig(BaseModel):
    max_points: int = Field(default=20000, gt=0)


class ProjectConfig(BaseModel):
    paths: PathsConfig = PathsConfig()
    data: DataConfig = DataConfig()
    training: TrainingConfig = TrainingConfig()
    radio_map: RadioMapConfig = RadioMapConfig()


DEFAULT_CONFIG_PATH = Path("configs/default.yaml")
CONFIG_ENV_VAR = "RADIOTWIN_CONFIG"


def load_config(path: Path | None = None) -> ProjectConfig:
    target = path or Path(os.environ.get(CONFIG_ENV_VAR, DEFAULT_CONFIG_PATH))
    if not target.exists():
        raise FileNotFoundError(f"Configuration file not found: {target}")
    payload = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    return ProjectConfig.model_validate(payload)
