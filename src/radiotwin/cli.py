from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer

from radiotwin.config import CONFIG_ENV_VAR, DEFAULT_CONFIG_PATH

app = typer.Typer(
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    help="Predict LTE and 5G NR signal strength across Vienna from public drive-test data.",
)

Config = Annotated[Path, typer.Option("--config", "-c", help="Path to a YAML configuration.")]


@app.command()
def download(
    config: Config = DEFAULT_CONFIG_PATH,
    record: Annotated[str, typer.Option(help="Zenodo record id to override the pinned one.")] = "",
) -> None:
    """Download, verify and extract the Vienna drive-test dataset."""
    from radiotwin.config import load_config
    from radiotwin.data.download import fetch_dataset

    fetch_dataset(load_config(config), record or None)


@app.command()
def prepare(config: Config = DEFAULT_CONFIG_PATH) -> None:
    """Join measurements to cells, build features, and split by location."""
    from radiotwin.data.prepare import run_prepare

    run_prepare(config)


@app.command()
def train(config: Config = DEFAULT_CONFIG_PATH) -> None:
    """Fit the baselines, the gradient-boosted model, and LinkProfileNet."""
    from radiotwin.train import run_training

    run_training(config)


@app.command()
def evaluate(config: Config = DEFAULT_CONFIG_PATH) -> None:
    """Score every model on the held-out test tiles and pick the one to serve."""
    from radiotwin.evaluate import run_evaluation

    run_evaluation(config)


@app.command()
def report(config: Config = DEFAULT_CONFIG_PATH) -> None:
    """Render the figures and the results summary from the evaluation output."""
    from radiotwin.evaluation.report import run_report

    run_report(config)


@app.command()
def coverage(
    config: Config = DEFAULT_CONFIG_PATH,
    spacing: Annotated[float, typer.Option(help="Grid spacing in metres.")] = 35.0,
) -> None:
    """Predict the whole surveyed area once so the explorer can show all of it."""
    from radiotwin.serving.city_coverage import run_coverage

    run_coverage(config, spacing)


@app.command()
def serve(
    config: Config = DEFAULT_CONFIG_PATH,
    host: Annotated[str, typer.Option()] = "127.0.0.1",
    port: Annotated[int, typer.Option()] = 8000,
) -> None:
    """Start the prediction API."""
    import uvicorn

    os.environ[CONFIG_ENV_VAR] = str(config)
    uvicorn.run("radiotwin.api.app:app", host=host, port=port)


@app.command()
def explore(
    config: Config = DEFAULT_CONFIG_PATH,
    port: Annotated[int, typer.Option()] = 8501,
) -> None:
    """Open the interactive coverage explorer in a browser."""
    target = Path(__file__).parent / "demo" / "streamlit_app.py"
    command = [sys.executable, "-m", "streamlit", "run", str(target), "--server.port", str(port)]
    environment = {**os.environ, CONFIG_ENV_VAR: str(config)}
    raise SystemExit(subprocess.call(command, env=environment))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
