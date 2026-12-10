"""Run and rank a bounded BHP grid for a single producer."""

from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, FiniteFloat, ValidationError

_RESULT_PREFIX = "BHP_GRID_RESULT "
logger = logging.getLogger(__name__)
_OIL_TOLERANCE_SM3 = 0.001
OilObjective = Literal["field_cumulative_oil", "well_cumulative_oil"]
BhpMethod = Literal["bhp_grid", "bhp_refine"]
FORECAST_EVALUATIONS: dict[BhpMethod, int] = {"bhp_grid": 4, "bhp_refine": 6}


class BhpGridError(RuntimeError):
    """An error safe to present in an optimization conversation."""


class BhpForecast(BaseModel):
    target_bhp_bar: FiniteFloat | None
    field_oil_sm3: FiniteFloat
    well_oil_sm3: FiniteFloat
    min_bhp_bar: FiniteFloat
    max_bhp_bar: FiniteFloat
    feasible: bool


class BhpGridResult(BaseModel):
    forecast_start: str
    forecast_end: str
    baseline: BhpForecast
    candidates: Annotated[list[BhpForecast], Field(min_length=3, max_length=5)]

    def summary(self) -> dict[str, object]:
        recommendations = {}
        for objective, metric in (
            ("field_cumulative_oil", "field_oil_sm3"),
            ("well_cumulative_oil", "well_oil_sm3"),
        ):
            base = getattr(self.baseline, metric)
            best = max(
                (candidate for candidate in self.candidates if candidate.feasible),
                key=lambda candidate: getattr(candidate, metric),
                default=self.baseline,
            )
            gain = getattr(best, metric) - base
            recommendations[objective] = (
                {
                    "case": "candidate",
                    "target_bhp_bar": best.target_bhp_bar,
                    "gain_sm3": gain,
                }
                if gain > _OIL_TOLERANCE_SM3
                else {"case": "baseline", "target_bhp_bar": None, "gain_sm3": 0.0}
            )
        return {**self.model_dump(), "recommendations": recommendations}


def run_bhp_grid(
    deck_path: Path,
    well: str,
    months: int,
    lower_bhp_bar: float,
    upper_bhp_bar: float,
    method: BhpMethod = "bhp_grid",
    objective: OilObjective = "field_cumulative_oil",
) -> BhpGridResult:
    """Simulate history once, then the base and the chosen set of pressures."""
    data = run_bhp_backend(
        "bhp_grid.jl",
        _RESULT_PREFIX,
        [
            str(deck_path),
            well,
            str(months),
            str(lower_bhp_bar),
            str(upper_bhp_bar),
            method,
            objective,
        ],
    )
    try:
        result = BhpGridResult.model_validate(data)
    except ValidationError as exc:
        raise BhpGridError("JutulDarcy returned an invalid BHP result.") from exc
    if len(result.candidates) + 1 > FORECAST_EVALUATIONS[method]:
        raise BhpGridError("JutulDarcy exceeded the confirmed forecast budget.")
    return result


def _geocode_project(package: Path) -> Path | None:
    """GeoCode's Julia project: a source checkout next to GeoAgent, else the
    ``geocode`` package installed in GeoView's Python (``GEOKIT_GEOVIEW_PYTHON``)."""
    candidates = [package.parents[2] / "GeoCode" / "geocode" / "bin"]
    python = os.environ.get("GEOKIT_GEOVIEW_PYTHON", "").strip()
    if python:
        try:
            out = subprocess.run(
                [
                    python,
                    "-c",
                    "import importlib.util as u; "
                    "print(u.find_spec('geocode').submodule_search_locations[0])",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                timeout=60,
            )
            if out.returncode == 0 and out.stdout.strip():
                candidates.append(Path(out.stdout.strip()) / "bin")
        except (OSError, subprocess.TimeoutExpired):
            logger.warning("Could not ask %s where geocode is", python, exc_info=True)
    return next((p for p in candidates if (p / "Project.toml").is_file()), None)


def run_bhp_backend(
    script: str,
    result_prefix: str,
    args: list[str],
    *,
    request: str | None = None,
) -> object:
    """Invoke one allowlisted Julia script and read its structured result."""
    package = Path(__file__).resolve().parent
    project = _geocode_project(package)
    if project is None:
        raise BhpGridError(
            "The GeoCode Julia project was found neither next to GeoAgent "
            "nor in GeoView's Python environment."
        )
    try:
        from juliapkg import executable

        julia = os.environ.get("JULIA") or executable()
    except Exception as exc:
        logger.warning("Could not resolve Julia for %s", script, exc_info=True)
        raise BhpGridError("Julia could not be prepared for the BHP comparison.") from exc
    argv = [
        julia,
        "--startup-file=no",
        "--compiled-modules=existing",
        f"--project={project}",
        str(package / "julia" / script),
        *args,
    ]
    try:
        process = subprocess.run(
            argv,
            input=request,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
        )
    except OSError as exc:
        raise BhpGridError("Julia could not be started.") from exc
    except subprocess.TimeoutExpired as exc:
        raise BhpGridError("The BHP comparison exceeded its time limit.") from exc
    if process.returncode != 0:
        logger.warning("%s failed:\n%s", script, process.stderr[-4000:])
        raise BhpGridError("JutulDarcy could not complete the BHP comparison.")
    payload = next(
        (
            line.removeprefix(result_prefix)
            for line in reversed(process.stdout.splitlines())
            if line.startswith(result_prefix)
        ),
        "",
    )
    try:
        data = json.loads(payload)
        if isinstance(data, dict) and isinstance(data.get("error"), str):
            raise BhpGridError(data["error"])
        return data
    except json.JSONDecodeError as exc:
        raise BhpGridError("JutulDarcy returned an invalid BHP result.") from exc
