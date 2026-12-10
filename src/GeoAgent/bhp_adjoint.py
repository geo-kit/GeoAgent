"""Typed inputs and outputs of monthly adjoint well-control optimization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal, NotRequired, TypedDict

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError

from GeoAgent.bhp_grid import BhpGridError, run_bhp_backend

Price = Annotated[FiniteFloat, Field(ge=0)]
PositiveTarget = Annotated[FiniteFloat, Field(gt=0)]
AdjointObjective = Literal["discounted_npv", "field_cumulative_oil", "group_cumulative_oil"]


class AdjointEconomics(BaseModel):
    """Prices and costs per standard cubic metre and annual discount in percent."""

    model_config = ConfigDict(extra="forbid")

    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")]
    oil_price: Price
    gas_price: Price
    produced_water_cost: Price = Field(
        description="Cost to handle produced water, per standard cubic metre."
    )
    water_injection_cost: Price
    gas_injection_cost: Price
    discount_rate_percent: Price = Field(
        description="Annual discount percentage. For 10% enter 10."
    )


class GroupInjectionLimit(BaseModel):
    """A common daily limit for explicitly selected rate-controlled injectors."""

    model_config = ConfigDict(extra="forbid")

    wells: Annotated[list[str], Field(min_length=2)]
    max_rate_sm3_per_day: PositiveTarget


class GroupInjectionConstraint(TypedDict):
    wells: list[str]
    max_rate_sm3_per_day: float


class AdjointProblem(TypedDict):
    objective: AdjointObjective
    method: Literal["bhp_adjoint"]
    baseline: str
    horizon_months: int
    bounds_bar: NotRequired[dict[str, tuple[float, float]]]
    injection_rate_bounds_sm3_per_day: NotRequired[dict[str, tuple[float, float]]]
    production_oil_rate_bounds_sm3_per_day: NotRequired[dict[str, tuple[float, float]]]
    group_injection_limit: NotRequired[GroupInjectionConstraint]
    economics: NotRequired[dict[str, str | float]]
    objective_wells: NotRequired[list[str]]
    max_iterations: int
    forecast_evaluations: int


class _MonthlyControl(BaseModel):
    model_config = ConfigDict(extra="forbid")

    well: str
    period: Annotated[int, Field(ge=1)]
    date: str


class MonthlyBhp(_MonthlyControl):
    bhp_bar: PositiveTarget


class MonthlyInjectionRate(_MonthlyControl):
    injection_rate_sm3_per_day: PositiveTarget


class MonthlyProductionOilRate(_MonthlyControl):
    production_oil_rate_sm3_per_day: PositiveTarget


class GroupInjectionComparison(GroupInjectionLimit):
    baseline_peak_sm3_per_day: FiniteFloat
    candidate_peak_sm3_per_day: FiniteFloat | None


class _AdjointOutcome(BaseModel):
    baseline_feasible: bool = True
    candidate_feasible: bool
    candidate_improved: bool
    recommendation: Literal["candidate", "baseline", "no_feasible_case"]
    termination: Literal[
        "forecast_budget",
        "projected_gradient",
        "line_search_failed",
        "iteration_limit",
        "objective_stalled",
    ]
    converged: bool
    iterations: Annotated[int, Field(ge=0)] | None
    forecast_evaluations: Annotated[int, Field(ge=2)]
    controls: list[MonthlyBhp | MonthlyInjectionRate | MonthlyProductionOilRate]
    group_injection: GroupInjectionComparison | None = None


class AdjointResult(_AdjointOutcome):
    baseline_npv: FiniteFloat
    candidate_npv: FiniteFloat | None
    currency: str


class AdjointOilResult(_AdjointOutcome):
    baseline_oil_sm3: FiniteFloat
    candidate_oil_sm3: FiniteFloat | None


def run_bhp_adjoint(deck_path: Path, problem: AdjointProblem) -> AdjointResult | AdjointOilResult:
    data = run_bhp_backend(
        "bhp_adjoint.jl",
        "BHP_ADJOINT_RESULT ",
        [str(deck_path)],
        request=json.dumps(problem),
    )
    try:
        result_type = (
            AdjointResult if problem["objective"] == "discounted_npv" else AdjointOilResult
        )
        result = result_type.model_validate(data)
    except ValidationError as exc:
        raise BhpGridError("JutulDarcy returned an invalid adjoint result.") from exc
    if result.forecast_evaluations > problem["forecast_evaluations"]:
        raise BhpGridError("JutulDarcy exceeded the confirmed forecast budget.")
    return result
