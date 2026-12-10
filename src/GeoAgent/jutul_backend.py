"""Small Python boundary for reusable JutulDarcy simulation operations."""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_SATURATION_NAMES = {
    "JutulDarcy.AqueousPhase()": "SWAT",
    "JutulDarcy.LiquidPhase()": "SOIL",
    "JutulDarcy.VaporPhase()": "SGAS",
}


@dataclass(frozen=True)
class JutulRun:
    case: Any
    result: Any


@dataclass(frozen=True)
class ScheduleSnapshot:
    start_date: datetime
    end_date: datetime
    continued_controls: tuple[str, ...]
    shut_wells: tuple[str, ...]


def load_case(data_file: str | Path) -> Any:
    source = Path(data_file).resolve(strict=True)
    if not source.is_file():
        raise ValueError("Reservoir deck path must identify a file")
    return _jutuldarcy().setup_case_from_data_file(str(source))


def simulate_case(case: Any) -> JutulRun:
    result = _jutuldarcy().simulate_reservoir(case)
    return JutulRun(case=case, result=result)


def inspect_schedule(case: Any) -> ScheduleSnapshot:
    """Read schedule dates and final well controls without running simulation."""
    start_date = case.input_data["RUNSPEC"]["START"]
    if not isinstance(start_date, datetime):
        raise TypeError("Jutul case has no valid schedule start date")
    duration_seconds = sum(float(value) for value in case.dt)
    if not math.isfinite(duration_seconds) or duration_seconds < 0:
        raise ValueError("Jutul case has an invalid schedule duration")

    jl = _jutuldarcy().jl
    final_force = jl.last(case.forces)
    inspect_controls = jl.seval(
        """
        (model, force) -> begin
            active = String[]
            shut = String[]
            controls = force[:Facility].control
            for well in JutulDarcy.well_symbols(model)
                name = string(well)
                if !haskey(controls, well) || controls[well] isa JutulDarcy.DisabledControl
                    push!(shut, name)
                else
                    target = sprint(show, controls[well].target)
                    push!(active, string(name, ": ", target))
                end
            end
            return (sort(active), sort(shut))
        end
        """
    )
    active, shut = inspect_controls(case.model, final_force)
    return ScheduleSnapshot(
        start_date=start_date,
        end_date=start_date + timedelta(seconds=duration_seconds),
        continued_controls=tuple(str(value) for value in active),
        shut_wells=tuple(str(value) for value in shut),
    )


def continue_final_controls(
    history: JutulRun,
    report_step_seconds: Sequence[float],
    *,
    shut_wells: Sequence[str] = (),
    injector_rates_sm3_per_day: Mapping[str, float] | None = None,
    producer_bhp_bar: Mapping[str, float] | None = None,
) -> JutulRun:
    """Continue from the final state, optionally changing simple well controls."""
    steps = _validated_steps(report_step_seconds)
    shut = _validated_well_names(shut_wells)
    injector_rates = _validated_targets(
        injector_rates_sm3_per_day,
        label="Injector rate",
        scale=1.0 / 86400.0,
    )
    producer_bhp = _validated_targets(
        producer_bhp_bar,
        label="Producer BHP",
        scale=1.0e5,
    )
    changed_wells = [*shut, *injector_rates, *producer_bhp]
    if len(set(changed_wells)) != len(changed_wells):
        raise ValueError("A well cannot have more than one forecast control change")

    jd = _jutuldarcy()
    jl = jd.jl

    final_state = jl.last(history.result.result.states)
    state0 = jl.Jutul.setup_state(history.case.model, final_state)
    last_force = jl.last(history.case.forces)

    make_dt = jl.seval("(values...) -> Float64[values...]")
    copy_force = jl.seval("(force, n) -> [deepcopy(force) for _ in 1:n]")
    forces = copy_force(last_force, len(steps))
    if changed_wells:
        make_strings = jl.seval("(values...) -> String[values...]")
        apply_changes = jl.seval(
            """
            # Apply forecast control changes to copied future forces only.
            (model, forces, shut, rate_names, rates, bhp_names, bhps) -> begin
                wells = Dict(string(w) => w for w in JutulDarcy.well_symbols(model))
                resolve(name) = haskey(wells, name) ? wells[name] : error("Unknown well: $name")
                for force in forces
                    facility = force[:Facility]
                    for name in shut
                        well = resolve(name)
                        facility.control[well] = JutulDarcy.DisabledControl()
                        facility.limits[well] = nothing
                    end
                    for (name, rate) in zip(rate_names, rates)
                        well = resolve(name)
                        control = facility.control[well]
                        control isa JutulDarcy.InjectorControl ||
                            error("Well $name is not an active injector")
                        control_module = parentmodule(typeof(control))
                        updated = control_module.replace_target(
                            control, JutulDarcy.TotalRateTarget(rate))
                        facility.control[well] = updated
                        facility.limits[well] = control_module.default_limits(updated)
                    end
                    for (name, bhp) in zip(bhp_names, bhps)
                        well = resolve(name)
                        control = facility.control[well]
                        control isa JutulDarcy.ProducerControl ||
                            error("Well $name is not an active producer")
                        control_module = parentmodule(typeof(control))
                        updated = control_module.replace_target(
                            control, JutulDarcy.BottomHolePressureTarget(bhp))
                        facility.control[well] = updated
                        facility.limits[well] = control_module.default_limits(updated)
                    end
                end
                return forces
            end
            """
        )
        forces = apply_changes(
            history.case.model,
            forces,
            make_strings(*shut),
            make_strings(*injector_rates),
            make_dt(*injector_rates.values()),
            make_strings(*producer_bhp),
            make_dt(*producer_bhp.values()),
        )
    continuation = jd.setup_jutul_case(
        state0,
        history.case.model,
        make_dt(*steps),
        forces,
        history.case.parameters,
    )
    return simulate_case(continuation)


def convert_run(run: JutulRun, *, units: str = "metric") -> dict[str, Any]:
    converted = _jutuldarcy().convert_to_pydict(
        run.result,
        case=run.case,
        units=units,
    )
    if not isinstance(converted, Mapping):
        raise TypeError("JutulDarcy returned an invalid converted result")
    converted = dict(converted)
    if units == "metric":
        _correct_metric_totals(converted)
    return converted


def build_field_states(
    run: JutulRun,
    converted: Mapping[str, Any],
    *,
    start_date: datetime,
) -> dict[str, Any]:
    """Build the validated GeoView field-state layout for one Jutul run."""
    states = converted["STATES"]
    days = converted["DAYS"]
    if len(states) != len(days):
        raise ValueError("Jutul states and report dates are not aligned")

    phases = run.case.model.models.Reservoir.system.phases
    try:
        saturation_names = tuple(_SATURATION_NAMES[str(phase)] for phase in phases)
    except KeyError as exc:
        raise ValueError(f"Unsupported reservoir phase: {exc.args[0]}") from exc

    jl = _jutuldarcy().jl
    reservoir_state0 = run.case.state0[jl.Symbol("Reservoir")]
    pressure0 = np.asarray(reservoir_state0[jl.Symbol("Pressure")], dtype=float).reshape(1, -1)
    saturations0 = np.asarray(reservoir_state0[jl.Symbol("Saturations")], dtype=float).reshape(
        1, len(saturation_names), -1
    )
    pressure = np.vstack(
        [pressure0, np.asarray([state["Pressure"] for state in states], dtype=float)]
    )
    saturations = np.concatenate(
        [
            saturations0,
            np.asarray([state["Saturations"] for state in states], dtype=float),
        ],
        axis=0,
    )
    dates = [
        start_date,
        *[start_date + timedelta(days=float(value)) for value in days],
    ]

    wells = converted["WELLS"]
    wellnames = [str(name) for name in wells]
    well_frames = [_well_frame(name, wells[name], dates) for name in wellnames]
    return {
        "pressure": pressure,
        "saturations": {
            name: saturations[:, index, :] for index, name in enumerate(saturation_names)
        },
        "welldata": (pd.concat(well_frames, ignore_index=True) if well_frames else pd.DataFrame()),
        "wellnames": wellnames,
        "dates": dates,
    }


def final_well_totals(
    converted: Mapping[str, Any],
    metrics: Sequence[str],
) -> dict[str, float]:
    wells = converted["WELLS"]
    totals = {metric: 0.0 for metric in metrics}
    for series in wells.values():
        for metric in metrics:
            values = np.asarray(series.get(metric, ()), dtype=float).reshape(-1)
            if values.size:
                totals[metric] += float(values[-1])
    return totals


def build_well_result_summary(
    converted: Mapping[str, Any],
) -> dict[str, dict[str, float | None]]:
    days = np.asarray(converted.get("DAYS", ()), dtype=float).reshape(-1)
    if not days.size or not math.isfinite(days[-1]) or days[-1] <= 0:
        raise ValueError("Forecast result has no valid duration")

    wells = converted.get("WELLS")
    if not isinstance(wells, Mapping):
        raise ValueError("Forecast result has no well data")

    duration_days = float(days[-1])
    result: dict[str, dict[str, float | None]] = {}
    for raw_name, raw_values in sorted(wells.items(), key=lambda item: str(item[0])):
        if not isinstance(raw_values, Mapping):
            raise ValueError(f"Forecast result is invalid for well {raw_name}")

        oil_total = _final_finite_value(raw_values, "WOPT")
        water_total = _final_finite_value(raw_values, "WWPT")
        water_injection_total = _final_finite_value(raw_values, "WWIT")
        oil_rate = _final_finite_value(raw_values, "WOPR")
        water_rate = _final_finite_value(raw_values, "WWPR")
        water_injection_rate = _final_finite_value(raw_values, "WWIR")

        result[str(raw_name)] = {
            "cumulative_oil_production_sm3": oil_total,
            "cumulative_water_production_sm3": water_total,
            "cumulative_water_injection_sm3": water_injection_total,
            "average_oil_rate_sm3_per_day": _average_rate(oil_total, duration_days),
            "average_water_rate_sm3_per_day": _average_rate(water_total, duration_days),
            "average_water_injection_rate_sm3_per_day": _average_rate(
                water_injection_total, duration_days
            ),
            "final_oil_rate_sm3_per_day": oil_rate,
            "final_water_rate_sm3_per_day": water_rate,
            "final_water_injection_rate_sm3_per_day": water_injection_rate,
            "cumulative_water_cut": _fraction(water_total, oil_total),
            "final_water_cut": _fraction(water_rate, oil_rate),
            "final_bhp_bar": _final_finite_value(raw_values, "WBHP"),
        }
    return result


def _well_frame(
    well_name: str,
    rates: Mapping[str, Any],
    dates: Sequence[datetime],
) -> pd.DataFrame:
    frame = pd.DataFrame(rates)
    if len(frame) + 1 != len(dates):
        raise ValueError(f"Jutul well data is not aligned for {well_name}")
    frame.insert(0, "DATE", dates[1:])
    initial = {column: 0.0 for column in frame.columns}
    initial["DATE"] = dates[0]
    frame = pd.concat([pd.DataFrame([initial]), frame], ignore_index=True)
    frame.insert(0, "WELL", well_name)
    return frame


def _final_finite_value(
    values: Mapping[str, Any],
    metric: str,
) -> float | None:
    series = np.asarray(values.get(metric, ()), dtype=float).reshape(-1)
    if not series.size or not math.isfinite(series[-1]):
        return None
    return float(series[-1])


def _average_rate(total: float | None, duration_days: float) -> float | None:
    return None if total is None else total / duration_days


def _fraction(
    water: float | None,
    oil: float | None,
) -> float | None:
    if water is None or oil is None:
        return None
    liquid = oil + water
    return None if liquid <= 0 else water / liquid


def _correct_metric_totals(converted: Mapping[str, Any]) -> None:
    """Integrate metric per-day rates over DAYS for cumulative summary curves."""
    days = converted.get("DAYS")
    if days is None:
        return
    report_days = np.asarray(days, dtype=float).reshape(-1)
    durations = np.diff(np.concatenate(([0.0], report_days)))
    pairs = {
        "WOPT": "WOPR",
        "WWPT": "WWPR",
        "WGPT": "WGPR",
        "WOIT": "WOIR",
        "WWIT": "WWIR",
        "WGIT": "WGIR",
        "FOPT": "FOPR",
        "FWPT": "FWPR",
        "FGPT": "FGPR",
        "FOIT": "FOIR",
        "FWIT": "FWIR",
        "FGIT": "FGIR",
    }
    groups = [converted.get("FIELD", {}), *converted.get("WELLS", {}).values()]
    for values in groups:
        for total_name, rate_name in pairs.items():
            if rate_name not in values:
                continue
            rates = np.asarray(values[rate_name], dtype=float).reshape(-1)
            if rates.size != durations.size:
                raise ValueError(f"Jutul rate is not aligned for {rate_name}")
            values[total_name] = np.cumsum(rates * durations)


def _validated_steps(values: Sequence[float]) -> tuple[float, ...]:
    try:
        steps = tuple(float(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise ValueError("Report steps must be numeric seconds") from exc
    if not steps or any(not math.isfinite(value) or value <= 0 for value in steps):
        raise ValueError("Report steps must contain positive finite seconds")
    return steps


def _validated_well_names(values: Sequence[str]) -> tuple[str, ...]:
    names = tuple(value.strip() for value in values if isinstance(value, str))
    if len(names) != len(values) or any(not name for name in names):
        raise ValueError("Well names must be non-empty strings")
    if len(set(names)) != len(names):
        raise ValueError("Well names must be unique")
    return names


def _validated_targets(
    values: Mapping[str, float] | None,
    *,
    label: str,
    scale: float,
) -> dict[str, float]:
    result: dict[str, float] = {}
    for raw_name, raw_value in (values or {}).items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("Well names must be non-empty strings")
        if isinstance(raw_value, bool):
            raise ValueError(f"{label} must be a positive finite number")
        try:
            value = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} must be a positive finite number") from exc
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{label} must be a positive finite number")
        result[raw_name.strip()] = value * scale
    return result


def _jutuldarcy() -> Any:
    return importlib.import_module("jutuldarcy")
