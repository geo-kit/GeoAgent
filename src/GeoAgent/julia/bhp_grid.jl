using Dates
using JSON3
using JutulDarcy
import Jutul

const BAR = 1.0e5
const BHP_TOLERANCE_BAR = 0.1

function complete(result, dt)
    actual = Jutul.report_timesteps(result.result.reports)
    return length(actual) == length(result.result.states) == length(dt) &&
        all(isapprox.(actual, dt; atol = 0.001, rtol = 0.0))
end

function forecast(case, initial_state, final_force, dt, well, producers, pressure_bar)
    forces = [deepcopy(final_force) for _ in dt]
    if !isnothing(pressure_bar)
        for force in forces
            controls = force[:Facility].control
            target = JutulDarcy.BottomHolePressureTarget(pressure_bar * BAR)
            controls[well] = JutulDarcy.replace_target(controls[well], target)
        end
    end
    continuation = Jutul.JutulCase(case.model, dt, forces;
        state0 = deepcopy(initial_state), parameters = case.parameters, input_data = case.input_data)
    result = simulate_reservoir(continuation; output_substates = true, info_level = -1)
    complete(result, dt) || error("Forecast did not reach the end of its schedule")
    step_dt = diff([0.0; result.time])
    isapprox(sum(step_dt), sum(dt); atol = 0.001, rtol = 0.0) || error("Forecast substeps are incomplete")
    oil(name) = sum(max.(-result.wells[name][:orat], 0.0) .* step_dt)
    bhp = result.wells[well][:bhp] ./ BAR
    all(isfinite, bhp) || error("Forecast returned non-finite pressure")
    feasible = isnothing(pressure_bar) ||
        all(p -> isapprox(p, pressure_bar; atol = BHP_TOLERANCE_BAR, rtol = 0.0), bhp)
    field_oil, well_oil = sum(oil, producers), oil(well)
    isfinite(field_oil) && isfinite(well_oil) || error("Forecast returned non-finite oil volumes")
    return (; target_bhp_bar = pressure_bar, field_oil_sm3 = field_oil,
        well_oil_sm3 = well_oil, min_bhp_bar = minimum(bhp), max_bhp_bar = maximum(bhp), feasible)
end

function refine_pressures(pressures, candidates, metric)
    any(c -> c.feasible, candidates) || return ()
    best = argmax([c.feasible ? getproperty(c, metric) : -Inf for c in candidates])
    low, middle, high = pressures
    if best == 2
        return (low + (middle - low) / 2, middle + (high - middle) / 2)
    end
    a, b = best == 1 ? (low, middle) : (middle, high)
    return (a + (b - a) / 3, b - (b - a) / 3)
end

function evaluate_grid(deck, well, months, lower_bar, upper_bar, method, objective)
    if !(1 <= months <= 120 && 0 < lower_bar < upper_bar && isfinite(upper_bar * BAR))
        return (; error = "The horizon or BHP bounds are invalid.")
    end
    if !(method in ("bhp_grid", "bhp_refine") && objective in ("field_cumulative_oil", "well_cumulative_oil"))
        return (; error = "The BHP method or objective is unsupported.")
    end
    case = setup_case_from_data_file(deck)
    final_force = case.forces isa Vector ? case.forces[end] : case.forces
    facility = final_force[:Facility]
    producers = sort!([w for (w, control) in facility.control if control isa JutulDarcy.ProducerControl])
    well in producers || return (; error = "The selected well is not an active producer in the deck.")
    limits = facility.limits[well]
    floor = isnothing(limits) ? nothing : get(limits, :bhp, nothing)
    if !isnothing(floor) && lower_bar * BAR < floor - 1.0e-6
        return (; error = "The lower pressure target is below the producer minimum BHP of $(round(floor / BAR; digits = 2)) bar set in the deck.")
    end
    start = DateTime(case.input_data["RUNSPEC"]["START"]) + Second(round(Int, sum(case.dt)))
    boundaries = [start + Month(i) for i in 0:months]
    dt = [Dates.value(Millisecond(b - a)) / 1000.0 for (a, b) in zip(boundaries[1:end-1], boundaries[2:end])]
    history = simulate_reservoir(case; info_level = -1)
    complete(history, case.dt) || error("History did not reach the end of its schedule")
    initial_state = Jutul.setup_state(case.model, history.result.states[end])
    evaluate(pressure) = forecast(case, initial_state, final_force, dt, well, producers, pressure)
    baseline = evaluate(nothing)
    pressures = (lower_bar, lower_bar + (upper_bar - lower_bar) / 2, upper_bar)
    candidates = [evaluate(p) for p in pressures]
    if method == "bhp_refine"
        metric = objective == "field_cumulative_oil" ? :field_oil_sm3 : :well_oil_sm3
        for pressure in unique(refine_pressures(pressures, candidates, metric))
            pressure in pressures || push!(candidates, evaluate(pressure))
        end
    end
    return (; forecast_start = string(first(boundaries)), forecast_end = string(last(boundaries)),
        baseline, candidates)
end

deck, well, months, lower_bar, upper_bar, method, objective = ARGS
result = evaluate_grid(deck, Symbol(well), parse(Int, months), parse(Float64, lower_bar), parse(Float64, upper_bar), method, objective)
println("BHP_GRID_RESULT ", JSON3.write(result))
