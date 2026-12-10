using Dates
using JSON3
using JutulDarcy
import Jutul

const BAR = 1.0e5
const DAY = 86_400.0
const BHP_TOLERANCE_BAR = 0.1
const RATE_TOLERANCE_SM3_PER_DAY = 0.01
const GRADIENT_TOLERANCE = 1.0e-5
const GROUP_GRADIENT_TOLERANCE = 1.0e-6
const GROUP_TARGET_TOLERANCE_SM3_PER_DAY = 1.0e-5
const NORMALIZED_BOUND_TOLERANCE = 1.0e-12

struct ForecastBudgetReached <: Exception end

function simulate_checked(case; output_substates = true)
    result = simulate_reservoir(case; output_substates, info_level = -1)
    actual = Jutul.report_timesteps(result.result.reports)
    length(actual) == length(case.dt) == length(result.result.states) &&
        all(isapprox.(actual, case.dt; atol = 0.001, rtol = 0.0)) ||
        error("Simulation did not complete the requested schedule")
    return result
end

function tracks_targets(simulation, specs, targets)
    _, _, periods = Jutul.expand_to_ministeps(simulation.result)
    return all(enumerate(specs)) do (index, spec)
        well_output = simulation.wells[spec.well]
        actual = well_output[spec.quantity] ./ spec.to_si
        atol = spec.quantity == :bhp ? BHP_TOLERANCE_BAR : RATE_TOLERANCE_SM3_PER_DAY
        rtol = spec.quantity == :bhp ? 0.0 : 1.0e-4
        minimum_bhp = get(spec, :minimum_bhp, nothing)
        length(actual) == length(periods) && all(
            isapprox.(actual, targets[index, periods]; atol, rtol)
        ) && (isnothing(minimum_bhp) || all(p -> p >= minimum_bhp - BHP_TOLERANCE_BAR * BAR, well_output[:bhp]))
    end
end

function injection_group_constraints(specs, group_wells, limit, months)
    indices = findall(s -> s.well in group_wells, specs)
    spans = [specs[i].upper - specs[i].lower for i in indices]
    headroom = max(limit - sum(specs[i].lower for i in indices), 0.0)
    A = zeros(months, length(specs) * months)
    for month in 1:months
        A[month, (month - 1) * length(specs) .+ indices] = spans
    end
    return (; indices, spans, headroom, linear = (; A, b = fill(headroom, months)))
end

function group_initial_step(x, gradient, linear)
    # Reuse the solver's constraint projection, which is internal to Jutul's LBFGS module.
    constraints = Jutul.LBFGS.get_constraints(x; lin_ineq = linear)
    direction, _, _, step = Jutul.LBFGS.get_search_direction(x, -gradient, 1.0, 1.0, constraints)
    return !isempty(direction) && isfinite(step) && step > 0 ? step : NaN
end

function peak_group_injection(simulation, group_wells)
    return DAY * maximum(sum(simulation.wells[well][:rate] for well in group_wells))
end

function recommend_case(baseline_feasible, candidate_feasible, improved)
    candidate_feasible && (improved || !baseline_feasible) && return "candidate"
    return baseline_feasible ? "baseline" : "no_feasible_case"
end

function solve_adjoint(deck, problem)
    months = Int(problem.horizon_months)
    max_iterations = Int(problem.max_iterations)
    budget = Int(problem.forecast_evaluations)
    bhp_bounds = get(problem, :bounds_bar, Dict())
    rate_bounds = get(problem, :injection_rate_bounds_sm3_per_day, Dict())
    oil_rate_bounds = get(problem, :production_oil_rate_bounds_sm3_per_day, Dict())
    wells = vcat(collect(keys(bhp_bounds)), collect(keys(rate_bounds)), collect(keys(oil_rate_bounds)))
    if !(1 <= months <= 24 && 1 <= max_iterations <= 25 && 3 <= budget <= 100 &&
            1 <= length(wells) * months <= 96)
        return (; error = "The adjoint problem is outside its supported size or forecast budget.")
    end
    allunique(wells) || return (; error = "Select only one control per well.")
    group = get(problem, :group_injection_limit, nothing)
    group_wells = isnothing(group) ? Symbol[] : Symbol.(group.wells)
    group_limit = isnothing(group) ? nothing : group.max_rate_sm3_per_day
    if !isnothing(group)
        if !(length(group_wells) >= 2 && allunique(group_wells) &&
                all(well -> haskey(rate_bounds, well), group_wells) && isfinite(group_limit) && group_limit > 0)
            return (; error = "The group limit requires unique wells with injection-rate bounds and a positive limit.")
        end
        if sum(first(rate_bounds[well]) for well in group_wells) > group_limit + 1.0e-9
            return (; error = "The sum of the minimum injection rates exceeds the group limit.")
        end
    end
    objective_name = get(problem, :objective, "discounted_npv")
    objective_name in ("discounted_npv", "field_cumulative_oil", "group_cumulative_oil") ||
        return (; error = "The adjoint objective is unsupported.")
    npv = objective_name == "discounted_npv"
    econ = get(problem, :economics, nothing)
    objective_wells = get(problem, :objective_wells, [])
    if npv
        isnothing(econ) && return (; error = "Discounted NPV requires economic inputs.")
        costs = (econ.oil_price, econ.gas_price, econ.produced_water_cost,
            econ.water_injection_cost, econ.gas_injection_cost, econ.discount_rate_percent)
        all(value -> isfinite(value) && value >= 0, costs) ||
            return (; error = "Economic inputs must be finite and non-negative.")
    elseif !isnothing(econ)
        return (; error = "Cumulative oil uses a technical objective without economic inputs.")
    end
    if (objective_name == "group_cumulative_oil") != !isempty(objective_wells)
        return (; error = "Specify objective wells only for the group oil objective.")
    end

    case = setup_case_from_data_file(deck; backend = :csr)
    last_force = case.forces isa Vector ? last(case.forces) : case.forces
    facility = last_force[:Facility]
    producers = sort!([well for (well, control) in facility.control if control isa JutulDarcy.ProducerControl])
    injectors = sort!([well for (well, control) in facility.control if control isa JutulDarcy.InjectorControl])
    phases = JutulDarcy.get_phases(JutulDarcy.reservoir_model(case.model).system)
    if !isempty(oil_rate_bounds) && !(JutulDarcy.LiquidPhase() in phases)
        return (; error = "The deck has no oil phase for production-rate control.")
    end
    oil_producers = producers
    if npv
        for well in injectors, (phase_index, fraction) in facility.control[well].phases
            if phases[phase_index] == JutulDarcy.LiquidPhase() && fraction > 1.0e-12
                return (; error = "Oil injection is outside the supported NPV contract.")
            end
        end
    else
        JutulDarcy.LiquidPhase() in phases && !isempty(producers) ||
            return (; error = "The deck has no active oil production for this objective.")
        if objective_name == "group_cumulative_oil"
            oil_producers = Symbol.(objective_wells)
            allunique(oil_producers) && all(well -> well in producers, oil_producers) ||
                return (; error = "The objective group must contain unique active producers.")
        end
    end

    specs = NamedTuple[]
    for well in sort!(collect(keys(bhp_bounds)))
        lower, upper = bhp_bounds[well]
        if !(0 < lower < upper && isfinite(upper * BAR) && (well in producers || well in injectors))
            return (; error = "Each selected well must be active and have ordered BHP bounds.")
        end
        limits = facility.limits[well]
        limit = isnothing(limits) ? nothing : get(limits, :bhp, nothing)
        if !isnothing(limit) && ((well in producers && lower * BAR < limit - 1.0e-6) ||
                (well in injectors && upper * BAR > limit + 1.0e-6))
            return (; error = "BHP bounds for $well conflict with the deck limit of $(round(limit / BAR; digits = 2)) bar.")
        end
        push!(specs, (; well, lower, upper, quantity = :bhp, to_si = BAR, output = :bhp_bar))
    end
    for (bounds, eligible, quantity, to_si, output) in (
        (rate_bounds, injectors, :rate, 1.0 / DAY, :injection_rate_sm3_per_day),
        (oil_rate_bounds, producers, :orat, -1.0 / DAY, :production_oil_rate_sm3_per_day),
    )
        for well in sort!(collect(keys(bounds)))
            lower, upper = bounds[well]
            if !(0 < lower < upper && isfinite(upper) && well in eligible)
                return (; error = "Rate bounds must be positive and ordered for an eligible active well.")
            end
            limits = facility.limits[well]
            limit = isnothing(limits) ? nothing : get(limits, quantity, nothing)
            if !isnothing(limit) && upper / DAY > abs(limit) + 1.0e-12
                return (; error = "Rate bounds for $well exceed the deck limit of $(round(abs(limit) * DAY; digits = 2)) sm3/day.")
            end
            minimum_bhp = quantity == :orat && !isnothing(limits) ? get(limits, :bhp, nothing) : nothing
            push!(specs, (; well, lower, upper, quantity, to_si, output, minimum_bhp))
        end
    end

    history = simulate_checked(case; output_substates = false)
    last_state = last(history.result.states)
    state0 = Jutul.setup_state(case.model, last_state)
    start = DateTime(case.input_data["RUNSPEC"]["START"]) + Second(round(Int, sum(case.dt)))
    dates = [start + Month(i) for i in 0:months]
    dt = [Dates.value(Millisecond(b - a)) / 1000 for (a, b) in zip(dates[1:end-1], dates[2:end])]
    new_case(forces) = Jutul.JutulCase(case.model, dt, forces;
        state0, parameters = case.parameters, input_data = case.input_data)
    base_forces = [deepcopy(last_force) for _ in dt]
    scale = Ref(1.0)
    function objective(model, state, step, info, force)
        if npv
            return JutulDarcy.npv_objective(model, state, step, info, force;
                timesteps = dt, producers, injectors, oil_price = econ.oil_price,
                gas_price = econ.gas_price, water_price = -econ.produced_water_cost,
                water_cost = econ.water_injection_cost, gas_cost = econ.gas_injection_cost,
                discount_rate = econ.discount_rate_percent / 100, liquid_unit = 1.0,
                gas_unit = 1.0, scale = scale[])
        end
        rate = sum(oil_producers) do well
            flow = JutulDarcy.compute_well_qoi(model, state, force, well, JutulDarcy.SurfaceOilRateTarget)
            max(-flow, zero(flow))
        end
        return step * rate / scale[]
    end
    value(forecast_case, sim) = Float64(Jutul.evaluate_objective(objective, forecast_case, sim.result))
    baseline_case = new_case(base_forces)
    group_peak(sim) = isnothing(group_limit) ? nothing : peak_group_injection(sim, group_wells)
    respects_group(peak) = isnothing(group_limit) || peak <= group_limit + RATE_TOLERANCE_SM3_PER_DAY
    baseline_value, baseline_peak = let sim = simulate_checked(baseline_case)
        value(baseline_case, sim), group_peak(sim)
    end
    baseline_feasible = respects_group(baseline_peak)
    isfinite(baseline_value) || error("Baseline objective is not finite")
    scale[] = max(abs(baseline_value), 1.0)

    n = length(specs)
    initial = [clamp((JutulDarcy.compute_well_qoi(case.model, last_state, last_force, s.well, s.quantity) / s.to_si -
        s.lower) / (s.upper - s.lower), 0.0, 1.0) for s in specs]
    linear = NamedTuple()
    group_binds = false
    if !isnothing(group_limit)
        constrained = injection_group_constraints(specs, group_wells, group_limit, months)
        used = sum(initial[constrained.indices] .* constrained.spans)
        if used > constrained.headroom
            initial[constrained.indices] .*= constrained.headroom / used
        end
        linear = constrained.linear
        group_binds = 0.0 < constrained.headroom < sum(constrained.spans) &&
            used >= constrained.headroom - GROUP_TARGET_TOLERANCE_SM3_PER_DAY
    end
    respects_group_targets(x) = isempty(linear) ||
        all(linear.A * x .<= linear.b .+ GROUP_TARGET_TOLERANCE_SM3_PER_DAY)
    targets(x) = [s.lower + x[(period - 1) * n + index] * (s.upper - s.lower)
        for (index, s) in enumerate(specs), period in 1:months]
    function setup(x, _step_info = missing)
        target_values = targets(x)
        forces = deepcopy(base_forces)
        for period in 1:months, (index, spec) in enumerate(specs)
            well_controls = forces[period][:Facility].control
            target_type = JutulDarcy.well_target_information(spec.quantity).type
            control_target = target_type(target_values[index, period] * spec.to_si)
            well_controls[spec.well] = JutulDarcy.replace_target(well_controls[spec.well], control_target)
        end
        return new_case(forces)
    end

    evaluations = 1
    best_x = nothing
    best_value = -Inf
    function evaluate(x)
        evaluations < budget - 1 || throw(ForecastBudgetReached())
        respects_group_targets(x) || error("Optimizer proposed injection targets outside the group limit")
        evaluations += 1
        forecast_case = setup(x)
        sim = simulate_checked(forecast_case)
        score = value(forecast_case, sim)
        gradient = Jutul.AdjointsDI.solve_adjoint_generic(
            x, setup, sim.result.states, sim.result.reports, objective;
            state0, forces = forecast_case.forces, di_sparse = true,
            single_step_sparsity = false, sparsity_step_type = :all,
        )
        isfinite(score) && all(isfinite, gradient) || error("Non-finite objective or adjoint gradient")
        if score > best_value && all(p -> -NORMALIZED_BOUND_TOLERANCE <= p <= 1.0 + NORMALIZED_BOUND_TOLERANCE, x) &&
                respects_group(group_peak(sim)) && tracks_targets(sim, specs, targets(x))
            bounded = clamp.(x, 0.0, 1.0)
            if respects_group_targets(bounded)
                best_x, best_value = bounded, score
            end
        end
        return score, gradient
    end

    termination = "forecast_budget"
    iterations = nothing
    converged = false
    x0 = repeat(initial, months)
    grad_tol = group_binds ? GROUP_GRADIENT_TOLERANCE : GRADIENT_TOLERANCE
    try
        step_init = NaN
        evaluate_for_solver = evaluate
        if group_binds
            initial_evaluation = evaluate(x0)
            step_init = group_initial_step(x0, initial_evaluation[2], linear)
            evaluate_for_solver = x -> x == x0 ? initial_evaluation : evaluate(x)
        end
        _, _, trace = Jutul.unit_box_bfgs(x0, evaluate_for_solver;
            maximize = true, max_it = max_iterations, grad_tol, step_init,
            obj_change_tol = 1.0e-8, line_searchmax_it = 5, limited_memory = true, lin_ineq = linear, print = 0)
        iterations = length(trace.val) - 1
        converged = trace.pg[end] < grad_tol
        termination = converged ? "projected_gradient" : trace.lsfl[end] < 0 ? "line_search_failed" :
            iterations >= max_iterations ? "iteration_limit" : "objective_stalled"
    catch error
        error isa ForecastBudgetReached || rethrow()
    end

    candidate_value = nothing
    candidate_peak = nothing
    controls = []
    if !isnothing(best_x)
        evaluations += 1
        candidate_case = setup(best_x)
        sim = simulate_checked(candidate_case)
        score = value(candidate_case, sim)
        values = targets(best_x)
        peak = group_peak(sim)
        if isapprox(score, best_value; atol = 1.0e-8, rtol = 1.0e-6) &&
                respects_group(peak) && tracks_targets(sim, specs, values)
            candidate_value = score * scale[]
            candidate_peak = peak
            for period in 1:months, (index, spec) in enumerate(specs)
                target = values[index, period]
                push!(controls, (; well = spec.well, period, date = string(dates[period]), spec.output => target))
            end
        end
    end
    improved = !isnothing(candidate_value) && candidate_value - baseline_value > max(abs(baseline_value) * 1.0e-6, 1.0e-6)
    comparison = npv ? (; baseline_npv = baseline_value, candidate_npv = candidate_value, currency = econ.currency) :
        (; baseline_oil_sm3 = baseline_value, candidate_oil_sm3 = candidate_value)
    group_injection = isnothing(group_limit) ? nothing : (;
        wells = group_wells, max_rate_sm3_per_day = group_limit,
        baseline_peak_sm3_per_day = baseline_peak, candidate_peak_sm3_per_day = candidate_peak)
    candidate_feasible = !isnothing(candidate_value)
    return (; comparison..., baseline_feasible, candidate_feasible, group_injection,
        candidate_improved = improved, recommendation = recommend_case(baseline_feasible, candidate_feasible, improved),
        termination, converged, iterations, forecast_evaluations = evaluations, controls)
end

if abspath(PROGRAM_FILE) == @__FILE__
    println("BHP_ADJOINT_RESULT ", JSON3.write(solve_adjoint(only(ARGS), JSON3.read(stdin))))
end
