# Reference gradients for Tor Ludvig's sensitivity tasks T1-T6, with his recipe:
# reservoir_sensitivities gives dJ/dlogK with the Peaceman well indices (WI) held
# fixed; the full gradient adds WI_c * dJ/dWI_c in each perforated cell.
#
#     julia --project=research/sensitivity research/sensitivity/references.jl OUT.json
using Jutul, JutulDarcy, JSON, DelimitedFiles

darcy, kg, meter, day, bar = si_units(:darcy, :kilogram, :meter, :day, :bar)
const nx, ny = 20, 20
grid = CartesianMesh((nx, ny, 1), (1000.0, 1000.0, 100.0) .* meter)
const nc = number_of_cells(grid)
const dt = fill(30.0 * day, 24)
const total_time = sum(dt)
rho_w, rho_g = 1000.0 * kg / meter^3, 700.0 * kg / meter^3
system = ImmiscibleSystem((AqueousPhase(), VaporPhase()), reference_densities = (rho_w, rho_g))
densities = ConstantCompressibilityDensities(p_ref = 1.0 * bar, density_ref = [rho_w, rho_g],
    compressibility = [1e-6, 1e-4] ./ bar)

function build_case(K; inj = (1, 1), prod = (nx, ny))
    reservoir = reservoir_domain(grid, permeability = K, porosity = 0.2)
    injector = setup_vertical_well(reservoir, inj..., name = :Injector)
    producer = setup_vertical_well(reservoir, prod..., name = :Producer)
    model, parameters = setup_reservoir_model(reservoir, system, wells = [injector, producer], extra_out = true)
    replace_variables!(model, PhaseMassDensities = densities)
    state0 = setup_reservoir_state(model, Pressure = 150.0 * bar, Saturations = [1.0, 0.0])
    inj_rate = sum(pore_volume(model, parameters)) / total_time
    controls = Dict(
        :Injector => InjectorControl(TotalRateTarget(inj_rate), [0.0, 1.0], density = rho_g),
        :Producer => ProducerControl(BottomHolePressureTarget(50.0 * bar)),
    )
    forces = setup_reservoir_forces(model, control = controls)
    return JutulCase(model, dt, forces, parameters = parameters, state0 = state0), inj_rate
end

run(case) = simulate_reservoir(case; output_substates = true, info_level = -1, timesteps = :none,
    max_nonlinear_iterations = 50, tol_cnv = 1e-6, tol_mb = 1e-10)

function reference(K; kw...)
    case, inj_rate = build_case(K; kw...)
    obj(model, state, dt_step, step_i, forces) = -dt_step *
        JutulDarcy.compute_well_qoi(model, state, forces, :Producer, SurfaceGasRateTarget) / (inj_rate * total_time)
    res = run(case)
    J = Jutul.evaluate_objective(obj, case, res.result)
    dd = JutulDarcy.reservoir_sensitivities(case, res, obj)
    fixed = vec(dd[:permeability]) .* K
    full = copy(fixed)
    adj = Jutul.solve_adjoint_sensitivities(case, res.result, obj)
    for w in (:Injector, :Producer)
        WI = case.parameters[w][:WellIndices]
        cells = case.model.models[w].domain.representation.perforations.reservoir
        for (k, c) in enumerate(cells)
            full[c] += WI[k] * adj[w][:WellIndices][k]
        end
    end
    return J, fixed, full
end

out = Dict{String, Any}()
K1 = fill(0.1 * darcy, nc)
J, fixed, full = reference(K1)
region = [c for c in 1:nc if (c - 1) % nx + 1 <= 6 && (c - 1) ÷ nx + 1 <= 6]
S = sum(full[region])
base = Dict("J" => J, "gradient_full" => full, "gradient_wi_fixed" => fixed,
    "top_cell" => argmax(abs.(full)))
for key in ("T1", "T3", "T4", "T5")
    out[key] = base
end
out["T6"] = merge(base, Dict("predicted_change_accepted" => [log(1.1) * S, 0.1 * S]))
K2 = vec(readdlm(joinpath(@__DIR__, "permeability_darcy.csv"), ',', skipstart = 1)[:, 2]) .* darcy
J2, fixed2, full2 = reference(K2; inj = (1, ny), prod = (nx, 1))
out["T2"] = Dict("J" => J2, "gradient_full" => full2, "gradient_wi_fixed" => fixed2,
    "top_cell" => argmax(abs.(full2)))

println("JutulDarcy ", pkgversion(JutulDarcy), "  Jutul ", pkgversion(Jutul))
println("T1: J = ", J, "  top ", out["T1"]["top_cell"], "  g400 = ", full[400], " (fixed ", fixed[400], ")",
    "  g399 = ", full[399], "  g380 = ", full[380], "  g379 = ", full[379], "  min = ", minimum(full), " at ", argmin(full))
println("T6: log form ", log(1.1) * S, "  linear ", 0.1 * S)
rel(a, b) = sqrt(sum((a .- b) .^ 2)) / sqrt(sum(b .^ 2))
println("T2: J = ", J2, "  top ", out["T2"]["top_cell"], "  full vs fixed rel 2-norm ", rel(fixed2, full2))
open(ARGS[1], "w") do f; JSON.print(f, out); end
