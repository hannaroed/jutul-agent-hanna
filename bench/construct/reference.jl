# Reference constructions, used only to check that every task can be done and
# that check.jl accepts a correct answer: julia --project=bench reference.jl <outdir>
using Jutul, JutulDarcy, JLD2, Random, Statistics

const nx, ny, nz = 20, 20, 5
const KC_C = 100.0 * 0.8^2 / 0.2^3
mesh() = CartesianMesh((nx, ny, nz), (nx * 50.0, ny * 50.0, nz * 4.0))

function single_phase(perm_mD, poro; days = 365, step = 30)
    domain = reservoir_domain(mesh(), permeability = vec(perm_mD) .* 1e-3 .* si_unit(:darcy), porosity = vec(poro))
    inj = setup_vertical_well(domain, 10, 10, name = :Injector)
    sys = SinglePhaseSystem(AqueousPhase(), reference_density = 1000.0)
    model = setup_reservoir_model(domain, sys, wells = [inj], block_backend = false); prm = setup_parameters(model)
    state0 = setup_reservoir_state(model, Pressure = 200si_unit(:bar))
    n = ceil(Int, days / step); dt = fill(days / n * si_unit(:day), n)
    ctrl = InjectorControl(TotalRateTarget(100 / si_unit(:day)), [1.0], density = 1000.0)
    forces = setup_reservoir_forces(model, control = Dict(:Injector => ctrl))
    ws, _ = simulate_reservoir(state0, model, dt, parameters = prm, forces = forces, info_level = -1)
    return cumsum(dt) ./ si_unit(:day), ws[:Injector][:bhp] ./ si_unit(:bar)
end

function gaussian_field(rng; corr = 5.0, sd = 1.0)
    z = randn(rng, nx, ny, nz)
    # Separable Gaussian smoothing, then rescale to the wanted mean and spread.
    w(L) = (r = ceil(Int, 2L); [exp(-(i / L)^2) for i in -r:r])
    function smooth(a, kern, dim)
        r = (length(kern) - 1) ÷ 2; out = similar(a)
        for I in CartesianIndices(a)
            s = 0.0; ws = 0.0
            for (j, kv) in enumerate(kern)
                J = Tuple(I); o = J[dim] + j - r - 1
                1 <= o <= size(a, dim) || continue
                J2 = Base.setindex(J, o, dim); s += kv * a[J2...]; ws += kv
            end
            out[I] = s / ws
        end
        out
    end
    z = smooth(smooth(smooth(z, w(corr), 1), w(corr), 2), w(1.0), 3)
    z = (z .- mean(z)) ./ std(z)
    k = exp.(log(100.0) .+ sd .* z)
    return k
end
# Invert Kozeny–Carman for porosity by bisection.
function poro_from_k(k)
    lo, hi = 1e-4, 0.95
    for _ in 1:80
        m = (lo + hi) / 2
        KC_C * m^3 / (1 - m)^2 > k ? (hi = m) : (lo = m)
    end
    return (lo + hi) / 2
end

out = ARGS[1]; mkpath(out)
k = fill(100.0, nx, ny, nz); p = fill(0.2, nx, ny, nz)
t, b = single_phase(k, p); jldsave(joinpath(out, "construct-uniform.jld2"); perm = k, poro = p, time = t, bhp = b)

kl = [50, 200, 20, 500, 100]; pl = [0.15, 0.25, 0.10, 0.30, 0.20]
k = [Float64(kl[j]) for i in 1:nx, _ in 1:ny, j in 1:nz]; p = [pl[j] for i in 1:nx, _ in 1:ny, j in 1:nz]
t, b = single_phase(k, p); jldsave(joinpath(out, "construct-layered.jld2"); perm = k, poro = p, time = t, bhp = b)

rng = MersenneTwister(1)
k = gaussian_field(rng); p = poro_from_k.(k)
t, b = single_phase(k, p); jldsave(joinpath(out, "construct-gaussian.jld2"); perm = k, poro = p, time = t, bhp = b)

K = zeros(nx, ny, nz, 10); P = similar(K); B = nothing
for r in 1:10
    K[:, :, :, r] = gaussian_field(MersenneTwister(100 + r)); P[:, :, :, r] = poro_from_k.(K[:, :, :, r])
    t, b = single_phase(K[:, :, :, r], P[:, :, :, r]); global B = B === nothing ? b : hcat(B, b)
end
jldsave(joinpath(out, "construct-ensemble.jld2"); perm = K, poro = P, time = t, bhp = B)

# Water flood: oil-filled, injector in column (1,1), producer in (20,20) at 150 bar.
domain = reservoir_domain(mesh(), permeability = 0.1si_unit(:darcy), porosity = 0.2)
inj = setup_vertical_well(domain, 1, 1, name = :Injector); prod = setup_vertical_well(domain, 20, 20, name = :Producer)
sys = ImmiscibleSystem((AqueousPhase(), LiquidPhase()), reference_densities = [1000.0, 850.0])
model = setup_reservoir_model(domain, sys, wells = [inj, prod]); prm = setup_parameters(model)
state0 = setup_reservoir_state(model, Pressure = 200si_unit(:bar), Saturations = [0.0, 1.0])
dt = fill(20si_unit(:day), 50)
ctrl = Dict(:Injector => InjectorControl(TotalRateTarget(5000 / si_unit(:day)), [1.0, 0.0], density = 1000.0),
            :Producer => ProducerControl(BottomHolePressureTarget(150si_unit(:bar))))
forces = setup_reservoir_forces(model, control = ctrl)
ws, _ = simulate_reservoir(state0, model, dt, parameters = prm, forces = forces, info_level = -1)
qw = ws[:Producer][:wrat]; qo = ws[:Producer][:orat]
wc = qw ./ (qw .+ qo)
jldsave(joinpath(out, "construct-waterflood.jld2"); time = cumsum(dt) ./ si_unit(:day), wcut = wc, bhp = ws[:Injector][:bhp] ./ si_unit(:bar))
println("ok")
