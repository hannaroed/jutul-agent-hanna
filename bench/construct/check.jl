# Checks a model-construction result: julia --project=bench check.jl <task id> <result.jld2>
# Prints one JSON object: {"checks": {name: true/false}, "notes": {...}}.
# Each check tests a property the request fixed, not one particular way of
# building the model, so any correct construction passes.
using JLD2, JSON, Statistics

const KC_C = 100.0 * 0.8^2 / 0.2^3   # mD: Kozeny–Carman constant with phi = 0.2 -> 100 mD
kc(phi) = KC_C .* phi .^ 3 ./ (1 .- phi) .^ 2

lagcorr(x) = cor(vec(x[1:end-1, :, :]), vec(x[2:end, :, :]))

function bhp_ok!(c, n, d; p0 = 200.0)
    t = vec(Float64.(d["time"])); b = Float64.(d["bhp"])
    c["time_spans_schedule"] = isapprox(t[end], n["days"]; rtol = 0.03)
    c["enough_report_steps"] = length(t) >= n["min_steps"]
    c["bhp_one_per_step"] = size(b, 1) == length(t)
    c["bhp_above_initial"] = all(b .> p0 - 1e-6)
    c["bhp_rises"] = all(b[end, :] .> b[1, :])
end

shape_ok(x, s) = size(x)[1:length(s)] == s

function check(id, d)
    c = Dict{String,Bool}(); notes = Dict{String,Any}()
    need = id == "construct-waterflood" ? ("time", "wcut", "bhp") : ("perm", "poro", "time", "bhp")
    c["has_variables"] = all(k -> haskey(d, k), need)
    c["has_variables"] || (notes["keys"] = collect(keys(d)))
    c["has_variables"] || return c, notes
    if id == "construct-waterflood"
        t = vec(Float64.(d["time"])); w = vec(Float64.(d["wcut"]))
        c["time_spans_schedule"] = isapprox(t[end], 1000; rtol = 0.03)
        c["enough_report_steps"] = length(t) >= 40
        c["wcut_one_per_step"] = length(w) == length(t)
        c["no_water_at_start"] = w[1] < 0.05
        c["water_breaks_through"] = w[end] > 0.2 && w[end] <= 1.0
        c["wcut_increases"] = mean(w[end-4:end]) > mean(w[1:5]) + 0.1
        notes["wcut_end"] = w[end]
        b = vec(Float64.(d["bhp"]))
        c["injector_bhp_above_producer"] = all(b .> 150 - 1e-6)
        return c, notes
    end
    k = Float64.(d["perm"]); phi = Float64.(d["poro"])
    s = (20, 20, 5)
    c["grid_20x20x5"] = shape_ok(k, s) && shape_ok(phi, s)
    c["grid_20x20x5"] || return c, notes
    if id == "construct-uniform"
        c["perm_100mD"] = all(isapprox.(k, 100; rtol = 0.01))
        c["poro_0.2"] = all(isapprox.(phi, 0.2; rtol = 0.01))
        bhp_ok!(c, Dict("days" => 365, "min_steps" => 12), d)
    elseif id == "construct-layered"
        kl = [50, 200, 20, 500, 100]; pl = [0.15, 0.25, 0.10, 0.30, 0.20]
        c["layer_perm_top_to_bottom"] = all(all(isapprox.(k[:, :, j], kl[j]; rtol = 0.01)) for j in 1:5)
        c["layer_poro_top_to_bottom"] = all(all(isapprox.(phi[:, :, j], pl[j]; rtol = 0.01)) for j in 1:5)
        bhp_ok!(c, Dict("days" => 365, "min_steps" => 12), d)
    else
        nreal = id == "construct-ensemble" ? 10 : 1
        c["realisations"] = size(k, 4) == nreal && size(phi, 4) == nreal
        c["realisations"] || return c, notes
        gm = [exp(mean(log.(k[:, :, :, r]))) for r in 1:nreal]
        sd = [std(log.(k[:, :, :, r])) for r in 1:nreal]
        lc = [lagcorr(log.(k[:, :, :, r])) for r in 1:nreal]
        notes["geomean_mD"] = gm; notes["std_lnk"] = sd; notes["lag1_corr"] = lc
        c["geomean_near_100mD"] = all(50 .<= gm .<= 200)
        c["std_lnk_near_1"] = all(0.5 .<= sd .<= 1.6)
        c["spatially_correlated"] = all(lc .> 0.5)
        rel = abs.(k .- kc(phi)) ./ k
        c["kozeny_carman"] = all(0 .< phi .< 1) && quantile(vec(rel), 0.95) < 0.05
        bhp_ok!(c, Dict("days" => 365, "min_steps" => 12), d)
        if nreal > 1
            L = [vec(log.(k[:, :, :, r])) for r in 1:nreal]
            c["distinct_realisations"] = maximum(cor(L[i], L[j]) for i in 1:nreal for j in i+1:nreal) < 0.9
            b = Float64.(d["bhp"])
            c["bhp_per_realisation"] = size(b, 2) == nreal
            if c["bhp_per_realisation"]
                near = [mean(log.(k[10, 10, :, r])) for r in 1:nreal]
                rk(x) = invperm(sortperm(x))
                rho = cor(rk(near), rk(b[end, :]))
                notes["spearman_wellperm_bhp"] = rho
                c["lower_perm_higher_bhp"] = rho < -0.5
            end
        end
    end
    return c, notes
end

id, path = ARGS
d = try
    load(path)
catch e
    println(JSON.json(Dict("checks" => Dict("file_readable" => false), "notes" => Dict("error" => sprint(showerror, e)[1:min(end, 300)]))))
    exit()
end
c, notes = try
    check(id, d)
catch e
    Dict("evaluated" => false), Dict("error" => sprint(showerror, e)[1:min(end, 300)])
end
println(JSON.json(Dict("checks" => c, "notes" => notes)))
