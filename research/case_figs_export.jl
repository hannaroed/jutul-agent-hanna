# Export the arrays the case figures need (research/case_figs.py) to one JSON file.
#
#     julia --project=bench research/case_figs_export.jl OUT.json
using JLD2, JSON, JutulDarcy
out = ARGS[1]
d = JutulDarcy.GeoEnergyIO.parse_data_file(joinpath(JutulDarcy.GeoEnergyIO.test_input_file_path("EGG"), "EGG.DATA"); silent = true)
wells = [Dict("name" => k, "i" => v.head[1], "j" => v.head[2]) for (k, v) in d["SCHEDULE"]["WELSPECS"]]
res = Dict{String,Any}("egg_wells" => wells)
jldopen("bench/data/egg_waterflood.jld2") do h
    g = h["grid"]; s = h["states"]; e = h["extra"]
    res["egg"] = Dict("ijk" => g["cell_ijk"], "perm" => g["permeability"][1, :],
        "sw0" => e["initial_state"]["Saturations"][1, :], "sw_end" => s["Saturations"][1, :, end],
        "t_end_days" => h["report_time_s"][end] / 86400, "newton" => sum(h["solver"]["newton_iterations"]),
        "ministeps" => sum(h["solver"]["ministeps"]), "steps" => length(h["report_time_s"]))
end
jldopen("bench/data/co2_storage.jld2") do h
    g = h["grid"]; s = h["states"]; e = h["extra"]
    t = h["report_time_s"] ./ (365 * 86400)
    iend = findfirst(>=(e["injection_end_time_s"] / (365 * 86400) - 1e-6), t)
    res["co2"] = Dict("ijk" => g["cell_ijk"], "xz" => g["cell_centroids"][[1, 3], :], "perm" => g["permeability"][1, :],
        "region" => e["region"], "sg_inj" => s["Saturations"][2, :, iend], "sg_end" => s["Saturations"][2, :, end],
        "t_inj" => t[iend], "t_end" => t[end], "injector" => e["injector_cells"],
        "newton" => sum(h["solver"]["newton_iterations"]), "ministeps" => sum(h["solver"]["ministeps"]))
end
jldopen("bench/data/norne_field.jld2") do h
    g = h["grid"]
    res["norne"] = Dict("xy" => g["cell_centroids"][1:2, :], "z" => g["cell_centroids"][3, :], "perm" => g["permeability"][1, :],
        "cells" => g["number_of_cells"], "wells" => collect(keys(h["wells"])), "steps" => length(h["report_time_s"]),
        "newton" => sum(h["solver"]["newton_iterations"]))
end
open(out, "w") do f; JSON.print(f, res); end
println("ok")
