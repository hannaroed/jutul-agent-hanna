# Compute every oracle answer and write bench/answers.json.
# Usage: julia --project=bench bench/oracles/run_oracles.jl
include("common.jl")
include("co2_storage.jl")
include("egg_waterflood.jl")
include("fields.jl")
include("spe9_blackoil.jl")
include("norne_field.jl")
isfile(joinpath(@__DIR__, "co2_ensemble.jl")) && include("co2_ensemble.jl")
using JSON, YAML

const ORACLES = Dict(
    "co2_storage" => CO2_ORACLES,
    "egg_waterflood" => EGG_ORACLES,
    "spe9_blackoil" => SPE9_ORACLES,
    "norne_field" => NORNE_ORACLES,
    (@isdefined(ENSEMBLE_ORACLES) ? ("co2_ensemble" => ENSEMBLE_ORACLES,) : ())...,
)

if abspath(PROGRAM_FILE) == @__FILE__
    answers = Dict{String, Any}()
    for (dataset, oracles) in ORACLES
        d = dataset == "co2_ensemble" ? load_ensemble() : load_dataset(dataset)
        for id in sort(collect(keys(oracles))); oracle = oracles[id]
            answers[id] = merge(oracle(d), Dict("dataset" => dataset))
            println(rpad(id, 44), answers[id])
        end
    end
    open(joinpath(@__DIR__, "..", "answers.json"), "w") do io
        JSON.print(io, answers, 2)
    end
    # RQ3 scale set: each question names the co2_storage oracle it reuses.
    scale = Dict{String, Any}()
    for path in sort(readdir(joinpath(@__DIR__, "..", "questions_scale"); join = true))
        endswith(path, ".yaml") || continue
        doc = YAML.load_file(path)
        d = load_dataset(doc["dataset"])
        for q in doc["questions"]
            scale[q["id"]] = merge(CO2_ORACLES[q["oracle"]](d), Dict("dataset" => doc["dataset"]))
            println(rpad(q["id"], 56), scale[q["id"]])
        end
    end
    open(joinpath(@__DIR__, "..", "answers_scale.json"), "w") do io
        JSON.print(io, scale, 2)
    end
end
