# RQ3 output sizes: the CO2 storage case at coarser and finer resolution. The
# standard size is co2_storage itself (100 x 50). Same physics and schedule;
# only the number of cells, so the size of the output, changes.
# Usage: julia --project=bench bench/datasets/build_scale.jl small|large
include("co2_case.jl")
const SIZES = Dict("small" => (50, 25), "large" => (200, 100))
size_name = only(ARGS)
nx, nz = SIZES[size_name]
t0 = time()
case = co2_case(nx = nx, nz = nz)
println("$size_name ($nx x $nz) simulated in $(round(time() - t0, digits = 1)) s")
case.meta["description"] *= "; grid $nx x 1 x $nz"
save_dataset("co2_scale_$size_name"; case.result, case.model, case.parameters, case.extra, case.meta)
