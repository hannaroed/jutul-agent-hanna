# Oracles for the SPE9 black-oil benchmark (bench/data/spe9_blackoil.jld2).

field_gor(d) = field_rate(d, "grat") ./ field_rate(d, "orat")

const SPE9_ORACLES = Dict{String, Function}(
    "spe9-field-oil-rate-final" => d -> quantity(field_rate(d, "orat")[end] * DAY, "m3/day"),
    "spe9-injector-bhp-final" => d -> quantity(d.wells["INJE1"]["bhp"][end] / BAR, "bar"),

    "spe9-cumulative-gas" => d -> quantity(sum(field_rate(d, "grat") .* step_lengths(d)), "m3"),
    # Trap: the field ratio is total gas over total oil, not a mean of well GORs.
    "spe9-field-gor-final" => d -> quantity(field_gor(d)[end], "1"),
    # Trap: from the initial state, not the first saved step.
    "spe9-pressure-decline" => d -> quantity((initial_average_pressure(d) - final_average_pressure(d)) / BAR, "bar"),

    # Off plateau: producers that can no longer hold their oil-rate target.
    "spe9-producers-on-bhp-final" =>
        d -> quantity(count(w -> d.wells[w]["control"][end] == :bhp, producers(d)), "1"),
    # Solution-gas drive: the field GOR first exceeds twice its value at the first saved step.
    "spe9-gor-doubling-time" => function (d)
        g = field_gor(d)
        quantity(d.report_time_s[findfirst(>(2 * g[1]), g)] / DAY, "day")
    end,
)
