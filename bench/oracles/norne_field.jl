# Oracles for the Norne field model (bench/data/norne_field.jld2).

const NORNE_ORACLES = Dict{String, Function}(
    "norne-field-oil-rate-final" => d -> quantity(field_rate(d, "orat")[end] * DAY, "m3/day"),

    "norne-top-oil-producer" =>
        d -> choice(argmax(w -> -sum(min.(0.0, d.wells[w]["orat"]) .* step_lengths(d)), producers(d))),
    "norne-peak-field-oil-rate" => d -> quantity(maximum(field_rate(d, "orat")) * DAY, "m3/day"),
    "norne-water-injected" =>
        d -> quantity(sum(sum(max.(0.0, d.wells[w]["wrat"]) .* step_lengths(d)) for w in water_injectors(d)), "m3"),

    # Trap: field water cut is total water over total liquid; shut wells have no
    # water cut of their own, so a mean of well water cuts is undefined or wrong.
    "norne-field-water-cut-final" => function (d)
        qw, qo = field_rate(d, "wrat")[end], field_rate(d, "orat")[end]
        quantity(100 * qw / (qw + qo), "%")
    end,
    # Pressure support: signed change from the initial state (positive = rose).
    "norne-pressure-change" => d -> quantity((final_average_pressure(d) - initial_average_pressure(d)) / BAR, "bar"),
    "norne-active-wells-final" =>
        d -> quantity(count(w -> d.wells[w]["control"][end] != :disabled, keys(d.wells)), "1"),
)
