# Shared helpers for the multi-well black-oil decks (SPE9, Norne). Rows of
# Saturations / TotalMasses: 1 = water, 2 = oil, 3 = gas. Well rates are surface
# rates in m^3/s, negative for production; a shut well has control :disabled.

producers(d) = sort([w for w in keys(d.wells) if any(d.wells[w]["orat"] .< 0)])
water_injectors(d) = sort([w for w in keys(d.wells) if any(d.wells[w]["wrat"] .> 0)])

"Field production rate of `key` at every saved step, as a positive m^3/s."
field_rate(d, key) = [-sum(min(0.0, d.wells[w][key][i]) for w in keys(d.wells)) for i in eachindex(d.report_time_s)]

pv_average_pressure(d, p) = sum(d.grid["pore_volume"] .* p) / sum(d.grid["pore_volume"])
initial_average_pressure(d) = pv_average_pressure(d, d.extra["initial_state"]["Pressure"])
final_average_pressure(d) = pv_average_pressure(d, d.states["Pressure"][:, end])
