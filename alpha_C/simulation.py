import numpy as np
from amuse.units import units, constants
from amuse.ext.orbital_elements import get_orbital_elements_from_binary
from amuse.lab import Particles
from amuse.units.quantities import is_quantity
from alpha_C.physics import thermal_relaxation, photoevaporation_step, temperature_from_internal_energy, disk_radius_au
from alpha_C.setup_model import build_simulation, pull_state, push_gas, hill_radius, accretion_step, BODY_ATTRIBUTES


def weighted_quantile(x, weights, q):
    if len(x) == 0 or np.sum(weights) == 0:
        return np.full(len(q), np.nan)

    order = np.argsort(x)
    x = x[order]
    weights = weights[order]
    cdf = np.cumsum(weights) / np.sum(weights)

    return np.interp(q, cdf, x)

def get_orbital_elements(body1, body2):
    binary = Particles()
    binary.add_particle(body1)
    binary.add_particle(body2)
    elements = get_orbital_elements_from_binary(binary, G=constants.G)
    a = elements[2].value_in(units.au)
    e = elements[3]
    if is_quantity(e):                    # from amuse.units.quantities import is_quantity
        e = e.value_in(units.none)
    return a, e

def compute_record(sim):
    gas = sim["gas"]
    A = sim["dm_bodies"][0]
    P = sim["dm_bodies"][1]
    B = sim["grav_body"][0]
    ledger = sim["ledger"]

    m_gas = gas.mass.value_in(units.MSun)
    dr = gas.position - A.position
    R = disk_radius_au(gas, A)
    r10, r50, r90 = weighted_quantile(R, m_gas, [0.1, 0.5, 0.9])

    dv = gas.velocity - A.velocity
    specific_energy = 0.5 * dv.lengths_squared() - constants.G * A.mass / dr.lengths()
    bound = specific_energy < (0 | specific_energy.unit)
    total_mass = np.sum(m_gas)
    if total_mass > 0:
        bound_fraction = np.sum(m_gas[bound]) / total_mass
        T_mean = np.mean(temperature_from_internal_energy(gas.u, sim["params"]))
    else:
        bound_fraction = np.nan
        T_mean = np.nan

    r_hill = hill_radius(sim)
    n_hill = int(np.sum((gas.position - P.position).lengths() < r_hill))
    a_planet, e_planet = get_orbital_elements(A, P)
    a_binary, e_binary = get_orbital_elements(A, B)

    return {
        "time_yr": sim["bridge"].model_time.value_in(units.yr),
        "planet_mass_mearth": P.mass.value_in(units.MEarth),
        "gas_mass_msun": total_mass,
        "n_gas": len(gas),
        "m_star_accreted_msun": ledger["m_star_accreted_msun"],
        "m_embryo_accreted_msun": ledger["m_embryo_accreted_msun"],
        "m_photoevap_msun": ledger["m_photoevap_msun"],
        "n_star_accreted": ledger["n_star"],
        "n_embryo_accreted": ledger["n_embryo"],
        "r10_au": r10, "r50_au": r50, "r90_au": r90,
        "bound_fraction": bound_fraction,
        "hill_radius_au": r_hill.value_in(units.au),
        "n_hill": n_hill,
        "temperature_mean_K": T_mean,
        "a_planet_au": a_planet, "e_planet": e_planet,
        "a_binary_au": a_binary, "e_binary": e_binary,
    }

def make_snapshot(sim):
    """Face-on surface density map around A instead of every gas position."""
    params = sim["params"]
    gas = sim["gas"]
    A = sim["dm_bodies"][0]
    P = sim["dm_bodies"][1]
    B = sim["grav_body"][0]

    half_width = params["map_half_width"].value_in(units.au)
    n_bins = params["map_bins"]
    relative = (gas.position - A.position).value_in(units.au)
    mass_map, x_edges, y_edges = np.histogram2d(
        relative[:, 0], relative[:, 1], bins=n_bins,
        range=[[-half_width, half_width], [-half_width, half_width]],
        weights=gas.mass.value_in(units.MSun))
    pixel_area = (2.0 * half_width / n_bins) ** 2
    sigma_map = mass_map.T / pixel_area * params["sigma_conversion"]      # g/cm^2, transposed for imshow

    return {
    "time_yr": sim["bridge"].model_time.value_in(units.yr),
    "sigma_map": sigma_map.astype(np.float32),
    "star_A_position": np.zeros(3),
    "star_B_position": (B.position - A.position).value_in(units.au),
    "planet_position": (P.position - A.position).value_in(units.au),
    "planet_mass_mearth": P.mass.value_in(units.MEarth),
}

def save_results(path, history, snapshots):
    data = {}
    for key in history[0]:
        data["h_" + key] = np.array([record[key] for record in history])
    for key in snapshots[0]:
        data["s_" + key] = np.array([snapshot[key] for snapshot in snapshots])
    np.savez_compressed(path, **data)

def run_simulation(params, end_time, diagnostic_interval, snapshot_interval):
    sim = build_simulation(params)
    ledger = sim["ledger"]
    physics_dt = params["physics_timestep"]
    dt_yr = physics_dt.value_in(units.yr)

    n_steps = int(round(end_time.value_in(units.yr) / dt_yr))
    steps_per_diagnostic = int(round(diagnostic_interval.value_in(units.yr) / dt_yr))
    steps_per_snapshot = int(round(snapshot_interval.value_in(units.yr) / dt_yr))

    history = []
    snapshots = []
    pull_state(sim)
    history.append(compute_record(sim))
    snapshots.append(make_snapshot(sim))

    try:
        for step in range(1, n_steps + 1):
            time = step * physics_dt                       # no accumulated rounding error
            sim["bridge"].evolve_model(time)               # Bridge does its own smaller steps

            pull_state(sim)
            thermal_relaxation(sim, physics_dt)
            ledger["m_photoevap_msun"] += photoevaporation_step(sim, physics_dt)
            push_gas(sim)
            acc = accretion_step(sim)
            

            ledger["m_star_accreted_msun"] += acc["dm_star_msun"]
            ledger["m_embryo_accreted_msun"] += acc["dm_embryo_msun"]
            ledger["n_star"] += acc["n_star"]
            ledger["n_embryo"] += acc["n_embryo"]

            if step % steps_per_diagnostic == 0 or step % steps_per_snapshot == 0:
                # the sinks changed A and the planet inside Fi, so refresh those before recording
                sim["channels"]["dm_from_code"].copy_attributes(BODY_ATTRIBUTES)

            if step % steps_per_diagnostic == 0:
                history.append(compute_record(sim))
                h = history[-1]
                print(f"t={h['time_yr']:.2f} yr, gas={h['n_gas']}, "
                      f"embryo={h['planet_mass_mearth']:.5f} Mearth, "
                      f"embryo accreted particles={h['n_embryo_accreted']}, "
                      f"Hill={h['hill_radius_au']:.3e} au", flush=True)

            if step % steps_per_snapshot == 0:
                snapshots.append(make_snapshot(sim))
    finally:
        for code in (sim["hydro"], sim["gravity"]):
            try:
                code.stop()
            except Exception as exc:
                print(f"Error stopping {code.__class__.__name__}: {exc}")

    return sim, history, snapshots