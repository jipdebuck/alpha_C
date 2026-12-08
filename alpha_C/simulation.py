import numpy as np
from amuse.units import units, constants
from amuse.ext.orbital_elements import get_orbital_elements_from_binary
from amuse.lab import Particles
from amuse.units.quantities import is_quantity
from alpha_C.physics import thermal_relaxation, photoevaporation_step, temperature_from_internal_energy, disk_radius_au, equilibrium_temperature
from alpha_C.setup_model import build_simulation, pull_state, push_gas, hill_radius, accretion_step, remove_lost_gas, BODY_ATTRIBUTES
from scipy.ndimage import gaussian_filter

def weighted_quantile(x, weights, q):
    if len(x) == 0 or np.sum(weights) == 0:
        return np.full(len(q), np.nan)

    order = np.argsort(x)
    x = x[order]
    weights = weights[order]
    cdf = np.cumsum(weights) / np.sum(weights)

    return np.interp(q, cdf, x)

def profile_edges(params):
    half_width = params["map_half_width"].value_in(units.au)
    return np.linspace(0.0, 2.0 * half_width, 51)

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
    params = sim["params"]
    gas = sim["gas"]
    A = sim["dm_bodies"][0]
    P = sim["dm_bodies"][1]
    B = sim["grav_body"][0]
    ledger = sim["ledger"]

    m_gas = gas.mass.value_in(units.MSun)
    total_mass = float(np.sum(m_gas))
    r_hill = hill_radius(sim)

    r10 = r50 = r90 = bound_fraction = heating_median = m_near_embryo = np.nan
    if len(gas) > 0 and total_mass > 0:
        R = disk_radius_au(gas, A)
        r10, r50, r90 = weighted_quantile(R, m_gas, [0.1, 0.5, 0.9])

        dr = gas.position - A.position
        dv = gas.velocity - A.velocity
        specific_energy = 0.5 * dv.lengths_squared() - constants.G * A.mass / dr.lengths()
        bound = specific_energy < (0 | specific_energy.unit)
        bound_fraction = np.sum(m_gas[bound]) / total_mass

        # shock heating: how much hotter than the imposed equilibrium temperature is the gas
        temperature = temperature_from_internal_energy(gas.u, params)
        heating_median = np.median(temperature / equilibrium_temperature(R, params))

        # gas mass in the zone around the embryo (3 Hill radii), a proxy for the local gas reservoir
        near = (gas.position - P.position).lengths() < 3.0 * r_hill
        m_near_embryo = np.sum(m_gas[near])

    a_planet, e_planet = get_orbital_elements(A, P)
    a_binary, e_binary = get_orbital_elements(A, B)

    # closure checks: every one of these should stay at round-off level
    gas_accounted = (total_mass + ledger["m_star_accreted_msun"] + ledger["m_embryo_accreted_msun"]
                     + ledger["m_photoevap_msun"] + ledger["m_B_accreted_msun"] + ledger["m_escaped_msun"])
    closure_gas = ledger["m_gas_initial_msun"] - gas_accounted
    closure_star = A.mass.value_in(units.MSun) - ledger["m_star_initial_msun"] - ledger["m_star_accreted_msun"]
    closure_embryo = P.mass.value_in(units.MSun) - ledger["m_embryo_initial_msun"] - ledger["m_embryo_accreted_msun"]
    closure_B = B.mass.value_in(units.MSun) - ledger["m_B_initial_msun"] - ledger["m_B_accreted_msun"]

    return {
        "time_yr": sim["bridge"].model_time.value_in(units.yr),
        "planet_mass_mearth": P.mass.value_in(units.MEarth),
        "gas_mass_msun": total_mass,
        "n_gas": len(gas),
        "m_star_accreted_msun": ledger["m_star_accreted_msun"],
        "m_embryo_accreted_msun": ledger["m_embryo_accreted_msun"],
        "m_photoevap_msun": ledger["m_photoevap_msun"],
        "m_B_accreted_msun": ledger["m_B_accreted_msun"],
        "m_escaped_msun": ledger["m_escaped_msun"],
        "n_star_accreted": ledger["n_star"],
        "n_embryo_accreted": ledger["n_embryo"],
        "r10_au": r10, "r50_au": r50, "r90_au": r90,
        "bound_fraction": bound_fraction,
        "heating_median": heating_median,
        "m_near_embryo_msun": m_near_embryo,
        "a_planet_au": a_planet, "e_planet": e_planet,
        "a_binary_au": a_binary, "e_binary": e_binary,
        "n_B_accreted": ledger["n_B"],
        "closure_B_msun": closure_B,
        "closure_gas_msun": closure_gas, "closure_star_msun": closure_star, "closure_embryo_msun": closure_embryo,
    }

def choose_overview_gas(sim, rng):
    """Pick a fixed random subset of gas particles to follow in the zoomed-out animation panel."""
    keys = sim["gas"].key
    n_pick = min(sim["params"]["n_overview"], len(keys))
    chosen = rng.choice(keys, n_pick, replace=False)
    sim["overview_keys"] = chosen
    sim["overview_slot"] = {int(key): slot for slot, key in enumerate(chosen)}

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
    weights=gas.mass.value_in(units.MSun)
)

    mass_map = gaussian_filter(mass_map.T, sigma=1.0)

    pixel_area = (2.0 * half_width / n_bins) ** 2
    sigma_map = mass_map / pixel_area * params["sigma_conversion"]
    edges = profile_edges(params)
    R = np.sqrt(relative[:, 0] ** 2 + relative[:, 1] ** 2)
    mass_in_ring, _ = np.histogram(R, bins=edges, weights=gas.mass.value_in(units.MSun))
    ring_area = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    sigma_r = mass_in_ring / ring_area * params["sigma_conversion"]

    overview = np.full((len(sim["overview_keys"]), 3), np.nan)
    present = np.nonzero(np.isin(gas.key, sim["overview_keys"]))[0]
    for index in present:
        overview[sim["overview_slot"][int(gas.key[index])]] = relative[index]

    return {
        "time_yr": sim["bridge"].model_time.value_in(units.yr),
        "sigma_map": sigma_map.astype(np.float32),
        "sigma_r": sigma_r.astype(np.float32),
        "overview": overview.astype(np.float32),
        "star_B_position": (B.position - A.position).value_in(units.au),
        "planet_position": (P.position - A.position).value_in(units.au),
        "planet_mass_mearth": P.mass.value_in(units.MEarth),
    }

def save_results(path, history, snapshots, params):
    data = {}
    for key in history[0]:
        data["h_" + key] = np.array([record[key] for record in history])
    for key in snapshots[0]:
        data["s_" + key] = np.array([snapshot[key] for snapshot in snapshots])
    # run settings, so that analysis scripts can label and compare runs
    data["p_map_half_width_au"] = params["map_half_width"].value_in(units.au)
    data["p_profile_edges_au"] = profile_edges(params)
    data["p_N_disk"] = params["N_disk"]
    data["p_M_embryo_mearth"] = params["M_embryo"].value_in(units.MEarth)
    data["p_a_embryo_au"] = params["a_embryo"].value_in(units.au)
    data["p_M_disk_msun"] = params["M_disk"].value_in(units.MSun)
    data["p_M_B_msun"] = params["M_B"].value_in(units.MSun)
    data["p_photo_boost"] = params["photo_boost"]
    data["p_T_1au"] = params["T_1au"]
    data["p_true_an_deg"] = params["true_an"].value_in(units.deg)
    np.savez_compressed(path, **data)

def run_simulation(params, end_time, diagnostic_interval, snapshot_interval, out_path=None,
                   checkpoint_interval=None):
    sim = build_simulation(params)
    choose_overview_gas(sim, np.random.default_rng(1881))
    ledger = sim["ledger"]
    physics_dt = params["physics_timestep"]
    dt_yr = physics_dt.value_in(units.yr)

    n_steps = int(round(end_time.value_in(units.yr) / dt_yr))
    steps_per_diagnostic = int(round(diagnostic_interval.value_in(units.yr) / dt_yr))
    steps_per_snapshot = int(round(snapshot_interval.value_in(units.yr) / dt_yr))

    if checkpoint_interval is None:
        steps_per_checkpoint = n_steps + 1
    else:
        steps_per_checkpoint = max(1, int(round(checkpoint_interval.value_in(units.yr) / dt_yr)))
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
            ledger["m_B_accreted_msun"] += acc["dm_B_msun"]

            ledger["n_star"] += acc["n_star"]
            ledger["n_embryo"] += acc["n_embryo"]
            ledger["n_B"] += acc["n_B"]

            lost = remove_lost_gas(sim)
            ledger["m_escaped_msun"] += lost["m_escaped_msun"]
            ledger["n_escape"] += lost["n_escaped"]

            if step % steps_per_diagnostic == 0 or step % steps_per_snapshot == 0:
                # the sinks changed A and the planet inside Fi, so refresh those before recording
                sim["channels"]["dm_from_code"].copy_attributes(BODY_ATTRIBUTES)

            if step % steps_per_diagnostic == 0:
                history.append(compute_record(sim))
                h = history[-1]
                print(f"t={sim['bridge'].model_time.value_in(units.yr):.1f} yr, gas={len(sim['gas'])}, "
                      f"embryo={h['planet_mass_mearth']:.4f} Mearth, a_p={h['a_planet_au']:.3f} au, "
                      f"e_p={h['e_planet']:.3f}, sink={acc['hill_au']:.3f} au, "
                      f"closure_gas={h['closure_gas_msun']:.1e}", flush=True)
            
            if out_path is not None and step % steps_per_checkpoint == 0:
                save_results(out_path, history, snapshots, params)

            if step % steps_per_snapshot == 0:
                snapshots.append(make_snapshot(sim))
    finally:
        if out_path is not None:
            save_results(out_path, history, snapshots, params)      # also runs after a crash or Ctrl-C
        for code in (sim["hydro"], sim["gravity"]):
            try:
                code.stop()
            except Exception as exc:
                print(f"Error stopping {code.__class__.__name__}: {exc}")

    return sim, history, snapshots