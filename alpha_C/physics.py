import numpy as np
from amuse.units import units, constants

def disk_radius_au(gas, star):
    dx = (gas.x - star.x).value_in(units.au)
    dy = (gas.y - star.y).value_in(units.au)
    return np.sqrt(dx**2 + dy**2)

def equilibrium_temperature(R_au, params):
    return params["T_1au"] * 1.51**0.25 * R_au**(-0.5)            # plain numbers, in K. 1.51 is luminosity

def internal_energy_from_temperature(T_K, params):
    return constants.kB * (T_K | units.K) / ((params["gamma"] - 1.0) * params["mu"] * constants.proton_mass)

def temperature_from_internal_energy(u, params):
    temperature = (params["gamma"] - 1.0) * params["mu"] * constants.proton_mass * u / constants.kB
    return temperature.value_in(units.K)

def thermal_relaxation(sim, dt):
    gas = sim["gas"]
    if len(gas) == 0:
        return
    star = sim["dm_bodies"][0]
    R_au = disk_radius_au(gas, star)
    u_eq = internal_energy_from_temperature(equilibrium_temperature(R_au, sim["params"]), sim["params"])

    omega_squared = constants.G * star.mass / (R_au | units.au)**3
    omega = np.sqrt(omega_squared.value_in(units.s**-2))          # 1/s
    x = dt.value_in(units.s) * omega / sim["params"]["beta_cool"]  # dt / t_cool
    gas.u = u_eq + (gas.u - u_eq) * np.exp(-x)

def picogna_cumulative_fraction(R_au, params):
    x = np.log10(R_au)
    return 10.0 ** np.polyval(params["pic_coeffs"], x)     # highest power first

def make_photoevaporation_model(params, star_mass):
    edges = np.geomspace(0.5, 250.0, params["photo_n_bins"] + 1)
    fraction_per_annulus = np.diff(picogna_cumulative_fraction(edges, params))
    total_rate = params["photo_boost"] * 3.93e-8 * star_mass.value_in(units.MSun)   # MSun/yr
    return {"edges": edges, "rate": total_rate * fraction_per_annulus}

def photoevaporation_step(sim, dt):
    gas = sim["gas"]
    model = sim["photo_model"]
    star = sim["dm_bodies"][0]
    dt_yr = dt.value_in(units.yr)

    R_au = disk_radius_au(gas, star)
    mass = gas.mass.value_in(units.MSun)
    n_bins = len(model["rate"])

    bin_index = np.digitize(R_au, model["edges"]) - 1
    in_range = (bin_index >= 0) & (bin_index < n_bins)
    mass_per_bin = np.bincount(bin_index[in_range], weights=mass[in_range], minlength=n_bins)

    loss_fraction = np.zeros(n_bins)
    for i in range(n_bins):
        if mass_per_bin[i] > 0.0:
            wanted = model["rate"][i] * dt_yr / mass_per_bin[i]
            loss_fraction[i] = min(wanted, 0.1)     # never strip more than 10% of a bin per step

    new_mass = mass.copy()
    new_mass[in_range] *= 1.0 - loss_fraction[bin_index[in_range]]

    params = sim["params"]
    initial_particle_mass = params["M_disk"].value_in(units.MSun) / params["N_disk"]
    mass_floor = max(params.get("photo_floor_fraction", 0.1) * initial_particle_mass, 1e-9)

    gas.mass = new_mass | units.MSun                      # local only, nothing is pushed to Fi yet
    sim["photo_remove_keys"] = gas.key[new_mass < mass_floor].copy()
    return mass.sum() - new_mass.sum()                    # erosion only; the rest is counted at removal