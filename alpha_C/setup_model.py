from amuse.units import units, constants, nbody_system
from amuse.ext.orbital_elements import generate_binaries
from amuse.lab import Particles
from amuse.ext.protodisk import ProtoPlanetaryDisk
from amuse.community.huayno.interface import Huayno
from amuse.community.fi.interface import Fi
from amuse.couple.bridge import Bridge
from amuse.ext.sink import new_sink_particles
import numpy as np
from alpha_C.physics import disk_radius_au, equilibrium_temperature, internal_energy_from_temperature, make_photoevaporation_model


def simulation_parameters():
    params = {}
    params["M_A"] = 1.0788 | units.MSun
    params["M_B"] = 0.9092 | units.MSun
    params["binary_a"] = 23.299 | units.au
    params["binary_e"] = 0.51947
    params["true_an"] = 180 | units.deg
    params["M_embryo"] = 0.1 | units.MEarth
    params["a_embryo"] = 2.0 | units.au
    params["R_disk_in"] = 1.5 | units.au
    params["R_disk_out"] = 3.0 | units.au
    params["M_disk"] = 0.001 | units.MSun
    params["N_disk"] = 100000
    params["q_initial"] = 40
    params["R_A_sink"] = 1.0 | units.au
    params["R_B_sink"] = 1.0 | units.au
    params["R_escape"] = 100 | units.au
    params["grav_softening"] = 0.01 | units.au
    params["fi_timestep"] = 0.005 | units.yr
    params["bridge_timestep"] = 0.005 | units.yr
    params["pic_coeffs"] = (-0.6344, 6.3587, -26.1445, 56.4477, -67.7403, 43.9212, -13.2316)
    params["T_1au"] = 280.0                      # K
    params["beta_cool"] = 10.0
    params["physics_timestep"] = 0.05 | units.yr
    params["n_overview"] = 10000 # gas particles tracked for the animation
    params["photo_boost"] = 1.0                  # 1 = rate as published
    params["photo_floor_fraction"] = 0.1
    params["photo_n_bins"] = 120
    params["map_half_width"] = 5.0 | units.au
    params["map_bins"] = 200
    params["sigma_conversion"] = (1.0 | units.MSun / units.au**2).value_in(units.g / units.cm**2)
    params["mu"] = 2.34
    params["gamma"] = 1.4
    params["seed"] = 1
    return params

def make_converter(params):
    mass_scale = params["M_A"]
    length_scale = params["binary_a"]
    return nbody_system.nbody_to_si(mass_scale, length_scale)

def make_stars_and_planet(params):
    m_A = params["M_A"]
    m_B = params["M_B"]
    primaries, secondaries = generate_binaries(m_A, m_B, params["binary_a"], params["binary_e"], true_anomaly=params["true_an"], G=constants.G)
    star_A = primaries[0]
    temp_stars, planets = generate_binaries(m_A, params["M_embryo"], params["a_embryo"], 0, G=constants.G)
    planet = planets[0]
    planet.position = planet.position - temp_stars[0].position + star_A.position
    planet.velocity = planet.velocity - temp_stars[0].velocity + star_A.velocity

    all_bodies = Particles()
    all_bodies.add_particle(star_A)
    all_bodies.add_particle(planet)
    all_bodies.add_particle(secondaries[0])
    all_bodies.move_to_center()
    all_bodies[0].name = "Alpha_Cen_A"
    all_bodies[1].name = "Alpha_Cen_Ab"
    all_bodies[2].name = "Alpha_Cen_B"

    dm_bodies = Particles() # for SPH code DM particles
    grav_body = Particles() # for gravity code

    dm_bodies.add_particle(all_bodies[0])
    dm_bodies.add_particle(all_bodies[1])

    grav_body.add_particle(all_bodies[2])
    return dm_bodies, grav_body

def make_gas_disk(params, star_A, converter):
    # ProtoPlanetaryDisk wants radii in units of the converter's length scale
    length_scale = params["binary_a"]
    r_min = params["R_disk_in"] / length_scale
    r_max = params["R_disk_out"] / length_scale
    disk_mass = params["M_disk"]

    disk = ProtoPlanetaryDisk(params["N_disk"], convert_nbody=converter, Rmin=r_min, Rmax=r_max, q_out=params["q_initial"], 
                              discfraction=disk_mass / params["M_A"]).result
    disk.move_to_center()
    disk.position += star_A.position
    disk.velocity += star_A.velocity
    disk.mass = disk_mass / params["N_disk"]

    R_au = disk_radius_au(disk, star_A)
    disk.u = internal_energy_from_temperature(equilibrium_temperature(R_au, params), params)
    return disk

def check_disk_thickness(gas, star, params):
    R_au = disk_radius_au(gas, star)
    z_au = (gas.z - star.z).value_in(units.au)
    ring = (R_au > 1.8) & (R_au < 2.2)
    if np.sum(ring) < 10:
        return None
    sigma_z = np.std(z_au[ring])
    temperature = equilibrium_temperature(2.0, params)
    cs_squared = constants.kB * (temperature | units.K) / (params["mu"] * constants.proton_mass)
    omega_squared = constants.G * star.mass / (2.0 | units.au) ** 3
    h_hydrostatic = np.sqrt((cs_squared / omega_squared).value_in(units.au**2))
    ratio = sigma_z / h_hydrostatic
    print(f"disk thickness at 2 au: sigma_z={sigma_z:.4f} au, cs/Omega={h_hydrostatic:.4f} au, ratio={ratio:.2f}. "
          f"If far from 1, try q_initial ~ {params['q_initial'] / ratio:.0f}", flush=True)
    return ratio

def remove_photoevaporated(sim):
    keys = sim.pop("photo_remove_keys", None)
    if keys is None or len(keys) == 0:
        return 0.0
    gas = sim["gas"]
    remaining = gas[np.isin(gas.key, keys)].mass.sum().value_in(units.MSun)
    fi_gas = sim["hydro"].gas_particles
    fi_gas.remove_particles(fi_gas[np.isin(fi_gas.key, keys)])
    remove_from_local_gas(sim, keys)
    return remaining

def make_gravity(converter, bodies):
    gravity = Huayno(converter)
    gravity.particles.add_particles(bodies)
    return gravity

def make_hydro(converter, gas, bodies, params):
    hydro = Fi(converter)
    p = hydro.parameters
    p.use_hydro_flag = True
    p.gamma = params["gamma"]                           # keep equal to physics.GAMMA
    p.isothermal_flag = False               # u evolves (shocks, cooling operator)
    p.integrate_entropy_flag = False        # we set u directly in the cooling operator
    p.eps_is_h_flag = False
    p.epsilon_squared = params["grav_softening"] ** 2
    p.timestep = params["fi_timestep"]
    hydro.gas_particles.add_particles(gas)
    hydro.dm_particles.add_particles(bodies) # add star A and embryo to Fi gravitational particle set
    return hydro

def make_bridge(gravity, hydro, params):
    bridge = Bridge(use_threading=False)
    bridge.add_system(gravity, (hydro,))
    bridge.add_system(hydro, (gravity,))
    bridge.timestep = params["bridge_timestep"]
    return bridge

GAS_ATTRIBUTES = ["mass", "x", "y", "z", "vx", "vy", "vz", "u"]
BODY_ATTRIBUTES = ["mass", "x", "y", "z", "vx", "vy", "vz"]

def make_gas_channels(sim):
    sim["channels"]["gas_from_code"] = sim["hydro"].gas_particles.new_channel_to(sim["gas"])
    sim["channels"]["gas_to_code"] = sim["gas"].new_channel_to(sim["hydro"].gas_particles)

def make_channels(sim):
    make_gas_channels(sim)
    sim["channels"]["dm_from_code"] = sim["hydro"].dm_particles.new_channel_to(sim["dm_bodies"])
    sim["channels"]["bodies_from_gravity"] = sim["gravity"].particles.new_channel_to(sim["grav_body"])

def pull_state(sim):
    """Copy only the attributes we need from the codes into the local sets."""
    sim["channels"]["gas_from_code"].copy_attributes(GAS_ATTRIBUTES)
    sim["channels"]["dm_from_code"].copy_attributes(BODY_ATTRIBUTES)
    sim["channels"]["bodies_from_gravity"].copy_attributes(BODY_ATTRIBUTES)

def push_gas(sim):
    """Send the quantities changed by cooling and photoevaporation back to Fi."""
    sim["channels"]["gas_to_code"].copy_attributes(["u", "mass"])

def build_simulation(params):
    np.random.seed(params["seed"])
    converter = make_converter(params)
    dm_bodies, grav_body = make_stars_and_planet(params)
    gas = make_gas_disk(params, dm_bodies[0], converter)
    gravity = make_gravity(converter, grav_body)
    hydro = make_hydro(converter, gas, dm_bodies, params)
    bridge = make_bridge(gravity, hydro, params)
    ledger = {
    "m_gas_initial_msun": gas.mass.sum().value_in(units.MSun),
    "m_star_initial_msun": dm_bodies[0].mass.value_in(units.MSun),
    "m_embryo_initial_msun": dm_bodies[1].mass.value_in(units.MSun),
    "m_B_initial_msun": grav_body[0].mass.value_in(units.MSun),
    "m_star_accreted_msun": 0.0,
    "m_embryo_accreted_msun": 0.0,
    "m_B_accreted_msun": 0.0,
    "m_photoevap_msun": 0.0,
    "m_escaped_msun": 0.0,
    "n_star": 0,
    "n_embryo": 0,
    "n_B": 0,
    "n_escape": 0
}
    sim = {"params": params, "converter": converter, "dm_bodies": dm_bodies,
           "grav_body": grav_body, "gas": gas, "gravity": gravity, "hydro": hydro,
           "bridge": bridge, "channels": {}, "ledger": ledger}
    sim["photo_model"] = make_photoevaporation_model(params, dm_bodies[0].mass)
    make_channels(sim)
    make_sinks(sim)
    return sim

def make_sinks(sim):
    star_sink = new_sink_particles(sim["hydro"].dm_particles[0:1].as_set(), sink_radius=sim["params"]["R_A_sink"])
    embryo_sink = new_sink_particles(sim["hydro"].dm_particles[1:2].as_set(), sink_radius=0.001 | units.au) # sink radius will be updated to Hill
    star_B_sink = new_sink_particles(sim["gravity"].particles[0:1].as_set(), sink_radius=sim["params"]["R_B_sink"])
    sim["star_sink"] = star_sink
    sim["embryo_sink"] = embryo_sink
    sim["star_B_sink"] = star_B_sink

def hill_radius(sim):
    star = sim["dm_bodies"][0]
    planet = sim["dm_bodies"][1]
    separation = (planet.position - star.position).length()
    mass_ratio = planet.mass / (3 * star.mass)
    return separation * mass_ratio ** (1.0 / 3.0)

def remove_from_local_gas(sim, keys):
    gas = sim["gas"]
    gas.remove_particles(gas[np.isin(gas.key, keys)])
    make_gas_channels(sim)



def accretion_step(sim):
    """Accrete gas onto star A, the embryo and star B."""
    gas = sim["hydro"].gas_particles
    try:
        accreted_star = sim["star_sink"].accrete(gas)
    except Exception:
        print(
        f"ERROR during star A accretion at "
        f"t={sim['bridge'].model_time.value_in(units.yr):.2f} yr",
        flush=True)
        raise
    sim["channels"]["dm_from_code"].copy_attributes(BODY_ATTRIBUTES)
    r_hill = hill_radius(sim)
    sim["embryo_sink"][0].sink_radius = r_hill
    try:
        accreted_embryo = sim["embryo_sink"].accrete(gas)
    except Exception:
        print(
            f"ERROR during embryo accretion at "
            f"t={sim['bridge'].model_time.value_in(units.yr):.2f} yr",
            flush=True)
        raise
    try:
        accreted_star_B = sim["star_B_sink"].accrete(gas)
    except Exception:
        print(f"ERROR during star B accretion at "
                f"t={sim['bridge'].model_time.value_in(units.yr):.2f} yr",
                flush=True)
        raise
    sim["channels"]["dm_from_code"].copy_attributes(BODY_ATTRIBUTES)
    sim["channels"]["bodies_from_gravity"].copy_attributes(BODY_ATTRIBUTES)

    dm_star = accreted_star.total_mass().value_in(units.MSun) if len(accreted_star) else 0.0
    dm_embryo = accreted_embryo.total_mass().value_in(units.MSun) if len(accreted_embryo) else 0.0
    dm_B = accreted_star_B.total_mass().value_in(units.MSun) if len(accreted_star_B) else 0.0

    accreted = [accreted_star, accreted_embryo, accreted_star_B]
    accreted = [particles for particles in accreted if len(particles) > 0]

    if accreted:
        keys = np.concatenate([particles.key for particles in accreted])
        remove_from_local_gas(sim, keys)

    return {
        "dm_star_msun": dm_star,
        "dm_embryo_msun": dm_embryo,
        "dm_B_msun": dm_B,
        "n_star": len(accreted_star),
        "n_embryo": len(accreted_embryo),
        "n_B": len(accreted_star_B),
        "hill_au": r_hill.value_in(units.au)
    }

def remove_lost_gas(sim):
    params = sim["params"]
    gas = sim["gas"]
    result = {"m_escaped_msun": 0.0, "n_escaped": 0}
    if len(gas) == 0:
        return result
    star_A = sim["dm_bodies"][0]
    far_away = (gas.position - star_A.position).lengths() > params["R_escape"]
    if np.any(far_away):
        escaped = gas[far_away]
        result["m_escaped_msun"] = escaped.mass.sum().value_in(units.MSun)
        result["n_escaped"] = len(escaped)
        keys = escaped.key.copy()
        hydro_gas = sim["hydro"].gas_particles
        escaped_in_code = hydro_gas[np.isin(hydro_gas.key, keys)]
        hydro_gas.remove_particles(escaped_in_code)
        remove_from_local_gas(sim, keys)
    return result
