import numpy as np
from amuse.units import units, constants, nbody_system
from amuse.ext.orbital_elements import generate_binaries
from amuse.lab import Particles
import matplotlib.pyplot as plt
from amuse.community.huayno.interface import Huayno
from amuse.community.fi.interface import Fi
from amuse.couple.bridge import Bridge
from amuse.datamodel import Particles
from amuse.ext.sink import new_sink_particles

# Generating the binary system 

M_A = 1.0788 | units.Msun
M_B = 0.9092 | units.Msun
a = 23.299 | units.au
e = 0.51947
i = 79.243 | units.deg # how it is viewed from earth, unimportant until placing a disk
long_asc_node = 205.073 | units.deg # defines how orbital plane is rotated along LoS, also unimportant
arg_per = 231.519 | units.deg # defines where periapsis lies in orbital plane, unimportant
true_an = 180 | units.deg # stars start at apastron, i.e. furthest apart
primaries, secondaries = generate_binaries(M_A, M_B, a, e, true_anomaly=true_an, G=constants.G)

alpha_cen_A = primaries[0]
alpha_cen_B = secondaries[0]

alpha_cen_A.name = "Alpha_Centauri_A"
alpha_cen_B.name = "Alpha_Centauri_B"

system = Particles()
system.add_particle(alpha_cen_A)
system.add_particle(alpha_cen_B)
system.move_to_center()


# Candidate planet is a gas giant orbiting Alpha Centauri A. We can start with a fully-formed Saturn mass planet and test orbital stability. 
# After orbital stability is established (hopefully): start with a core of 10-20 Mearth and simulate core accretion of gas to form a gas giant

# First, explore orbital stability of candidate gas giant 

M_embryo = 0.1 | units.Mearth # increased from moon mass 
a_embryo = 2 | units.au
e_embryo = 0

stars, planets = generate_binaries(M_A, M_embryo, a_embryo, e_embryo, G=constants.G)
star = stars[0]
planet = planets[0]
planet.position -= star.position # planet position relative to star 
planet.velocity -= star.velocity # planet velocity relative to star

planet.position += system[0].position # absolute position
planet.velocity += system[0].velocity # absolute velocity 

planet.name = "Alpha_Centauri_Ab"
R_acc = 0.1 | units.au
planet.radius = R_acc

system.add_particle(planet)
system.move_to_center()

from amuse.ext.protodisk import ProtoPlanetaryDisk

Rin = 1.5 | units.au # increased R_in 
Rout = 3 | units.au
M_scale = M_A 
R_scale = a
converter = nbody_system.nbody_to_si(M_scale, R_scale)
Ndisk = 100000

rmin = Rin/R_scale
rmax = Rout/R_scale
Mdisk = 0.001 | units.Msun
system.move_to_center()
star_A = system[system.name == "Alpha_Centauri_A"]
disk = ProtoPlanetaryDisk(
    Ndisk,
    convert_nbody=converter,
    radius_min=rmin,
    radius_max=rmax,
    q_out=10,
    discfraction=Mdisk/M_A
).result
disk.name = "disk"

disk.move_to_center()
print(disk.position.lengths().max().in_(units.au))
disk.position += star_A.position # absolute coordinates of disk 
disk.velocity += star_A.velocity # absolute velocity of disk
masses = Mdisk / float(Ndisk) # mass distributed equally 
disk.mass = masses
rho = 3.0 | (units.g / units.cm**3) # assume density of material
disk.radius = (disk.mass / (4 * rho))**(1./3.) # assign physical radius to each particle using formula
system.add_particles(disk)


# Separate the initial conditions into gas, A + embryo, and B.
gas_initial = system[system.name == "disk"]
alpha_cen_A = system[system.name == "Alpha_Centauri_A"]
alpha_cen_B = system[system.name == "Alpha_Centauri_B"]
embryo_initial = system[system.name == "Alpha_Centauri_Ab"]

bodies = Particles()
bodies.add_particles(alpha_cen_A)
bodies.add_particles(embryo_initial)

assert len(bodies) == 2
assert len(gas_initial) == Ndisk
assert len(alpha_cen_B) == 1

# Record initial particle keys.
key_A = alpha_cen_A[0].key
key_B = alpha_cen_B[0].key
key_P = embryo_initial[0].key

def get_particle(particles, key):
    """Identify a particle by its stable AMUSE key."""
    matches = particles[particles.key == key]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one particle with key {key}, got {len(matches)}")
    return matches[0]

# Check that the gas has a physically motivated internal energy.
if 'u' not in gas_initial.get_attribute_names_defined_in_store():
    raise RuntimeError("Gas particles have no specific internal energy 'u'.")

# SPH gas-particle radii are not physical grain radii
# Fi determines the smoothing lengths
gas_initial.radius = 0 | units.au

# Alpha Centauri B is evolved by Huayno
gravity = Huayno(converter)
gravity.particles.add_particles(alpha_cen_B)

# Alpha Centauri A, the embryo and the gas are evolved by Fi
hydro = Fi(converter, mode="openmp", redirection="none")
hydro.parameters.use_hydro_flag = True
hydro.parameters.timestep = 0.0002 | units.yr
hydro.parameters.gamma = 1 # isothermal eos
hydro.parameters.isothermal_flag = True # keep gas temperature constant
hydro.parameters.integrate_entropy_flag = False # dont evolve gas entropy
hydro.parameters.eps_is_h_flag = False
hydro.parameters.epsilon_squared = (0.002 | units.au)**2

hydro.dm_particles.add_particles(bodies)
hydro.gas_particles.add_particles(gas_initial)

# Create an AMUSE sink overlay for the embryo
embryo_set = hydro.dm_particles[1:2].as_set()

assert len(embryo_set) == 1

sinks = new_sink_particles(embryo_set, sink_radius=0.001 | units.au) # sink radius is placeholder, will be updated before accretion 

# Couple the Fi subsystem to Alpha Centauri B through bridge
bridge = Bridge(use_threading=True)
bridge.add_system(hydro, (gravity,))
bridge.add_system(gravity, (hydro,))
bridge.timestep = 0.002 | units.yr

# helper functions 

def get_local_gas_state():
    """
    Get density, velocity and internal energy density at specified position from SPH code
    """
    embryo = hydro.dm_particles[1]
    rho, rhovx, rhovy, rhovz, rhoe = hydro.get_hydro_state_at_point(embryo.x, embryo.y, embryo.z) # state at position of embryo
    v_gas = [rhovx / rho, rhovy / rho, rhovz / rho]
    v_emb = embryo.velocity
    v_rel = ((v_gas[0] - v_emb[0])**2 + (v_gas[1] - v_emb[1])**2 + (v_gas[2] - v_emb[2])**2)**0.5
    return rho, v_gas, v_rel, rhoe

def update_sink_radius():
    """
    Compute new sink radius corresponding to Hill radius based on updated positions and masses
    """
    star = hydro.dm_particles[0]
    embryo = hydro.dm_particles[1]
    r = (embryo.position - star.position).length()
    r_hill = r * (embryo.mass / (3.0 * star.mass))**(1.0 / 3.0)
    sinks[0].sink_radius = r_hill
    return r_hill

def calculate_accretion_rate(efficiency):
    """
    Hill-sphere accretion prescription:
    Mdot = efficiency * pi * R_hill^2 * rho * v_eff
    where v_eff combines embryo-gas drift and Hill shear.
    """

    star = get_particle(hydro.dm_particles, key_A)
    embryo = get_particle(hydro.dm_particles, key_P)
    rho, v_gas, v_rel, rhoe = get_local_gas_state()
    r_hill = update_sink_radius()
    r = (embryo.position - star.position).length()
    omega = (constants.G * star.mass / r**3).sqrt()
    v_hill = r_hill * omega
    v_eff = (v_rel**2 + v_hill**2).sqrt()
    mdot = efficiency * np.pi * r_hill**2 * rho * v_eff
    return mdot

def accrete_gas(dt, efficiency=0.01, max_fraction=0.01):
    embryo = hydro.dm_particles[1] # retrieve embryo 
    gas = hydro.gas_particles # retrieve gas

    if len(gas) == 0:
        return 0.0 | units.kg

    mdot = calculate_accretion_rate(efficiency) # compute accretion rate based on Hill-area gas flux
    requested_mass = mdot * dt  # mass available for accretion at this timestep
    nearby_gas = sinks.select_too_close(gas)[0] # select gas particles nearby embryo

    if len(nearby_gas) == 0:
        return 0.0 | units.kg

    available_mass = (max_fraction * nearby_gas.mass).sum() # max fraction of gas mass allowed to accrete each timestep
    transferred_mass = min(requested_mass, available_mass) 

    if transferred_mass <= 0 | units.kg:
        return 0.0 | units.kg

    r_acc = sinks[0].sink_radius
    r_i = (nearby_gas.position - embryo.position).lengths()

    weights = nearby_gas.mass * np.exp(-(r_i / r_acc)**2)
    weights /= weights.sum()

    dm = weights * transferred_mass  # amount of mass accreted from each particle   
    old_mass = embryo.mass
    new_mass = old_mass + transferred_mass
    new_momentum = (old_mass * embryo.velocity + (dm.reshape((len(dm), 1)) * nearby_gas.velocity).sum(axis=0)) # p_old + delta_m*delta_v
    embryo.mass = new_mass
    embryo.velocity = new_momentum / new_mass
    nearby_gas.mass -= dm

    return transferred_mass


def disk_metrics():
    A = hydro.dm_particles[0]
    P = hydro.dm_particles[1]
    gas = hydro.gas_particles

    if len(gas) == 0:
        return dict(mdisk=0., r10=np.nan, r50=np.nan, r90=np.nan,
                    near_planet=0, x=np.array([]), y=np.array([]))
    r = (gas.position - A.position).lengths().value_in(units.au)
    order = np.argsort(r)
    mass = gas.mass.value_in(units.Msun)
    cdf = np.cumsum(mass[order]) / mass.sum()
    q = np.interp([0.1, 0.5, 0.9], cdf, r[order])
    dist_planet = (gas.position - P.position).lengths().value_in(units.au)
    return dict(mdisk=float(mass.sum()), r10=q[0], r50=q[1], r90=q[2],
                near_planet=int(np.sum(dist_planet < 0.2)),
                x=(gas.x-A.x).value_in(units.au).copy(),
                y=(gas.y-A.y).value_in(units.au).copy())


# Bound-gas and morphology diagnostics relative to Alpha Centauri A.
# A two-body binding proxy is used here; companion tides and pressure can
# exchange energy, so instantaneous bound fraction is NOT a permanent survival test.
def disk_stability_metrics():
    A = hydro.dm_particles[0]
    B = gravity.particles[0]
    embryo = hydro.dm_particles[1]
    gas = hydro.gas_particles.copy()
    if len(gas) == 0:
        return dict(bound_fraction=np.nan, r90_bound=np.nan, disk_eccentricity=np.nan)
    dr = gas.position - A.position
    dv = gas.velocity - A.velocity
    r = dr.lengths()
    eps = 0.5 * dv.lengths_squared() - constants.G * A.mass / r
    bound = gas[eps < (0 | (units.m**2 / units.s**2))]
    frac = float(bound.total_mass() / gas.total_mass()) if len(bound) else 0.0
    if not len(bound):
        return dict(bound_fraction=float(frac), r90_bound=np.nan, disk_eccentricity=np.nan)
    rb = (bound.position - A.position).lengths().value_in(units.au)
    mb = bound.mass.value_in(units.Msun)
    inds = np.argsort(rb)
    cdf = np.cumsum(mb[inds]) / np.sum(mb)
    r90_bound = float(np.interp(0.9, cdf, rb[inds]))
    # Mass-weighted instantaneous osculating eccentricity (Kepler proxy).
    d = (bound.position - A.position).value_in(units.m)
    v = (bound.velocity - A.velocity).value_in(units.m / units.s)
    mu = (constants.G * A.mass).value_in(units.m**3 / units.s**2)
    h = np.cross(d, v)
    evec = np.cross(v, h) / mu - d / np.linalg.norm(d, axis=1)[:, None]
    eccentricity = float(np.average(np.linalg.norm(evec, axis=1), weights=mb))
    return dict(bound_fraction=float(frac), r90_bound=r90_bound, disk_eccentricity=eccentricity)

# Accretion diagnostics 

def accretion_step(dt, efficiency=0.01, max_fraction=0.01):
    # Update the sink radius and obtain local gas properties.
    hill = update_sink_radius()
    rho, v_gas, v_rel, rhoe = get_local_gas_state()
    # Record the potential donor particles before accretion.
    nearby_gas = sinks.select_too_close(hydro.gas_particles)[0]
    mass_before = np.array([m.value_in(units.kg) for m in nearby_gas.mass])
    dm = accrete_gas(dt, efficiency=efficiency, max_fraction=max_fraction)
    mass_after = np.array([m.value_in(units.kg) for m in nearby_gas.mass])
    dm_particles = mass_before - mass_after
    n_affected = np.count_nonzero(dm_particles > 0.0)
    return dict(
        dm=dm.value_in(units.MEarth),
        n_affected=n_affected,
        hill_au=hill.value_in(units.au),
        kernel_au=np.nan,
        rho_kg_m3=rho.value_in(units.kg / units.m**3)
    )


# One-year pilot.
t_start = bridge.model_time
t_end = t_start + 100 | units.yr
output_dt = 0.02 | units.yr
n_outputs = int(round((t_end - t_start) / output_dt))

history = []
accreted_mass_total = 0.0 | units.MEarth


def save_record(t, acc=None):
    if acc is None:
        acc = dict(
            dm=0.0,
            n_affected=0,
            hill_au=np.nan,
            kernel_au=np.nan,
            rho_kg_m3=np.nan
        )

    m = disk_metrics()

    # Current particle ordering: A at index 0, embryo at index 1.
    embryo = hydro.dm_particles[1]

    history.append(dict(
        t=(t - t_start).value_in(units.yr),
        embryo_mass=embryo.mass.value_in(units.MEarth),
        n_gas=len(hydro.gas_particles),
        n_accreted=acc['n_affected'],
        dm_accreted=acc['dm'],
        hill_au=acc['hill_au'],
        kernel_au=acc['kernel_au'],
        rho_kg_m3=acc['rho_kg_m3'],
        **m,
        **disk_stability_metrics()
    ))



save_record(t_start)

for j in range(1, n_outputs + 1):
    target = t_start + j * output_dt
    bridge.evolve_model(target)
    acc = accretion_step(output_dt, efficiency=0.01, max_fraction=0.01)
    accreted_mass_total += acc['dm'] | units.MEarth
    save_record(target, acc)
    h = history[-1]
    print(
        f"t={h['t']:.3f} yr, "
        f"gas={h['n_gas']}, "
        f"embryo={h['embryo_mass']:.6g} Mearth, "
        f"dm={acc['dm']:.3e} Mearth, "
        f"donors={acc['n_affected']}, "
        f"Hill={acc['hill_au']:.3e} AU, "
        f"rho={acc['rho_kg_m3']:.3e} kg/m^3",
        flush=True
    )

print(
    "Total transferred gas mass:",
    f"{accreted_mass_total.value_in(units.MEarth):.6e} Mearth"
)
