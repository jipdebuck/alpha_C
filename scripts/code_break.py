"""Which mass / internal energy values make Fi's get_state_sph fail?
Sets ONE gas particle to a test value (the way push_gas does), then reads the whole gas set back,
then evolves a little and reads again. Fresh Fi for every case. Takes about a minute.
Run:  python fi_value_probe.py"""
import numpy as np
from amuse.units import units, constants, nbody_system
from amuse.community.fi.interface import Fi
from amuse.lab import Particles

N = 2000
M_star = 1.0788 | units.MSun
normal_mass = 1e-3 / N                         # Msun


def build():
    rng = np.random.default_rng(0)
    converter = nbody_system.nbody_to_si(M_star, 23.299 | units.au)
    radius = rng.uniform(1.5, 3.0, N) | units.au
    phi = rng.uniform(0.0, 2.0 * np.pi, N)
    speed = (constants.G * M_star / radius).sqrt()
    gas = Particles(N)
    gas.x = radius * np.cos(phi)
    gas.y = radius * np.sin(phi)
    gas.z = rng.normal(0.0, 0.05, N) | units.au
    gas.vx = -speed * np.sin(phi)
    gas.vy = speed * np.cos(phi)
    gas.vz = 0.0 | units.kms
    gas.mass = normal_mass | units.MSun
    gas.u = 1.8e6 | units.m**2 / units.s**2
    star = Particles(1)
    star.mass = M_star
    star.position = [0, 0, 0] | units.au
    star.velocity = [0, 0, 0] | units.kms
    hydro = Fi(converter)
    p = hydro.parameters
    p.use_hydro_flag = True
    p.gamma = 1.4
    p.isothermal_flag = False
    p.integrate_entropy_flag = False
    p.eps_is_h_flag = False
    p.epsilon_squared = (0.01 | units.au) ** 2
    p.timestep = 0.01 | units.yr
    hydro.gas_particles.add_particles(gas)
    hydro.dm_particles.add_particles(star)
    return hydro


cases = [("mass", v) for v in (normal_mass, 1e-9, 1e-20, 1e-38, 1e-45, 1e-60, 1e-100, 1e-200, 1e-300, 0.0, -1e-12)]
cases += [("u", v) for v in (1.8e6, 1e-30, 0.0, -1.0, float("inf"), float("nan"))]

for kind, value in cases:
    hydro = build()
    stage = "set"
    try:
        particle = hydro.gas_particles[0]
        if kind == "mass":
            particle.mass = value | units.MSun
        else:
            particle.u = value | units.m**2 / units.s**2
        hydro.gas_particles.copy()
        stage = "after set (copy ok), evolving"
        hydro.evolve_model(0.01 | units.yr)
        stage = "after evolve, copy"
        hydro.gas_particles.copy()
        result = "ok"
    except Exception as error:
        result = f"FAILS at '{stage}': {str(error)[:90]}"
    print(f"{kind:<5} = {value:<10.3g} -> {result}", flush=True)
    hydro.stop()