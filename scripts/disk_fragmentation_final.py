"""AMUSE binary disk production: irradiated analytical thermal relaxation and two stellar absorbing boundaries (particle-state restart)."""

# Command-line parameters

import argparse, os, time, csv, json
from pathlib import Path

# Simulation parameters can be supplied through the command line.
# The defaults are intended for short test runs, while the Slurm
# script specifies the parameters used in the production simulations.

p = argparse.ArgumentParser(description=__doc__)
for name, typ, default in [('ndisk', int, 1000), ('mdisk', float, 0.1),
    ('rin', float, 0.5), ('rout', float, 5), ('tend', float, 0.1), ('threads', int, 2),
    ('dt', float, 0.0002), ('bridge-dt', float, 0.002), ('output-dt', float, 0.02),
    ('seed', int, 42), ('min-clump', int, 128)]:
    p.add_argument('--' + name, type=typ, default=default)
p.add_argument('--out', default='disk_pilot')
p.add_argument('--adiabatic', action='store_true', help='Binary control with native cooling disabled')
p.add_argument('--resume', action='store_true')
p.add_argument('--snapshot-dt', type=float, default=0.1)
p.add_argument('--checkpoint-minutes', type=float, default=30)
p.add_argument('--max-bind', type=int, default=10000)
p.add_argument('--sink-radius', type=float, default=0.0, help='Absorbing spherical boundary around both A and B in AU; zero disables')
p.add_argument('--no-live-plots', action='store_true')
p.add_argument('--thermal', choices=['irradiated', 'native', 'adiabatic'], default='irradiated')
p.add_argument('--temperature-1au', type=float, default=311.0)
p.add_argument('--beta', type=float, default=10.0)
p.add_argument('--energy-dt', type=float, default=1.0, help='Energy diagnostic cadence in years; zero disables')
p.add_argument('--density-power', type=float, default=1.75)

# Read and validate the supplied parameters before initializing
# the AMUSE community codes.

a = p.parse_args()
if a.energy_dt < 0 or not 0 <= a.density_power < 2:
    p.error('Invalid diagnostic cadence or density exponent')
if a.adiabatic:
    a.thermal = 'adiabatic'
if not (a.temperature_1au > 0 and a.beta > 0):
    p.error('Temperature and beta must be positive')
if a.thermal == 'irradiated' and abs(a.output_dt / a.bridge_dt - round(a.output_dt / a.bridge_dt)) > 1e-08:
    p.error('output-dt must be a multiple of bridge-dt')
if not 0 <= a.sink_radius <= a.rin:
    p.error('Sink radius must be between zero and rin')
if a.sink_radius and abs(a.output_dt / a.bridge_dt - round(a.output_dt / a.bridge_dt)) > 1e-08:
    p.error('output-dt must be a multiple of bridge-dt with sink enabled')
if min(a.snapshot_dt, a.checkpoint_minutes) <= 0 or a.max_bind < a.min_clump:
    p.error('Invalid output or binding limits')
if not (0 < a.rin < a.rout and a.mdisk > 0 and (a.ndisk >= 128) and (a.threads > 0) and (min(a.dt, a.bridge_dt, a.output_dt, a.tend) > 0) and (a.dt <= a.bridge_dt) and (a.min_clump >= 2)):
    p.error('Invalid simulation parameters')

# AMUSE imports and output directory

os.environ['OMP_NUM_THREADS'] = str(a.threads)
import numpy as np
from amuse.units import units, constants, nbody_system
from amuse.datamodel import Particles
from amuse.ext.orbital_elements import generate_binaries
from amuse.ext.protodisk import ProtoPlanetaryDisk
from amuse.community.fi.interface import Fi
from amuse.community.huayno.interface import Huayno
from amuse.community.hop.interface import Hop
from amuse.couple.bridge import Bridge
from amuse.io import write_set_to_file, read_set_from_file
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
np.random.seed(a.seed)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=a.resume)
if a.resume:
    old = json.loads((out / 'config.json').read_text())
    if old.get('version') != 9:
        p.error('Resume requires a v9 checkpoint')
    for k in ('ndisk', 'mdisk', 'rin', 'rout', 'dt', 'bridge_dt',
        'output_dt', 'seed', 'min_clump', 'adiabatic', 'max_bind', 'snapshot_dt',
        'sink_radius', 'thermal', 'temperature_1au', 'beta', 'energy_dt',
        'density_power'):
        if old[k] != getattr(a, k):
            p.error('Restart parameter mismatch: ' + k)
else:
    (out / 'config.json').write_text(json.dumps(dict(vars(a), dual_sink=True, version=9), indent=2))

# Physical constants and binary initial conditions

G = 6.6743e-11
AU = 149597870700.0
MS = (1 | units.MSun).value_in(units.kg)
KB = 1.380649e-23
MH = 1.6735575e-27
MU = 2.34
GAMMA = 1.4
MA = 1.0788 | units.MSun
MB = 0.9092 | units.MSun

# Convert between N-body and physical units using the primary
# stellar mass and 1 AU as the characteristic scales.

conv = nbody_system.nbody_to_si(MA, 1 | units.au)
if not a.resume:
    # Initialize the binary at apastron, where the stellar separation
    # is largest and the initial tidal perturbation of the disc is weakest.
    A, B = generate_binaries(MA, MB, 23.299 | units.au, 0.51947, true_anomaly=180 | units.deg, G=constants.G)
    # Normalize the initial surface density power law such that its
    # integral between the inner and outer disc radii equals the
    # specified total disc mass.
    sigma_out = (2 - a.density_power) * a.mdisk * MS / (2 * np.pi * AU ** 2 * a.rout ** a.density_power * (a.rout ** (2 - a.density_power) - a.rin ** (2 - a.density_power)))
    # Calculate the sound speed and approximate Toomre Q at the outer
    # disc boundary from the prescribed irradiation temperature.
    # This allows the disc mass to be varied independently of the
    # initial temperature, rather than imposing a fixed initial Q.
    cs_out = np.sqrt(KB * a.temperature_1au * a.rout ** (-0.5) / (MU * MH))
    q_out = cs_out * np.sqrt(G * (1.0788 + a.mdisk) * MS / (a.rout * AU) ** 3) / (np.pi * G * sigma_out)
    # Generate the initial SPH particle distribution, including the
    # radial density profile, vertical structure and orbital velocities.
    gas = ProtoPlanetaryDisk(a.ndisk, convert_nbody=conv, Rmin=a.rin,
        Rmax=a.rout, densitypower=a.density_power, thermalpower=0.5, gamma=GAMMA,
        q_out=q_out, discfraction=a.mdisk / 1.0788).result
    # Explicitly initialize the specific internal energy according to
    # the adopted radial irradiation temperature profile.
    r = np.maximum(np.sqrt(gas.x.value_in(units.au) ** 2 + gas.y.value_in(units.au) ** 2), a.rin)
    gas.u = KB * a.temperature_1au * r ** (-0.5) / ((GAMMA - 1) * MU * MH) | units.m ** 2 / units.s ** 2
    print('Initial outer Q:', q_out, flush=True)
    # Assign equal masses to the SPH particles. Their hydrodynamical
    # extent is determined by the smoothing length, not particle radius.
    gas.mass = a.mdisk / len(gas) | units.MSun
    gas.radius = 0 | units.au
    # Translate the disc into the position and velocity frame
    # of the primary star.
    gas.position += A[0].position
    gas.velocity += A[0].velocity
    allp = Particles()
    allp.add_particles(A)
    allp.add_particles(B)
    allp.add_particles(gas)
    # Shift the complete binary-disc system to its centre-of-mass frame.
    allp.move_to_center()
    A = allp[:1].copy()
    B = allp[1:2].copy()
    gas = allp[2:].copy()
    A.radius = 0 | units.au
    B.radius = 0 | units.au
else:
    cp = out / (out / 'LATEST').read_text().strip()
    meta = json.loads((cp / 'state.json').read_text())
    gas = read_set_from_file(str(cp / 'gas.hdf5'), 'amuse').copy()
    A = read_set_from_file(str(cp / 'A.hdf5'), 'amuse').copy()
    B = read_set_from_file(str(cp / 'B.hdf5'), 'amuse').copy()

# Diagnostic and restart state

hydro = gravity = hop = None
history = []
tracks = []
confirmed = []
start = time.monotonic()
# Divide the initial radial extent of the disc into 12 logarithmic
# annuli for the surface density, temperature and Toomre Q profiles.
edges = np.geomspace(a.rin, a.rout, 13)
mid = np.sqrt(edges[:-1] * edges[1:])
area = np.pi * np.diff((edges * AU) ** 2)
energyunit = units.m ** 2 / units.s ** 2
base = 0.0
# Accumulate energy changes associated with stellar accretion and
# thermal relaxation, together with the unresolved angular momentum
# deposited into the stellar sinks.
# These quantities are used in the conservation diagnostics.
sink_energy = 0.0
rad_energy = 0.0
sink_spin = np.zeros(3)
energy_rows = []
if a.resume:
    sink_energy = meta['sink_energy']
    rad_energy = meta['rad_energy']
    sink_spin = np.array(meta['sink_spin'])
    energy_rows = meta['energy_rows']
    base = meta['time']
    history = meta['history']
    confirmed = meta['confirmed']
    tracks = meta['tracks']
    for z in tracks:
        z['keys'] = set(z['keys'])
    if a.tend <= base:
        p.error('End time must exceed checkpoint time')
    if energy_rows:
        with (out / 'energy_budget.csv').open('w') as f:
            w = csv.DictWriter(f, fieldnames=energy_rows[0])
            w.writeheader()
            w.writerows(energy_rows)
    # Roll back append-only diagnostics to checkpoint boundary.
    for name in ('candidates.jsonl', 'stellar_accretion.jsonl'):
        path = out / name
        if path.exists():
            lines = [l for l in path.read_text().splitlines() if json.loads(l)['time_yr'] <= base + 1e-10]
            path.write_text(''.join((l + '\n' for l in lines)))


# Saving snapshots and checkpoints

def save_set(g, path):
    write_set_to_file(g, str(path), 'amuse', overwrite_file=True)

# Save the gas and stellar particle states together with the
# diagnostic history, allowing interrupted simulations to resume.
# This is a particle-state restart rather than an exact restart
# of the internal integrator states.

def checkpoint(state, t):
    import tempfile, shutil
    cp = Path(tempfile.mkdtemp(prefix='checkpoint_', dir=out))
    save_set(state[0], cp / 'gas.hdf5')
    save_set(hydro.dm_particles.copy(), cp / 'A.hdf5')
    save_set(gravity.particles.copy(), cp / 'B.hdf5')
    (cp / 'state.json').write_text(json.dumps(dict(time=t, history=history, confirmed=confirmed, rad_energy=rad_energy, sink_energy=sink_energy, sink_spin=sink_spin.tolist(), energy_rows=energy_rows, tracks=[dict(z, keys=sorted(z['keys'])) for z in tracks])))
    # Update the checkpoint pointer only after all checkpoint files
    # have been written successfully.
    pointer = out / 'LATEST.tmp'
    pointer.write_text(cp.name)
    pointer.replace(out / 'LATEST')
    # Retain only the two most recent checkpoints to limit storage use.
    for stale in sorted(out.glob('checkpoint_*'), key=lambda p: p.stat().st_mtime, reverse=True)[2:]:
        shutil.rmtree(stale)
    print('Checkpoint:', t, flush=True)

def candidate(t, reason, **kw):
    with (out / 'candidates.jsonl').open('a') as f:
        f.write(json.dumps(dict(time_yr=t, status=reason, **kw)) + '\n')


# Stellar accretion and energy bookkeeping

# Calculate the resolved kinetic, thermal and gravitational energy
# of the complete system. Used before and after stellar accretion
# to measure the energy change associated with the sink prescription.
def resolved_energy():
    sets = (hydro.gas_particles, hydro.dm_particles, gravity.particles)
    kinetic = sum((float(np.sum(z.mass.value_in(units.kg) * np.sum(z.velocity.value_in(units.m / units.s) ** 2, axis=1)) * 0.5) for z in sets))
    thermal = float(np.sum(sets[0].mass.value_in(units.kg) * sets[0].u.value_in(energyunit)))
    return kinetic + thermal + float(bridge.potential_energy.value_in(units.J))

# Treat both stars as absorbing spherical boundaries.
# Gas entering a sink radius is removed from the hydrodynamical
# calculation and its mass and momentum are transferred to the star.
# The sink represents an unresolved inner region rather than
# the physical stellar surface.
def accrete_star(t):
    global sink_spin, sink_energy
    if not a.sink_radius:
        return
    gp = hydro.gas_particles
    if not len(gp):
        return
    stars = (hydro.dm_particles[0], gravity.particles[0])
    # Calculate distances to both stars and assign particles inside
    # overlapping sink regions to the nearest star.
    distances = [(gp.position - star.position).lengths().value_in(units.au) for star in stars]
    keys = np.asarray(gp.key)
    for j, (label, star) in enumerate(zip(('A', 'B'), stars)):
        inside = (distances[j] < a.sink_radius) & (distances[j] <= distances[1 - j] if j == 0 else distances[j] < distances[1 - j])
        if not inside.any():
            continue
        before = resolved_energy() if a.energy_dt else 0.0
        selected = gp[np.isin(gp.key, keys[inside])]
        swallowed = selected.copy()
        oldmass = star.mass
        dm = swallowed.mass.sum()
        newmass = oldmass + dm
        # Update the stellar position and velocity using the combined
        # centre of mass and conservation of linear momentum.
        newpos = (oldmass * star.position + dm * swallowed.center_of_mass()) / newmass
        newvel = (oldmass * star.velocity + dm * swallowed.center_of_mass_velocity()) / newmass
        # Record the angular momentum lost from the resolved orbital motion
        # when the gas particles and star are merged.
        # This is a bookkeeping correction, not a model of stellar rotation.
        rr = (swallowed.position - newpos).value_in(units.m)
        vv = (swallowed.velocity - newvel).value_in(units.m / units.s)
        sink_spin += np.sum(swallowed.mass.value_in(units.kg)[:, None] * np.cross(rr, vv), axis=0)
        sink_spin += oldmass.value_in(units.kg) * np.cross((star.position - newpos).value_in(units.m),
            (star.velocity - newvel).value_in(units.m / units.s))
        gp.remove_particles(selected)
        star.mass = newmass
        star.position = newpos
        star.velocity = newvel
        if a.energy_dt:
            # Record the signed change in resolved energy due to accretion
            # so that it can be separated from numerical integration errors.
            sink_energy += resolved_energy() - before
        with (out / 'stellar_accretion.jsonl').open('a') as f:
            f.write(json.dumps(dict(time_yr=t, star=label, n_particles=len(swallowed), accreted_msun=float(dm.value_in(units.MSun)), star_mass_msun=float(newmass.value_in(units.MSun)))) + '\n')


# Irradiation and thermal relaxation

# Relax the gas internal energy towards a prescribed irradiation
# equilibrium on a timescale proportional to the inverse local
# Keplerian angular frequency.
# The prescription allows both heating and cooling and does not
# explicitly model radiative transfer or optical depth.
def thermal_step(dt):
    global rad_energy
    # Adapted from AMUSE textbook SimplifiedThermalModel.evolve_u:
    # exact exponential relaxation with frozen local equilibrium and timescale.
    # Fi handles compression and shock heating separately.
    if a.thermal != 'irradiated' or dt <= 0:
        return
    gp = hydro.gas_particles
    if not len(gp):
        return
    star = hydro.dm_particles[0]
    # Impose a minimum stellar distance to avoid a divergence in the
    # equilibrium temperature and angular frequency near the primary
    r = np.maximum((gp.position - star.position).lengths().value_in(units.m),
        a.rin * AU if not a.sink_radius else a.sink_radius * AU)
    # Irradiation equilibrium temperature, decreasing with distance
    # from the primary star as a radial power law.
    teq = a.temperature_1au * (r / AU) ** (-0.5)
    # Convert the equilibrium temperature into specific internal energy
    # using the ideal gas equation of state.
    ueq = KB * teq / ((GAMMA - 1) * MU * MH)
    # Thermal relaxation timescale in units of the inverse local
    # Keplerian angular frequency.
    # Beta = 10 corresponds to approximately 1.6 local orbital periods.
    tau = a.beta * np.sqrt(r ** 3 / (G * star.mass.value_in(units.kg)))
    u = gp.u.value_in(energyunit)
    # Apply the analytical exponential relaxation solution, assuming
    # constant equilibrium energy and relaxation timescale over this step.
    # expm1 improves numerical accuracy for small timesteps.
    new_u = u + (ueq - u) * -np.expm1(-dt * (1 | units.yr).value_in(units.s) / tau)
    if not np.all(np.isfinite(new_u)) or np.any(new_u <= 0):
        raise RuntimeError('Invalid thermal energy')
    gp.u = new_u | energyunit
    # Accumulate the energy exchanged through thermal relaxation.
    # Positive values represent heating and negative values cooling.
    rad_energy += float(np.sum(gp.mass.value_in(units.kg) * (new_u - u)))


# Disc diagnostics: radial profiles, Toomre Q and Jeans resolution

# Extract the current gas particle state and calculate the physical
# and numerical diagnostics without modifying the simulation.    
def snapshot(t):
    g = hydro.gas_particles.copy()
    star = hydro.dm_particles[0]
    companion = gravity.particles[0]
    # Express gas positions and velocities relative to the primary
    # star to remove its bulk orbital motion around the binary.
    x = (g.position - star.position).value_in(units.m)
    v = (g.velocity - star.velocity).value_in(units.m / units.s)
    m = g.mass.value_in(units.kg)
    u = g.u.value_in(energyunit)
    rho = g.rho.value_in(units.kg / units.m ** 3)
    if not all((np.all(np.isfinite(z)) for z in (x, v, u, rho))) or np.any(u <= 0):
        raise RuntimeError('Nonfinite state or nonpositive internal energy')
    # Use cylindrical radii for the radial disc profiles and recover
    # the gas temperature from the specific internal energy.
    R = np.hypot(x[:, 0], x[:, 1]) / AU
    T = (GAMMA - 1) * u * MU * MH / KB
    # Calculate the mass and thermal energy within each radial annulus.
    # Use these to obtain the surface density and mass-weighted
    # average internal energy.
    sm = np.histogram(R, edges, weights=m)[0]
    su = np.histogram(R, edges, weights=m * u)[0]
    avg = np.divide(su, sm, out=np.full_like(sm, np.nan), where=sm > 0)
    sig = sm / area
    # Estimate the azimuthally averaged Toomre stability parameter.
    # Use the isothermal sound speed and approximate the epicyclic
    # frequency using the primary mass and enclosed gas mass.
    # This approximation does not explicitly account for the
    # non-axisymmetric gravitational potential of the binary.
    Q = np.divide(np.sqrt((GAMMA - 1) * avg) * np.sqrt(G * (star.mass.value_in(units.kg) + np.array([m[R < rr].sum() for rr in mid])) / (mid * AU) ** 3),
        np.pi * G * sig, out=np.full_like(sig, np.nan), where=sig > 0)
    # Estimate the gas mass gravitationally bound to the primary
    # using the instantaneous two-body orbital energy.
    # This neglects pressure, gas self-gravity and the companion's
    # potential, and is therefore only an approximate binding diagnostic.
    bound = 0.5 * np.sum(v * v, axis=1) - G * star.mass.value_in(units.kg) / np.linalg.norm(x, axis=1) < 0
    row = dict(time_yr=t, gas_mass_msun=float(m.sum() / MS), bound_A_proxy_msun=float(m[bound].sum() / MS),
        outside_initial_msun=float(m[R > a.rout].sum() / MS), max_density_kg_m3=float(rho.max()),
        thermal_energy_J=float(np.sum(m * u)), median_temperature_K=float(np.median(T)),
        binary_separation_AU=float((companion.position - star.position).length().value_in(units.au)))
    cs = np.sqrt((GAMMA - 1) * u)
    safe = np.maximum(rho, np.finfo(float).tiny)
    # Calculate the local Jeans mass using the isothermal sound speed.
    # Compare it with the SPH particle mass to assess whether
    # gravitational collapse is adequately resolved.
    jeans = np.pi ** 2.5 * cs ** 3 / (6 * G ** 1.5 * np.sqrt(safe))
    # Estimate the local gravitational free-fall timescale.
    ff = np.sqrt(3 * np.pi / (32 * G * safe))
    # Record the minimum number of particles per Jeans mass and
    # the fraction of gas mass below the adopted resolution
    # criterion of 128 particles per Jeans mass.
    row.update(min_jeans_particles=float(np.min(jeans / m)), fraction_below_128_jeans_particles=float(m[jeans / m < 128].sum() / m.sum()),
        min_freefall_yr=float(ff.min() / (365.25 * 86400)))
    try:
        # Compare the local Jeans length with the SPH smoothing length
        # as an additional measure of spatial resolution.
        h = hydro.gas_particles.h_smooth.value_in(units.m)
        row.update(min_h_AU=float(h.min() / AU), min_jeans_length_over_h=float(np.min(cs * np.sqrt(np.pi / (G * safe)) / np.maximum(h, 1e-30))))
    except (AttributeError, NotImplementedError):
        row.update(min_h_AU=None, min_jeans_length_over_h=None)
    row.update(star_mass_msun=float(star.mass.value_in(units.MSun)),
        accreted_msun=float((star.mass - MA).value_in(units.MSun)), min_radius_AU=float(np.linalg.norm(x, axis=1).min() / AU))
    row.update(star_B_mass_msun=float(companion.mass.value_in(units.MSun)),
        accreted_B_msun=float((companion.mass - MB).value_in(units.MSun)),
        min_radius_B_AU=float((g.position - companion.position).lengths().min().value_in(units.au)),
        total_mass_msun=float((star.mass + companion.mass + g.mass.sum()).value_in(units.MSun)))
    history.append(row)
    with (out / 'history.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=row)
        w.writeheader()
        w.writerows(history)
    np.savetxt(out / f'profile_{len(history):05d}.csv', np.column_stack((mid, sig, Q, (GAMMA - 1) * avg * MU * MH / KB)),
        delimiter=',', header='r_AU,Sigma_kg_m2,Q_AMUSE_approx,T_K', comments='')
    print(row, flush=True)
    return (g, x, v, m, u, rho, R, T, Q, star)


# HOP fragment identification and persistence tracking

# Identify potential gravitational fragments using HOP density
# grouping, followed by gravitational binding, tidal stability
# and temporal persistence tests.
# Candidate identification does not modify the gas particle state.
def find_clumps(state, t):
    global tracks
    g, x, v, m, u, rho, R, T, Q, star = state
    # Identify overdense particle groups using thresholds relative
    # to the median HOP density of the complete gas distribution.
    # A global threshold may preferentially select structures in
    # the naturally denser inner regions of the disc.
    hop.particles.add_particles(g)
    try:
        hop.calculate_densities()
        d = hop.particles.density
        # Require group densities to exceed ten times the median density
        # and peak densities to exceed twenty times the median density.
        threshold = 10 * np.median(d.value_in(units.kg / units.m ** 3)) | units.kg / units.m ** 3
        hop.parameters.outer_density_threshold = threshold
        hop.parameters.saddle_density_threshold = threshold
        hop.parameters.peak_density_threshold = 2 * threshold
        hop.do_hop()
        ids = np.asarray(hop.particles.group_id)
        keys = np.asarray(hop.particles.key)
        lookup = {int(k): i for i, k in enumerate(g.key)}
        groups = [np.array([lookup[int(k)] for k in keys[ids == j]]) for j in np.unique(ids) if j >= 0]
    finally:
        hop.particles.remove_particles(hop.particles)
    new = []
    for ix in groups:
        original = len(ix)
        # Reject candidates containing too few particles for the
        # adopted minimum fragment particle count.
        if original < a.min_clump:
            candidate(t, 'too_few_particles', n_particles=original)
            continue
        # Limit the size of the explicit pairwise binding calculation
        # to reduce computational cost.
        # Groups exceeding this limit are unevaluated, not necessarily unbound.
        if original > a.max_bind:
            candidate(t, 'binding_not_evaluated_size_limit', n_particles=original,
                mass_msun=float(m[ix].sum() / MS))
            continue
        # Iteratively remove energetically unbound particles from the
        # candidate and recalculate its centre of mass and self-gravity
        # until all remaining members satisfy the individual energy test.
        while len(ix) >= a.min_clump:
            mm = m[ix]
            xx = x[ix]
            vv = v[ix]
            center = np.average(xx, axis=0, weights=mm)
            vel = np.average(vv, axis=0, weights=mm)
            phi = np.zeros(len(ix))
            # Calculate the softened gravitational potential in blocks
            # to limit memory consumption during the pairwise calculation.
            for lo in range(0, len(ix), 128):
                hi = min(lo + 128, len(ix))
                dist = np.sqrt(np.sum((xx[lo:hi, None, :] - xx[None, :, :]) ** 2, axis=2) + (0.002 * AU) ** 2)
                # Exclude each particle's gravitational interaction with itself.
                dist[np.arange(hi - lo), np.arange(lo, hi)] = np.inf
                phi[lo:hi] = -G * np.sum(mm[None, :] / dist, axis=1)
            # Evaluate the specific kinetic energy in the candidate's
            # centre-of-mass frame, including thermal and gravitational
            # contributions in the individual binding criterion.
            kin = 0.5 * np.sum((vv - vel) ** 2, axis=1)
            keep = kin + u[ix] + phi < 0
            if keep.all():
                break
            ix = ix[keep]
        if len(ix) < a.min_clump:
            candidate(t, 'unbound', n_particles=original, remaining=len(ix))
            continue
        # Calculate the total energy of the remaining candidate.
        # The factor of one half avoids double counting gravitational
        # interactions between particle pairs.
        total = np.sum(mm * (kin + u[ix] + 0.5 * phi))
        radius = np.linalg.norm(center)
        # Estimate the Hill radius relative to the primary star as
        # an approximate measure of resistance to tidal disruption.
        # The companion's additional tidal field is not included explicitly.
        hill = radius * (mm.sum() / (3 * star.mass.value_in(units.kg))) ** (1 / 3)
        # Determine the radius enclosing 90 percent of the candidate mass.
        rr = np.linalg.norm(xx - center, axis=1)
        order = np.argsort(rr)
        r90 = rr[order][np.searchsorted(np.cumsum(mm[order]), 0.9 * mm.sum())]
        # Require negative total energy and a mass-enclosing radius
        # smaller than the estimated Hill radius.
        if total >= 0 or r90 >= hill or radius == 0:
            candidate(t, 'energy_or_hill_rejected', n_particles=len(ix),
                energy_J=float(total), r90_AU=float(r90 / AU), hill_AU=float(hill / AU))
            continue
        # Track candidates between consecutive diagnostic outputs using
        # their unique AMUSE particle keys.
        # Require at least 50 percent of the larger membership count
        # to be shared between successive detections.
        members = set(map(int, g.key[ix]))
        old = next((z for z in tracks if len(members & z['keys']) >= 0.5 * max(len(members), len(z['keys']))),
            None)
        info = dict(time_yr=t, mass_msun=float(mm.sum() / MS), radius_AU=float(radius / AU),
            position_relative_A_AU=(center / AU).tolist(), velocity_relative_A_m_s=vel.tolist(),
            n_particles=len(ix), r90_AU=float(r90 / AU), hill_AU=float(hill / AU))
        candidate(t, 'bound_candidate', **{k: v for k, v in info.items() if k != 'time_yr'})
        # Save the initial particle state and stellar configuration
        # when a new bound candidate is first identified.
        if old is None:
            tag = f'candidate_{len(history):05d}_{int(g.key[ix[0]])}'
            save_set(g[ix], out / (tag + '_gas.hdf5'))
            save_set(hydro.dm_particles.copy(), out / (tag + '_A.hdf5'))
            save_set(gravity.particles.copy(), out / (tag + '_B.hdf5'))
            info['formation_files_prefix'] = tag
        first = old['first'] if old else info.copy()
        # Estimate the local Keplerian orbital period around the primary.
        # A candidate must persist across successive diagnostic outputs
        # for at least one local orbital period before confirmation.
        period = 2 * np.pi * np.sqrt(radius ** 3 / (G * star.mass.value_in(units.kg))) / (365.25 * 86400)
        saved = old['saved'] if old else False
        # Record confirmed fragments and export their formation and
        # confirmation properties for subsequent analysis.
        # Continue evolving the full hydrodynamical system without
        # replacing the fragment with a collisionless particle.
        if not saved and t - first['time_yr'] >= period:
            confirmed.append(dict(formation=first, confirmation=info))
            saved = True
            write_set_to_file(g[ix], str(out / f'fragment_{len(confirmed)}.hdf5'),
                'amuse', overwrite_file=True)
            tag = f'fragment_{len(confirmed)}_confirmation'
            save_set(g, out / (tag + '_gas.hdf5'))
            save_set(hydro.dm_particles.copy(), out / (tag + '_A.hdf5'))
            save_set(gravity.particles.copy(), out / (tag + '_B.hdf5'))
            info['state_files_prefix'] = tag
        new.append(dict(keys=members, first=first, saved=saved))
        print('Candidate:', info, flush=True)
    tracks = new
    (out / 'fragments.json').write_text(json.dumps(confirmed, indent=2))


# Conservation diagnostics

# Monitor mass, linear momentum, angular momentum and energy
# conservation for the complete binary-disc system.
def energy_sample(state, t):
    g = state[0]
    A = hydro.dm_particles.copy()
    B = gravity.particles.copy()
    m = np.concatenate([z.mass.value_in(units.kg) for z in (g, A, B)])
    x = np.concatenate([z.position.value_in(units.m) for z in (g, A, B)])
    v = np.concatenate([z.velocity.value_in(units.m / units.s) for z in (g, A, B)])
    P = np.sum(m[:, None] * v, axis=0)
    X = np.average(x, axis=0, weights=m)
    K = float(0.5 * np.sum(m * np.sum(v ** 2, axis=1)))
    U = float(np.sum(g.mass.value_in(units.kg) * g.u.value_in(energyunit)))
    # Bridge potential includes internal and mutual gravitational terms.
    # No Python all-pairs calculation. Query only at diagnostic cadence.
    W = float(bridge.potential_energy.value_in(units.J))
    # Calculate angular momentum in the system's centre-of-mass frame
    # and include the unresolved angular momentum deposited into
    # the stellar sinks.
    L = np.sum(m[:, None] * np.cross(x - X, v - P / m.sum()), axis=0) + sink_spin
    E = K + U + W
    row = dict(time_yr=t, mass_kg=float(m.sum()), kinetic_J=K, potential_J=W,
        thermal_J=U, total_J=E, radiative_J=rad_energy if a.thermal != 'native' else None,
        rad_corrected_J=E - rad_energy if a.thermal != 'native' else None,
        accreted_msun=float((A.mass.sum() + B.mass.sum() - MA - MB).value_in(units.MSun)))
    for i, k in enumerate('xyz'):
        row['P_' + k] = float(P[i])
        row['L_corrected_' + k] = float(L[i])
        row['COM_' + k] = float(X[i])
    initial = energy_rows[0] if energy_rows else row
    row['mass_relative_error'] = (row['mass_kg'] - initial['mass_kg']) / initial['mass_kg']
    row['radiative_corrected_relative_change'] = (row['rad_corrected_J'] - initial['total_J']) / abs(initial['total_J']) if row['rad_corrected_J'] is not None else None
    row['sink_energy_J'] = sink_energy
    # Correct the resolved energy for the cumulative changes caused
    # by thermal relaxation and stellar accretion.
    # The native Fi radiative energy exchange is not explicitly tracked,
    # so the corrected energy is undefined in native cooling mode.
    row['fully_corrected_J'] = E - rad_energy - sink_energy if a.thermal != 'native' else None
    # Measure the remaining energy deviation relative to the initial
    # total energy. The binary dominates the total energy budget,
    # so a small relative error does not necessarily imply that
    # the disc thermal energy is equally well conserved.
    row['closed_energy_relative_error'] = (row['fully_corrected_J'] - initial['total_J']) / abs(initial['total_J']) if row['fully_corrected_J'] is not None else None
    energy_rows.append(row)
    tmp = out / 'energy_budget.tmp'
    with tmp.open('w') as f:
        w = csv.DictWriter(f, fieldnames=row)
        w.writeheader()
        w.writerows(energy_rows)
    tmp.replace(out / 'energy_budget.csv')


# Diagnostic figures

# Generate diagnostic figures from the current gas particle state
# and the accumulated simulation history.
def plots(state):
    g, x, v, m, u, rho, R, T, Q, star = state
    fig, ax = plt.subplots()
    # Estimate the projected surface density using a mass-weighted
    # Cartesian histogram rather than SPH kernel interpolation.
    hist, xe, ye = np.histogram2d(x[:, 0] / AU, x[:, 1] / AU, bins=400,
        range=[[-a.rout, a.rout], [-a.rout, a.rout]], weights=m)
    sig = hist / ((xe[1] - xe[0]) * AU) ** 2
    im = ax.imshow(np.log10(np.where(sig.T > 0, sig.T, np.nan)), origin='lower',
        extent=[xe[0], xe[-1], ye[0], ye[-1]])
    fig.colorbar(im, ax=ax, label='log10 surface density (kg/m²)')
    ax.set(xlabel='x (AU)', ylabel='y (AU)')
    fig.savefig(out / 'surface_density.png', dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots()
    # Plot lower-density particles first so that dense structures
    # remain visible in the resulting figure.
    order = np.argsort(rho)
    im = ax.scatter(x[order, 0] / AU, x[order, 1] / AU, s=1, c=np.log10(np.maximum(rho[order], 1e-300)))
    fig.colorbar(im, ax=ax, label='log10 SPH density (kg/m³)')
    ax.set(xlabel='x (AU)', ylabel='y (AU)', aspect='equal')
    fig.savefig(out / 'volume_density.png', dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots()
    ax.scatter(x[:, 0] / AU, x[:, 1] / AU, s=1, c=np.log10(T))
    ax.set(xlabel='x (AU)', ylabel='y (AU)', aspect='equal')
    fig.savefig(out / 'disk.png', dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots()
    ax.plot(mid, Q, 'o-')
    ax.axhline(1, ls='--')
    ax.set(xscale='log', xlabel='Radius (AU)', ylabel='Approximate Q')
    fig.savefig(out / 'Q.png', dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots()
    ax.scatter(R, T, s=1)
    ax.set(xscale='log', yscale='log', xlabel='Radius (AU)', ylabel='Temperature proxy (K)')
    fig.savefig(out / 'temperature.png', dpi=150)
    plt.close(fig)
    for field in ['max_density_kg_m3', 'thermal_energy_J', 'bound_A_proxy_msun']:
        fig, ax = plt.subplots()
        ax.plot([z['time_yr'] for z in history], [z[field] for z in history])
        ax.set(xlabel='Time (yr)', ylabel=field)
        fig.savefig(out / (field + '.png'), dpi=150)
        plt.close(fig)

# Initialize the AMUSE community codes and evolve the system

try:
    # Fi evolves the self-gravitating gas disc and primary star.
    # Huayno evolves the companion star.
    # HOP is used exclusively for fragment identification.
    hydro = Fi(conv, mode='openmp')
    gravity = Huayno(conv)
    hop = Hop(conv)
    f = hydro.parameters
    # Enable the Balsara limiter to reduce artificial viscosity
    # in shear-dominated flows such as a differentially rotating disc.
    f.balsara_flag = True
    f.use_hydro_flag = True
    f.self_gravity_flag = True
    f.gamma = GAMMA
    # Allow the gas internal energy and temperature to evolve.
    # Native radiative physics is disabled when using the analytical
    # irradiation prescription or the adiabatic control model.
    f.isothermal_flag = False
    f.integrate_entropy_flag = False
    f.radiation_flag = a.thermal == 'native'
    f.star_formation_flag = False
    f.timestep = a.dt | units.yr
    # Disable gravitational softening tied to the SPH smoothing length
    # and specify the Fi gravitational softening parameter explicitly.
    f.eps_is_h_flag = False
    f.epsilon_squared = (0.002 | units.au) ** 2
    hydro.dm_particles.add_particles(A)
    hydro.gas_particles.add_particles(gas)
    gravity.particles.add_particles(B)
    # Couple the two dynamical solvers through mutual gravitational
    # interactions, allowing the companion to perturb the disc and
    # the primary-disc system to act back on the companion.
    bridge = Bridge(use_threading=True)
    bridge.add_system(hydro, (gravity,))
    bridge.add_system(gravity, (hydro,))
    bridge.timestep = a.bridge_dt | units.yr
    t = base
    last_checkpoint = time.monotonic()
    # Save the initial particle state and diagnostic quantities
    # as a reference for the subsequent evolution.
    if not a.resume:
        state = snapshot(0)
        if a.energy_dt:
            energy_sample(state, 0.0)
        if not a.no_live_plots:
            plots(state)
        checkpoint(state, 0)
        save_set(state[0], out / 'snapshot_00000_gas.hdf5')
        save_set(hydro.dm_particles.copy(), out / 'snapshot_00000_A.hdf5')
        save_set(gravity.particles.copy(), out / 'snapshot_00000_B.hdf5')
    next_energy = (int(np.floor((base + 1e-10) / a.energy_dt)) + 1) * a.energy_dt if a.energy_dt else np.inf
    next_snapshot = (int(np.floor((base + 1e-10) / a.snapshot_dt)) + 1) * a.snapshot_dt
    # Evolve the system between successive diagnostic output times.
    # Thermal relaxation and stellar accretion are applied at the
    # shorter Bridge integration intervals.
    while t < a.tend - 1e-12:
        target = min(base + (round((t - base) / a.output_dt) + 1) * a.output_dt, a.tend)
        tick = time.monotonic()
        if a.sink_radius or a.thermal == 'irradiated':
            interval_start = t
            nsteps = max(1, int(round((target - t) / a.bridge_dt))) if abs((target - t) / a.bridge_dt - round((target - t) / a.bridge_dt)) < 1e-07 else int(np.ceil((target - t) / a.bridge_dt))
            # Subdivide the diagnostic interval into Bridge integration steps.
            for i in range(nsteps):
                next_t = target if i == nsteps - 1 else interval_start + (i + 1) * a.bridge_dt
                half = 0.5 * (next_t - t)
                # Apply thermal relaxation using operator splitting:
                # first thermal half-step, full hydrodynamical and gravitational
                # evolution, stellar accretion, and second thermal half-step.
                thermal_step(half)
                t = next_t
                bridge.evolve_model(t - base | units.yr)
                accrete_star(t)
                thermal_step(half)
                if len(hydro.gas_particles) == 0:
                    raise RuntimeError('All gas accreted; no disk remains')
        else:
            t = target
            bridge.evolve_model(t - base | units.yr)
        evolved = time.monotonic()
        # Evaluate the disc diagnostics and search for gravitational
        # fragments at the current output time.
        state = snapshot(t)
        diagnosed = time.monotonic()
        find_clumps(state, t)
        # Evaluate conservation diagnostics at a separate cadence
        # to limit the computational cost of energy calculations.
        if a.energy_dt and (t >= next_energy - 1e-10 or t >= a.tend - 1e-10):
            energy_sample(state, t)
            while next_energy <= t + 1e-10:
                next_energy += a.energy_dt
        detected = time.monotonic()
        # Record the computational time spent on evolution, diagnostics,
        # fragment identification and energy sampling.
        with (out / 'timing.csv').open('a') as ftime:
            if ftime.tell() == 0:
                ftime.write('time_yr,evolve_and_sink_s,diagnostics_s,hop_and_binding_s\n')
            ftime.write(f'{t},{evolved - tick},{diagnosed - evolved},{detected - diagnosed}\n')
        # Save complete particle snapshots at the specified physical
        # time intervals for post-processing and visualization.
        if t >= next_snapshot - 1e-10 or t >= a.tend - 1e-10:
            tag = f'snapshot_{len(history) - 1:05d}'
            save_set(state[0], out / (tag + '_gas.hdf5'))
            save_set(hydro.dm_particles.copy(), out / (tag + '_A.hdf5'))
            save_set(gravity.particles.copy(), out / (tag + '_B.hdf5'))
            if not a.no_live_plots:
                plots(state)
            while next_snapshot <= t + 1e-10:
                next_snapshot += a.snapshot_dt
        # Save restart checkpoints at regular wall-clock intervals
        # and at the end of the simulation.
        if time.monotonic() - last_checkpoint >= 60 * a.checkpoint_minutes or t >= a.tend - 1e-10:
            checkpoint(state, t)
            last_checkpoint = time.monotonic()
    # Generate the final diagnostic figures and save the final
    # gas and stellar particle states.
    plots(state)
    write_set_to_file(state[0], str(out / 'gas_final.hdf5'), 'amuse', overwrite_file=True)
    stars = Particles()
    stars.add_particles(hydro.dm_particles.copy())
    stars.add_particles(gravity.particles.copy())
    write_set_to_file(stars, str(out / 'stars_final.hdf5'), 'amuse', overwrite_file=True)
# Stop the AMUSE worker processes even if the simulation
# terminates with an exception.
finally:
    for code in (hop, gravity, hydro):
        if code is not None:
            code.stop()
    print('Wall time (s):', time.monotonic() - start, flush=True)
