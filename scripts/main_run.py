from amuse.units import units
from setup_model import simulation_parameters
from simulation import run_simulation, save_results

params = simulation_parameters()
end_time = 1000 | units.yr
diagnostic_interval = 0.1 | units.yr
snapshot_interval = 0.1 | units.yr
sim, history, snapshots = run_simulation(params, end_time, diagnostic_interval, snapshot_interval)
save_results("results.npz", history, snapshots)
