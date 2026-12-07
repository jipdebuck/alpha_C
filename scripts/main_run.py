from amuse.units import units
import os
import sys

repo_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
sys.path.append(repo_root)

from alpha_C.setup_model import simulation_parameters
from alpha_C.simulation import run_simulation, save_results

params = simulation_parameters()
params["N_disk"] = 5000
params["M_embryo"] = 10 | units.MEarth
end_time = 1000 | units.yr
diagnostic_interval = 0.1 | units.yr
snapshot_interval = 0.1 | units.yr
sim, history, snapshots = run_simulation(params, end_time, diagnostic_interval, snapshot_interval)
save_results("/home/jipdebuck/results.npz", history, snapshots)
