from amuse.units import units
import os
import sys

repo_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
sys.path.append(repo_root)

from alpha_C.setup_model import simulation_parameters
from alpha_C.simulation import run_simulation, save_results
from alpha_C.analysis import make_all

params = simulation_parameters()
params["N_disk"] = 10000
params["M_embryo"] = 10 | units.MEarth
end_time = 1 | units.yr
diagnostic_interval = 0.1 | units.yr
snapshot_interval = 0.1 | units.yr
sim, history, snapshots = run_simulation(params, end_time, diagnostic_interval, snapshot_interval)
save_results("/home/jipdebuck/test_amuse/results.npz", history, snapshots, params)

make_all(npz_path="/home/jipdebuck/test_amuse/results.npz", out_dir="/home/jipdebuck/test_amuse/", animate=True)
