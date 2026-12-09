from amuse.units import units
import os
import sys

repo_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
sys.path.append(repo_root)

from alpha_C.setup_model import simulation_parameters
from alpha_C.simulation import run_simulation
from alpha_C.analysis import make_all

# Output directory
out_dir = "/home/jipdebuck/test_amuse"
os.makedirs(out_dir, exist_ok=True)

# Simulation parameters
params = simulation_parameters()
params["N_disk"] = 1000
params["M_embryo"] = 10 | units.MEarth

end_time = 1 | units.yr
diagnostic_interval = 0.1 | units.yr
snapshot_interval = 0.1 | units.yr
checkpoint_interval = 0.5 | units.yr

# Run simulation
out_path = os.path.join(out_dir, "results.npz")

sim, history, snapshots = run_simulation(
    params,
    end_time,
    diagnostic_interval,
    snapshot_interval,
    out_path=out_path,
    checkpoint_interval=checkpoint_interval
)

# Analyse results
make_all(
    npz_path=out_path,
    out_dir=out_dir,
    animate=True
)
