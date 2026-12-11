import numpy as np
import os
import sys
repo_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
sys.path.append(repo_root)
from amuse.units import units
from alpha_C.setup_model import simulation_parameters, make_converter, make_stars_and_planet, make_gas_disk

params = simulation_parameters()
params["N_disk"] = 1000
converter = make_converter(params)
dm_bodies, _ = make_stars_and_planet(params)

def disk_positions(seed):
    np.random.seed(seed)
    return make_gas_disk(params, dm_bodies[0], converter).position.value_in(units.au)

print(np.allclose(disk_positions(1), disk_positions(1)), np.allclose(disk_positions(1), disk_positions(2)))