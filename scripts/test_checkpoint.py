
import os
import json
import pickle
import numpy as np

from amuse.units import units
from amuse.io import read_set_from_file

prefix = "/home/jipdebuck/test_amuse/results_checkpoint_00000.50yr"

# Read checkpoint files
gas = read_set_from_file(prefix + "_gas.amuse", "amuse")
dm = read_set_from_file(prefix + "_dm.amuse", "amuse")
B = read_set_from_file(prefix + "_B.amuse", "amuse")

with open(prefix + "_ledger.json") as f:
    metadata = json.load(f)

with open(prefix + "_params.pkl", "rb") as f:
    params = pickle.load(f)

# Basic particle checks
print("Checkpoint time:", metadata["time_yr"], "yr")
print("Gas particles:", len(gas), "expected:", metadata["n_gas"])
print("A + embryo particles:", len(dm))
print("B particles:", len(B))

assert len(gas) == metadata["n_gas"]
assert len(dm) == 2
assert len(B) == 1

# Check particle keys
assert len(np.unique(gas.key)) == len(gas)
assert len(np.unique(dm.key)) == len(dm)
assert len(np.unique(B.key)) == len(B)

# Check important gas attributes
for attribute in ("mass", "position", "velocity", "u"):
    values = getattr(gas, attribute)
    print(f"{attribute}: available")

    if attribute == "mass":
        assert np.all(np.isfinite(values.value_in(units.MSun)))
        assert np.all(values.value_in(units.MSun) > 0)

    elif attribute == "position":
        assert np.all(np.isfinite(values.value_in(units.au)))

    elif attribute == "velocity":
        assert np.all(np.isfinite(values.value_in(units.kms)))

    elif attribute == "u":
        assert np.all(np.isfinite(values.number))

# Check total gas mass and particle data
gas_mass = gas.mass.sum().value_in(units.MSun)
print(f"Total gas mass: {gas_mass:.8e} MSun")
print(f"Embryo mass: {dm[1].mass.value_in(units.MEarth):.6f} Mearth")
print(f"Star A mass: {dm[0].mass.value_in(units.MSun):.8f} MSun")
print(f"Star B mass: {B[0].mass.value_in(units.MSun):.8f} MSun")

# Check saved parameters and ledger
print("N_disk:", params["N_disk"])
print("Initial embryo mass:", params["M_embryo"].value_in(units.MEarth), "Mearth")
print("Ledger entries:", list(metadata["ledger"].keys()))

print("\nCheckpoint read-back test PASSED.")
