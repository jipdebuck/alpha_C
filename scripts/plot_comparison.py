
from amuse.units import units
import os
import sys

repo_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
sys.path.append(repo_root)

from alpha_C.analysis import plot_accretion_comparison

paths = [
    "/home/jipdebuck/results_0.1/results_0.1.npz",
    "/home/jipdebuck/results_1/results_1.npz",
    "/home/jipdebuck/results_10/results_10.npz",
]

initial_masses = [0.1, 1, 10]

plot_accretion_comparison(paths, initial_masses, out_dir="/home/jipdebuck/results_10/", font_TNR=True, t_max=100)
