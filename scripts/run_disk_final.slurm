#!/bin/bash
#SBATCH --account=strw
#SBATCH --partition=cpu-zen4
#SBATCH --job-name=disk_fragmentation_final
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --hint=nomultithread
#SBATCH --mem=16G
#SBATCH --time=7-00:00:00
#SBATCH --output=disk_fragmentation_final_%j.log

set -e
cd "$SLURM_SUBMIT_DIR"

# ALICE AMUSE environment
module load AMUSE/2025.2.0
export LD_LIBRARY_PATH=/easybuild/software/AMUSE/2025.2.0/lib:${LD_LIBRARY_PATH:-}
export OMPI_MCA_rmaps_base_oversubscribe=1
export OMPI_MCA_btl=self,vader,tcp
export OMP_PLACES=cores
export OMP_PROC_BIND=spread
export OPENBLAS_NUM_THREADS=1

# Initial conditions (mass in solar masses, radii in AU, time in years)
# Override the mass at submission with: sbatch run_disk.slurm 0.02
MDISK=${1:-0.01}
NDISK=100000
RIN=1
ROUT=5
SINK_RADIUS=0.5
TEND=1000

# Numerical and thermal parameters
THREADS=28
DT_FI=0.001
DT_BRIDGE=0.005
TEMPERATURE_1AU=311
BETA=10

# Output and diagnostics
OUTPUT_DT=0.1
ENERGY_DT=1
SNAPSHOT_DT=1
CHECKPOINT_MINUTES=30
OUT=${2:-production_final_${NDISK}_m${MDISK}_${TEND}yr}

# Optional third argument: --resume (requires an existing checkpoint)
RESUME=()
if [[ ${3:-} == --resume ]]; then
    RESUME=(--resume)
fi

python -u disk_fragmentation_final.py \
    --ndisk "$NDISK" \
    --mdisk "$MDISK" \
    --rin "$RIN" \
    --rout "$ROUT" \
    --sink-radius "$SINK_RADIUS" \
    --tend "$TEND" \
    --dt "$DT_FI" \
    --bridge-dt "$DT_BRIDGE" \
    --threads "$THREADS" \
    --thermal irradiated \
    --temperature-1au "$TEMPERATURE_1AU" \
    --beta "$BETA" \
    --output-dt "$OUTPUT_DT" \
    --energy-dt "$ENERGY_DT" \
    --snapshot-dt "$SNAPSHOT_DT" \
    --checkpoint-minutes "$CHECKPOINT_MINUTES" \
    --no-live-plots \
    --out "$OUT" \
    "${RESUME[@]}"
