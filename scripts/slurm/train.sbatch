#!/bin/bash
# Run a training script on one node of a Slurm cluster. From the repository root:
#   sbatch --account=<account> --partition=<partition> --job-name=tower_sac \
#       scripts/slurm/train.sbatch scripts/train_sac.py --config configs/sac.yaml
# The run goes to $RUNS/<job name>_<job id>. Set RUNS and VENV in the environment to use a scratch disk.
#SBATCH --job-name=tower
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --time=14:00:00
#SBATCH --output=%x_%j.log

set -e
cd "$SLURM_SUBMIT_DIR"
RUNS=${RUNS:-runs}
VENV=${VENV:-.venv}

module load python 2>/dev/null || true
if [ ! -x "$VENV/bin/python" ]; then
    python3 -m venv "$VENV"
    "$VENV/bin/pip" install -q -e .
fi
"$VENV/bin/python" scripts/fetch_assets.py

"$VENV/bin/python" -u "$@" --out "$RUNS/${SLURM_JOB_NAME}_$SLURM_JOB_ID"
