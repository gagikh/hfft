#!/bin/bash

#SBATCH --job-name=hfft
#SBATCH --partition=research
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --output=logs/hfft_%j.log

# Lives in ~/hfft on the cluster (copied once, see sh/cluster/README.md); sh/remote_run.sh submits it.
# sbatch submit.sh <binary> [args...]
# sbatch submit.sh test_unit_tests

cd "$SLURM_SUBMIT_DIR"
export QT_QPA_PLATFORM=offscreen   # no display on the compute nodes
# cuFFT / NPP (ibot) and Qt5 (flowr_root) from the shared conda envs, as in ~/.bashrc, so the
# job does not depend on the environment it was submitted from
export LD_LIBRARY_PATH=$SLURM_SUBMIT_DIR/lib-cu13:/mnt/weka/shared-cache/miniforge3/envs/ibot/lib:/mnt/weka/shared-cache/miniforge3/envs/flowr_root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
echo "node: $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
ldd --version | head -1
missing=$(ldd ./"$1" | grep "not found")
if [ -n "$missing" ]; then
    echo "missing libraries:"
    echo "$missing"
    exit 1
fi
echo "--- ./$*"
./"$@"
echo "--- exit code $?"
# The binary is not needed after the last job that runs it (sh/remote_run.sh names the jobs after
# the binary; a binary submitted by hand under another job name is kept)
if [ "$SLURM_JOB_NAME" = "$1" ] && [ -z "$(squeue -h -u "$USER" -n "$1" -o %i | grep -vx "$SLURM_JOB_ID")" ]; then
    rm -f "./$1"
fi
