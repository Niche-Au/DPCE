#!/bin/bash
#SBATCH --job-name=dpce-md
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=dpce-md-%j.out
#
# Job submission for a production run.
#
#   sbatch scripts/submit_md.slurm graph-compress 200
#
# ---------------------------------------------------------------------------------
# THE FIVE --SBATCH LINES ABOVE ARE PLACEHOLDERS.  Partition names, the --gres syntax
# and the account line differ on every cluster; fix those first.  Nothing below them
# needs touching.
# ---------------------------------------------------------------------------------
#
# Two things must be set for the job, and both are machine-specific:
#
#   DPCE_ENV    the Python environment with openmm + OpenMMDeepmdPlugin + deepmd-kit
#               + torch.  If the cluster ships these as a module, `module load` it here
#               instead and leave DPCE_ENV unset.
#   DPCE_ARCH   must match the card you asked for in --gres.  A module compiled for the
#               wrong architecture fails at load with a clear CUDA error, but a job that
#               silently ran on the wrong arch would just be slow.
#
# Use `--constraint` or a partition name to make sure the card matches DPCE_ARCH.
#
# For a single machine with no scheduler (a workstation, a rented GPU box), skip this
# file entirely and use:
#
#   nohup bash scripts/run_production.sh graph-compress 200 > md.out 2>&1 &
#
set -e
PKG=$(cd "$(dirname "$0")/.." && pwd)

export DPCE_ENV=${DPCE_ENV:-/path/to/conda/env}
export DPCE_ARCH=${DPCE_ARCH:-sm_70}
export DPCE_FP=${DPCE_FP:-double}
# Do NOT set DPCE_GPU here.  The scheduler has already put the devices this job owns
# into CUDA_VISIBLE_DEVICES, and scripts/env.sh respects that when DPCE_GPU is unset.

TAG=${1:?usage: sbatch submit_md.slurm <tag> <ps>}
PS=${2:?usage: sbatch submit_md.slurm <tag> <ps>}

echo "job ${SLURM_JOB_ID:-local} on $(hostname)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"

bash "$PKG/scripts/run_production.sh" "$TAG" "$PS"
