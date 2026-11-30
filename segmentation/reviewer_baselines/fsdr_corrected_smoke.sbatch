#!/bin/bash
#SBATCH --job-name=fsdr192_smoke
#SBATCH --output=slurm/fsdr_corrected/smoke_%j.out
#SBATCH --error=slurm/fsdr_corrected/smoke_%j.err
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=16
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --mem=100G
#SBATCH --time=02:00:00
#SBATCH --partition=gpu-vram-94gb
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=shashank.agnihotri@uni-mannheim.de
#SBATCH --gres-flags=disable-binding
#SBATCH --no-requeue

set -eo pipefail
cd /ceph/sagnihot/projects/InternImage/segmentation
source /ceph/sagnihot/miniconda3/etc/profile.d/conda.sh
conda activate internimage
set -u

mkdir -p slurm/fsdr_corrected work_dirs/reviewer_baselines_corrected/fsdr

python ops_cuda_rebuttal/validate_cuda_extensions.py \
    --expected-root /ceph/sagnihot/miniconda3/envs/internimage/lib/python3.9/site-packages \
    --expected-capability 9.0

python -W ignore reviewer_baselines/fsdr_smoke.py
