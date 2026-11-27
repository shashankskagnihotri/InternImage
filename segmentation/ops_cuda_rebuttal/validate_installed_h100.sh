#!/bin/bash
#SBATCH --job-name=internimage_validate_installed_h100
#SBATCH --output=slurm/wacv_rebuttal/validate_installed_h100_%j.out
#SBATCH --error=slurm/wacv_rebuttal/validate_installed_h100_%j.err
#SBATCH --partition=gpu-vram-94gb
#SBATCH --nodelist=dws-13
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --gres-flags=disable-binding
#SBATCH --cpus-per-task=2
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --mem=10G
#SBATCH --time=00:15:00

set -eo pipefail
cd /ceph/sagnihot/projects/InternImage/segmentation
source /ceph/sagnihot/miniconda3/etc/profile.d/conda.sh
conda activate internimage
set -u

python ops_cuda_rebuttal/validate_cuda_extensions.py \
    --expected-root /ceph/sagnihot/miniconda3/envs/internimage/lib/python3.9/site-packages \
    --expected-capability 9.0
