#!/bin/bash
#SBATCH --job-name=collect_internimage_rebuttal_results
#SBATCH --output=slurm/wacv_rebuttal/collect_rebuttal_results_%j.out
#SBATCH --error=slurm/wacv_rebuttal/collect_rebuttal_results_%j.err
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00

set -eo pipefail
cd /ceph/sagnihot/projects/InternImage/segmentation
source /ceph/sagnihot/miniconda3/etc/profile.d/conda.sh
conda activate internimage
set -u

python collect_rebuttal_results.py
