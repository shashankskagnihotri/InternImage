#!/bin/bash
#SBATCH --job-name=reviewer_prepare_gta
#SBATCH --output=slurm/reviewer_baselines/prepare_gta_%j.out
#SBATCH --error=slurm/reviewer_baselines/prepare_gta_%j.err
#SBATCH --cpus-per-task=16
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=shashank.agnihotri@uni-mannheim.de

set -eo pipefail
cd /ceph/sagnihot/projects/InternImage/segmentation
source /ceph/sagnihot/miniconda3/etc/profile.d/conda.sh
conda activate internimage
set -u
python -m reviewer_baselines.prepare_gta --wait --poll-seconds 120
