#!/bin/bash
#SBATCH --job-name=eed_mild_cityscapes
#SBATCH --output=slurm/reviewer_baselines/eed_mild_%A_%a.out
#SBATCH --error=slurm/reviewer_baselines/eed_mild_%A_%a.err
#SBATCH --cpus-per-task=8
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --mem=32G
#SBATCH --time=4-23:00:00
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=shashank.agnihotri@uni-mannheim.de
#SBATCH --no-requeue

set -eo pipefail
cd /ceph/sagnihot/projects/InternImage/segmentation
source /ceph/sagnihot/miniconda3/etc/profile.d/conda.sh
conda activate internimage
set -u

if ! python -m reviewer_baselines.run_eed \
    --shard "${SLURM_ARRAY_TASK_ID}" \
    --num-shards "${NUM_SHARDS}"
then
    mkdir -p /ceph/sagnihot/datasets/cityscapes_eed_mild/shards
    date -Is > "/ceph/sagnihot/datasets/cityscapes_eed_mild/shards/shard_$(printf '%03d' "${SLURM_ARRAY_TASK_ID}").failed"
    exit 1
fi
