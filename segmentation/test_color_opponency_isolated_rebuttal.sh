#!/bin/bash
#SBATCH --job-name=testing_internimage_h_mask2former_co_isolated_rebuttal
#SBATCH --output=slurm/wacv_rebuttal/testing_internimage_h_mask2former_co_isolated_rebuttal_%J_%j_%a.out
#SBATCH --error=slurm/wacv_rebuttal/testing_internimage_h_mask2former_co_isolated_rebuttal_%J_%j_%a.err
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=32
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --partition=gpu-vram-94gb
#SBATCH --array=0-2
#SBATCH --mail-type=ALL
#SBATCH --mail-user=shashank.agnihotri@uni-mannheim.de
#SBATCH --gres-flags=disable-binding

set -eo pipefail
cd /ceph/sagnihot/projects/InternImage/segmentation
source /ceph/sagnihot/miniconda3/etc/profile.d/conda.sh
conda activate internimage
set -u

python ops_cuda_rebuttal/validate_cuda_extensions.py \
    --expected-root /ceph/sagnihot/miniconda3/envs/internimage/lib/python3.9/site-packages \
    --expected-capability 9.0

CONFIG="configs/cityscapes/mask2former_internimage_h_1024x1024_80k_mapillary2cityscapes.py"

seeds=(0 1 2)
preprocessings=("color_opponency")
sparsities=(0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9)

seed=${seeds[$SLURM_ARRAY_TASK_ID % ${#seeds[@]}]}
preprocessing=${preprocessings[$SLURM_ARRAY_TASK_ID / ${#seeds[@]}]}

training_dir="/ceph/sagnihot/projects/InternImage/segmentation/work_dirs/preprocessing/${preprocessing}_isolated/seed_${seed}"

shopt -s nullglob
checkpoints=("${training_dir}"/best_mIoU_iter_*.pth)

if [[ ${#checkpoints[@]} -ne 1 ]]; then
    echo "Expected exactly one best checkpoint in ${training_dir}, found ${#checkpoints[@]}."
    exit 1
fi

checkpoint_path=${checkpoints[0]}

for sparsity in "${sparsities[@]}"; do
    python -W ignore train.py "$CONFIG" \
        --work-dir "/ceph/sagnihot/projects/InternImage/segmentation/work_dirs/testing_preprocessing_with_sparsity/color_opponency_isolated/seed_${seed}/sparsity_${sparsity}" \
        --seed "$seed" --deterministic \
        --preprocessing "$preprocessing" \
        --depth 0 \
        --sparsity "$sparsity" \
        --test-only \
        --checkpoint-path "$checkpoint_path" \
        --cfg-options data.workers_per_gpu=32 sparsity="$sparsity"
done
