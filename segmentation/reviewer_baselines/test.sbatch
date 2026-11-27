#!/bin/bash
#SBATCH --job-name=reviewer_test
#SBATCH --output=slurm/reviewer_baselines/test_%A_%a.out
#SBATCH --error=slurm/reviewer_baselines/test_%A_%a.err
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=16
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --partition=gpu-vram-94gb
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=shashank.agnihotri@uni-mannheim.de
#SBATCH --gres-flags=disable-binding
#SBATCH --no-requeue

set -eo pipefail
cd /ceph/sagnihot/projects/InternImage/segmentation
source /ceph/sagnihot/miniconda3/etc/profile.d/conda.sh
conda activate internimage
set -u

python ops_cuda_rebuttal/validate_cuda_extensions.py \
    --expected-root /ceph/sagnihot/miniconda3/envs/internimage/lib/python3.9/site-packages \
    --expected-capability 9.0 \
    --expected-capability 8.9 \
    --expected-capability 8.6

sparsities=(0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9)
method="${METHOD:?}"
seed="${SLURM_ARRAY_TASK_ID}"
config="configs/reviewer_baselines/${method}_internimage_h.py"
training_dir="/ceph/sagnihot/projects/InternImage/segmentation/work_dirs/reviewer_baselines/${method}/seed_${seed}"

if [[ "${method}" == "eed" ]]; then
    shopt -s nullglob
    checkpoints=("${training_dir}"/best_mIoU_iter_*.pth)
    if [[ ${#checkpoints[@]} -ne 1 ]]; then
        echo "Expected one best checkpoint in ${training_dir}, found ${#checkpoints[@]}."
        exit 1
    fi
    checkpoint_path="${checkpoints[0]}"
else
    checkpoint_path="${training_dir}/latest.pth"
    if [[ ! -f "${checkpoint_path}" ]]; then
        echo "Missing last checkpoint ${checkpoint_path}."
        exit 1
    fi
    target=$(readlink -f "${checkpoint_path}")
    if [[ "${target}" != *iter_80000.pth ]]; then
        echo "Refusing to test ${method} seed ${seed}: latest is ${target}, not iter_80000."
        exit 1
    fi
fi

for sparsity in "${sparsities[@]}"; do
    out_dir="/ceph/sagnihot/projects/InternImage/segmentation/work_dirs/testing_reviewer_baselines/${method}/seed_${seed}/sparsity_${sparsity}"
    if [[ -f "${out_dir}/post_validation_results.csv" ]]; then
        echo "skip ${method} seed ${seed} sparsity ${sparsity}"
        continue
    fi
    python -W ignore train.py "${config}" \
        --work-dir "${out_dir}" \
        --seed "${seed}" --deterministic \
        --preprocessing baseline \
        --depth 0 \
        --sparsity "${sparsity}" \
        --test-only \
        --checkpoint-path "${checkpoint_path}" \
        --cfg-options data.workers_per_gpu=8 sparsity="${sparsity}"
done
