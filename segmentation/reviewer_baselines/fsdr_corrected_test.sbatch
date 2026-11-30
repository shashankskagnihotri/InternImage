#!/bin/bash
#SBATCH --job-name=fsdr192_test
#SBATCH --output=slurm/fsdr_corrected/test_%A_%a.out
#SBATCH --error=slurm/fsdr_corrected/test_%A_%a.err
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
seed="${SLURM_ARRAY_TASK_ID}"
config="configs/reviewer_baselines/fsdr_internimage_h.py"
training_dir="/ceph/sagnihot/projects/InternImage/segmentation/work_dirs/reviewer_baselines_corrected/fsdr/seed_${seed}"
checkpoint_path="${training_dir}/latest.pth"
mkdir -p slurm/fsdr_corrected

if [[ ! -f "${checkpoint_path}" ]]; then
    echo "Missing corrected checkpoint ${checkpoint_path}."
    exit 1
fi
target=$(readlink -f "${checkpoint_path}")
case "${target}" in
    "${training_dir}/iter_80000.pth") ;;
    *)
        echo "Refusing to test seed ${seed}: latest is ${target}, not the corrected iter_80000."
        exit 1
        ;;
esac
case "${target}" in
    *"/work_dirs/reviewer_baselines/fsdr/"*)
        echo "Refusing an old FSDR checkpoint: ${target}"
        exit 1
        ;;
esac

for sparsity in "${sparsities[@]}"; do
    out_dir="/ceph/sagnihot/projects/InternImage/segmentation/work_dirs/testing_reviewer_baselines_corrected/fsdr/seed_${seed}/sparsity_${sparsity}"
    if [[ -f "${out_dir}/post_validation_results.csv" ]]; then
        echo "skip corrected fsdr seed ${seed} sparsity ${sparsity}"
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
