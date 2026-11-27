#!/bin/bash
#SBATCH --job-name=reviewer_train
#SBATCH --output=slurm/reviewer_baselines/train_%A_%a.out
#SBATCH --error=slurm/reviewer_baselines/train_%A_%a.err
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=16
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --mem=100G
#SBATCH --time=4-23:00:00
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
    --expected-capability 9.0

# METHOD and NO_VALIDATE are set by the submission. The array is one seed.
method="${METHOD:?}"
seed="${SLURM_ARRAY_TASK_ID}"
config="configs/reviewer_baselines/${method}_internimage_h.py"
work_dir="/ceph/sagnihot/projects/InternImage/segmentation/work_dirs/reviewer_baselines/${method}/seed_${seed}"
extra=()
if [[ "${NO_VALIDATE:-0}" == "1" ]]; then
    extra+=(--no-validate)
fi

mkdir -p "${work_dir}"
if ! python -W ignore train.py "${config}" \
    --work-dir "${work_dir}" \
    --seed "${seed}" --deterministic \
    --preprocessing baseline \
    --sparsity 0 \
    --depth 0 \
    --auto-resume \
    --cfg-options data.workers_per_gpu=8 \
    "${extra[@]}"
then
    date -Is > "${work_dir}/deterministic_failure"
    exit 1
fi
