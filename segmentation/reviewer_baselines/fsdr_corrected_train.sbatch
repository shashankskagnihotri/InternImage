#!/bin/bash
#SBATCH --job-name=fsdr192_train
#SBATCH --output=slurm/fsdr_corrected/train_%A_%a.out
#SBATCH --error=slurm/fsdr_corrected/train_%A_%a.err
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

seed="${SLURM_ARRAY_TASK_ID}"
config="configs/reviewer_baselines/fsdr_internimage_h.py"
work_dir="/ceph/sagnihot/projects/InternImage/segmentation/work_dirs/reviewer_baselines_corrected/fsdr/seed_${seed}"
mkdir -p "${work_dir}" slurm/fsdr_corrected

if ! grep -q 'in_chans=192' "${config}"; then
    echo "Refusing to train: ${config} is not the 192-channel FSDR config."
    date -Is > "${work_dir}/deterministic_failure"
    exit 1
fi

if [[ -e "${work_dir}/latest.pth" ]]; then
    target=$(readlink -f "${work_dir}/latest.pth")
    case "${target}" in
        "${work_dir}"/*) ;;
        *)
            echo "Refusing checkpoint outside ${work_dir}: ${target}"
            date -Is > "${work_dir}/deterministic_failure"
            exit 1
            ;;
    esac
    case "${target}" in
        *"/work_dirs/reviewer_baselines/fsdr/"*)
            echo "Refusing an old FSDR checkpoint: ${target}"
            date -Is > "${work_dir}/deterministic_failure"
            exit 1
            ;;
    esac
fi

set +e
python -W ignore train.py "${config}" \
    --work-dir "${work_dir}" \
    --seed "${seed}" --deterministic \
    --preprocessing baseline \
    --sparsity 0 \
    --depth 0 \
    --auto-resume \
    --no-validate \
    --skip-post-validation \
    --cfg-options data.workers_per_gpu=8
status=$?
set -e
if [[ "${status}" -ne 0 ]]; then
    err_file="slurm/fsdr_corrected/train_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
    if [[ -f "${err_file}" ]] && grep -q 'Traceback (most recent call last)' "${err_file}"; then
        date -Is > "${work_dir}/deterministic_failure"
    fi
    exit "${status}"
fi
