#!/bin/bash
#SBATCH --job-name=internimage_validate_cuda_h100
#SBATCH --output=slurm/wacv_rebuttal/extension_validation/h100_%j.out
#SBATCH --error=slurm/wacv_rebuttal/extension_validation/h100_%j.err
#SBATCH --partition=gpu-vram-94gb
#SBATCH --nodelist=dws-12
#SBATCH --gres=gpu:1
#SBATCH --gres-flags=disable-binding
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00

set -eo pipefail
cd /ceph/sagnihot/projects/InternImage/segmentation
source /ceph/sagnihot/miniconda3/etc/profile.d/conda.sh
conda activate internimage
set -u

: "${BUILD_JOB_ID:?BUILD_JOB_ID must be exported by sbatch}"
PROJECT=/ceph/sagnihot/projects/InternImage/segmentation
RUN_ROOT=$PROJECT/ops_cuda_rebuttal/candidates/build_${BUILD_JOB_ID}

test -s "$RUN_ROOT/built.sha256"
export PYTHONPATH=$RUN_ROOT/dcnv3:$RUN_ROOT/mmcv-1.6.2:$PROJECT
python "$PROJECT/ops_cuda_rebuttal/validate_cuda_extensions.py" \
    --expected-root "$RUN_ROOT" --expected-capability 9.0

mmcv_binaries=("$RUN_ROOT"/mmcv-1.6.2/mmcv/_ext*.so)
dcnv3_binaries=("$RUN_ROOT"/dcnv3/DCNv3*.so)
sha256sum "${dcnv3_binaries[0]}" "${mmcv_binaries[0]}" \
    > "$RUN_ROOT/validated_sm90.sha256"
cmp "$RUN_ROOT/built.sha256" "$RUN_ROOT/validated_sm90.sha256"
echo "Validated sm90 candidate: $RUN_ROOT"
