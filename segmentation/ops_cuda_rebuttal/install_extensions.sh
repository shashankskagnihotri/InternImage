#!/bin/bash
#SBATCH --job-name=internimage_install_cuda_extensions
#SBATCH --output=slurm/wacv_rebuttal/extension_validation/install_%j.out
#SBATCH --error=slurm/wacv_rebuttal/extension_validation/install_%j.err
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00

set -euo pipefail
: "${BUILD_JOB_ID:?BUILD_JOB_ID must be exported by sbatch}"

PROJECT=/ceph/sagnihot/projects/InternImage/segmentation
RUN_ROOT=$PROJECT/ops_cuda_rebuttal/candidates/build_${BUILD_JOB_ID}
SITE_PACKAGES=/ceph/sagnihot/miniconda3/envs/internimage/lib/python3.9/site-packages
BACKUP=$PROJECT/ops_cuda_rebuttal/backups/install_${SLURM_JOB_ID}

test -s "$RUN_ROOT/validated_sm86.sha256"
test -s "$RUN_ROOT/validated_sm90.sha256"
cmp "$RUN_ROOT/built.sha256" "$RUN_ROOT/validated_sm86.sha256"
cmp "$RUN_ROOT/validated_sm86.sha256" "$RUN_ROOT/validated_sm90.sha256"

mmcv_candidates=("$RUN_ROOT"/mmcv-1.6.2/mmcv/_ext*.so)
dcnv3_candidates=("$RUN_ROOT"/dcnv3/DCNv3*.so)
test ${#mmcv_candidates[@]} -eq 1
test ${#dcnv3_candidates[@]} -eq 1

mmcv_target=$SITE_PACKAGES/mmcv/_ext.cpython-39-x86_64-linux-gnu.so
dcnv3_target=$SITE_PACKAGES/DCNv3.cpython-39-x86_64-linux-gnu.so
mkdir -p "$BACKUP"
cp -a "$mmcv_target" "$BACKUP/"
cp -a "$dcnv3_target" "$BACKUP/"

install -m 0755 "${mmcv_candidates[0]}" "$mmcv_target.new"
install -m 0755 "${dcnv3_candidates[0]}" "$dcnv3_target.new"
mv "$mmcv_target.new" "$mmcv_target"
mv "$dcnv3_target.new" "$dcnv3_target"

sha256sum "$dcnv3_target" "$mmcv_target" > "$BACKUP/installed.sha256"
sed "s|$RUN_ROOT|$SITE_PACKAGES|" "$RUN_ROOT/validated_sm86.sha256" \
    | sed 's|/mmcv-1.6.2/mmcv/|/mmcv/|' \
    | sed 's|/dcnv3/|/|' > "$BACKUP/expected.sha256"
cmp "$BACKUP/installed.sha256" "$BACKUP/expected.sha256"
echo "Installed validated CUDA extensions; originals backed up in $BACKUP"
