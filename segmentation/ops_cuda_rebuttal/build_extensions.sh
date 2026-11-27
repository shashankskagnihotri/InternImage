#!/bin/bash
#SBATCH --job-name=internimage_build_cuda_extensions
#SBATCH --output=slurm/wacv_rebuttal/extension_validation/build_%j.out
#SBATCH --error=slurm/wacv_rebuttal/extension_validation/build_%j.err
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00

set -eo pipefail
cd /ceph/sagnihot/projects/InternImage/segmentation
source /ceph/sagnihot/miniconda3/etc/profile.d/conda.sh
conda activate internimage
set -u

PROJECT=/ceph/sagnihot/projects/InternImage/segmentation
RUN_ROOT=$PROJECT/ops_cuda_rebuttal/candidates/build_${SLURM_JOB_ID}
TOOLKIT_PREFIX=$PROJECT/ops_cuda_rebuttal/toolkit_cuda_12_4
CUDA_ROOT=$TOOLKIT_PREFIX/cuda-home

test -s "$TOOLKIT_PREFIX/toolkit_ready.txt"
test -x "$CUDA_ROOT/bin/nvcc"
test -r "$CUDA_ROOT/include/cuda_runtime.h"
test -r "$CUDA_ROOT/include/cusparse.h"
test -r "$CUDA_ROOT/include/cccl/nv/target"

mkdir -p "$RUN_ROOT/dcnv3"
cp -a "$PROJECT/ops_cuda_rebuttal/source/mmcv-1.6.2" "$RUN_ROOT/mmcv-1.6.2"
cp -a "$PROJECT/ops_dcnv3/setup.py" "$RUN_ROOT/dcnv3/"
cp -a "$PROJECT/ops_dcnv3/functions" "$RUN_ROOT/dcnv3/"
cp -a "$PROJECT/ops_dcnv3/modules" "$RUN_ROOT/dcnv3/"
cp -a "$PROJECT/ops_dcnv3/src" "$RUN_ROOT/dcnv3/"

export CUDA_HOME=$CUDA_ROOT
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
export CPATH=$CUDA_HOME/include/cccl${CPATH:+:$CPATH}
export CC=$TOOLKIT_PREFIX/bin/x86_64-conda-linux-gnu-gcc
export CXX=$TOOLKIT_PREFIX/bin/x86_64-conda-linux-gnu-g++
export FORCE_CUDA=1
export MAX_JOBS=$SLURM_CPUS_PER_TASK
export MMCV_WITH_OPS=1
export TORCH_CUDA_ARCH_LIST='8.6;9.0'

TORCH_INCLUDE=$CONDA_PREFIX/lib/python3.9/site-packages/torch/include
"$CUDA_ROOT/bin/nvcc" -c "$PROJECT/ops_cuda_rebuttal/cuda_header_smoke.cu" \
    -o "$RUN_ROOT/cuda_header_smoke.o" \
    -I"$TORCH_INCLUDE" -I"$TORCH_INCLUDE/torch/csrc/api/include" \
    -I"$CUDA_ROOT/include" -I"$CUDA_ROOT/include/cccl" \
    -I"$CONDA_PREFIX/include/python3.9" \
    -std=c++17 -ccbin "$CC" \
    -gencode=arch=compute_86,code=sm_86 \
    -gencode=arch=compute_90,code=sm_90

cd "$RUN_ROOT/mmcv-1.6.2"
python setup.py build_ext --inplace

cd "$RUN_ROOT/dcnv3"
python setup.py build_ext --inplace

mmcv_binaries=("$RUN_ROOT"/mmcv-1.6.2/mmcv/_ext*.so)
dcnv3_binaries=("$RUN_ROOT"/dcnv3/DCNv3*.so)
if [ ${#mmcv_binaries[@]} -ne 1 ] || [ ! -f "${mmcv_binaries[0]}" ]; then
    echo "Expected exactly one MMCV extension" >&2
    exit 1
fi
if [ ${#dcnv3_binaries[@]} -ne 1 ] || [ ! -f "${dcnv3_binaries[0]}" ]; then
    echo "Expected exactly one DCNv3 extension" >&2
    exit 1
fi

for binary in "${mmcv_binaries[0]}" "${dcnv3_binaries[0]}"; do
    architecture_file=$binary.architectures.txt
    /usr/local/cuda/bin/cuobjdump --list-elf "$binary" > "$architecture_file"
    grep -q 'sm_86' "$architecture_file"
    grep -q 'sm_90' "$architecture_file"
done

sha256sum "${dcnv3_binaries[0]}" "${mmcv_binaries[0]}" \
    > "$RUN_ROOT/built.sha256"
printf 'build_job=%s\nnode=%s\n' "$SLURM_JOB_ID" "$SLURMD_NODENAME" \
    > "$RUN_ROOT/build_info.txt"
echo "Built static sm86/sm90 candidate: $RUN_ROOT"
