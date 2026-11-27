#!/bin/bash
#SBATCH --job-name=internimage_prepare_cuda_12_4
#SBATCH --output=slurm/wacv_rebuttal/extension_validation/toolkit_%j.out
#SBATCH --error=slurm/wacv_rebuttal/extension_validation/toolkit_%j.err
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00

set -euo pipefail
cd /ceph/sagnihot/projects/InternImage/segmentation

PROJECT=/ceph/sagnihot/projects/InternImage/segmentation
TOOLKIT_PREFIX=$PROJECT/ops_cuda_rebuttal/toolkit_cuda_12_4
CUDA_HOME_DIR=$TOOLKIT_PREFIX/cuda-home
CONDA=/ceph/sagnihot/miniconda3/bin/conda

"$CONDA" create --yes --prefix "$TOOLKIT_PREFIX" --override-channels \
    --channel nvidia --channel conda-forge \
    'cuda-compiler=12.4' 'cuda-libraries-dev=12.4' \
    'gcc_linux-64=11' 'gxx_linux-64=11'

CUDA_TARGET=$TOOLKIT_PREFIX/targets/x86_64-linux
test -x "$TOOLKIT_PREFIX/bin/nvcc"
test -x "$TOOLKIT_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
test -x "$TOOLKIT_PREFIX/bin/x86_64-conda-linux-gnu-g++"
test -r "$CUDA_TARGET/include/cuda_runtime.h"
test -r "$CUDA_TARGET/include/cusparse.h"
test -r "$CUDA_TARGET/include/cccl/nv/target"
test -e "$CUDA_TARGET/lib/libcudart.so"

mkdir -p "$CUDA_HOME_DIR"
ln -sfn "$TOOLKIT_PREFIX/bin" "$CUDA_HOME_DIR/bin"
ln -sfn "$CUDA_TARGET/include" "$CUDA_HOME_DIR/include"
ln -sfn "$CUDA_TARGET/lib" "$CUDA_HOME_DIR/lib64"
if [ -d "$TOOLKIT_PREFIX/nvvm" ]; then
    ln -sfn "$TOOLKIT_PREFIX/nvvm" "$CUDA_HOME_DIR/nvvm"
fi

"$CUDA_HOME_DIR/bin/nvcc" --version
"$TOOLKIT_PREFIX/bin/x86_64-conda-linux-gnu-g++" --version | head -n 1
"$CONDA" list --prefix "$TOOLKIT_PREFIX" --explicit \
    > "$TOOLKIT_PREFIX/toolkit_packages.txt"
date --iso-8601=seconds > "$TOOLKIT_PREFIX/toolkit_ready.txt"
echo "CUDA 12.4 toolkit ready: $CUDA_HOME_DIR"
