#!/usr/bin/env bash
# Recreate av_env EXACTLY as it was on coruscant on 2026-11-20 (the env of every run so far).
#   av_env_conda.txt  conda list --explicit --md5: Python 3.12.13 and ffmpeg 9.0.2
#                     (conda-forge), with every build pinned; no solver involved
#   av_env_pip.txt    pip freeze: all 230 Python packages at their exact versions
#                     (vllm 0.17.1, torch 2.10.0+cu128, transformers 4.57.6, numpy 2.2.6,
#                     qwen-omni-utils 0.0.9, librosa 0.11.0, flash_attn wheel by URL, ...)
# The older create_av_env.sh gives the same main versions, but leaves the dependencies
# of librosa/audioread and the ffmpeg version free.
#
# The env goes on the shared NFS disk, so every node of the cluster sees the same one:
#   $CONDA_ROOT/envs/av_env, CONDA_ROOT default /nfs/data_lambda/enegrini/miniconda3
# If miniconda is not there yet, it is installed there first.
#
# Usage:   bash custom/env/create_av_env_exact.sh      (from any node; the GPU is only
#          needed for the final "cuda ok" check)
# Needs: internet, NVIDIA driver >= 570 (CUDA 12.8 wheels) on the nodes that run the model.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CONDA_ROOT="${CONDA_ROOT:-/nfs/data_lambda/enegrini/miniconda3}"
# The home disk of each node has a 10 GB quota: pip cache, conda packages and temporary
# files go to the shared disk as well (the wheels of torch/vllm/nvidia-* exceed 10 GB).
SCRATCH="$(dirname "$CONDA_ROOT")"
export PIP_CACHE_DIR="$SCRATCH/.cache/pip"
export CONDA_PKGS_DIRS="$CONDA_ROOT/pkgs"
export TMPDIR="$SCRATCH/tmp"
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
if [ ! -f "$CONDA_ROOT/etc/profile.d/conda.sh" ]; then
    echo "Installing miniconda in $CONDA_ROOT"
    INSTALLER="$(mktemp --suffix=.sh)"
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O "$INSTALLER"
    bash "$INSTALLER" -b -p "$CONDA_ROOT"
    rm -f "$INSTALLER"
fi
source "$CONDA_ROOT/etc/profile.d/conda.sh"
# If av_env already exists (e.g. a previous attempt stopped during the pip downloads),
# the conda step is skipped and pip resumes: running the script again is safe.
# To start from scratch: conda env remove -n av_env
if [ -x "$CONDA_ROOT/envs/av_env/bin/python" ]; then
    echo "av_env already exists: skipping conda create, continuing with pip"
else
    # Every package comes from conda-forge: --override-channels keeps conda away from the
    # Anaconda "defaults" channels (otherwise: CondaToSNonInteractiveError on a fresh miniconda).
    conda create -y -n av_env --override-channels -c conda-forge --file "$HERE/av_env_conda.txt"
fi
conda activate av_env
# Unstable network: many resume attempts for large wheels; already downloaded wheels
# are reused from pip's cache when the script is run again.
python -m pip install --resume-retries 50 --timeout 60 -r "$HERE/av_env_pip.txt"
# pip check reports "decord 0.6.0 is not supported on this platform" on the original
# env too: expected, not an error.
python -m pip check || true
python -c "import vllm, torch, transformers, qwen_omni_utils, librosa; print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda ok:', torch.cuda.is_available())"
which ffmpeg
