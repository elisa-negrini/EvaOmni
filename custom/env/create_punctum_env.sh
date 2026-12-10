#!/usr/bin/env bash
# Conda env "punctumomni" for PunctumOmni's own evaluation code (github.com/abdurad/PunctumOmni,
# cloned at /nfs/data_lambda/enegrini/PunctumOmni): its pins (evaluation/requirements-qwen.txt:
# torch 2.7.1, transformers 5.8.0, qwen-omni-utils 0.0.9) clash with av_env, hence a separate env.
# torch comes from the cu128 index: the default PyPI wheel (cu126) has no kernels for the
# RTX PRO 6000 Blackwell (sm_120) of the coruscant partition.
# Everything (env, pip cache, temp files) stays under /nfs/data_lambda/enegrini.
#
# Usage, from tmux on any node:   bash custom/env/create_punctum_env.sh
set -euo pipefail
DATA=/nfs/data_lambda/enegrini
CONDA_ROOT="${CONDA_ROOT:-$DATA/miniconda3}"
ENV="$CONDA_ROOT/envs/punctumomni"
PUNCTUM="$DATA/PunctumOmni"
export PIP_CACHE_DIR="$DATA/.cache/pip" TMPDIR="$DATA/tmp" CONDA_PKGS_DIRS="$CONDA_ROOT/pkgs"
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"

# conda-forge only, as for av_env: --override-channels keeps conda away from the Anaconda channels,
# whose Terms of Service cannot be accepted in a non-interactive script. ffmpeg brings ffprobe,
# which PunctumOmni's video reader calls.
[ -x "$ENV/bin/python" ] || "$CONDA_ROOT/bin/conda" create -y -p "$ENV" --override-channels -c conda-forge python=3.11 ffmpeg
PIP="$ENV/bin/python -m pip"
$PIP install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
$PIP install -r "$PUNCTUM/evaluation/requirements-qwen.txt"

echo "== check"
"$ENV/bin/python" - <<'EOF'
import torch, transformers, qwen_omni_utils
print("torch", torch.__version__, "cuda", torch.version.cuda, "arch list", torch.cuda.get_arch_list())
print("transformers", transformers.__version__)
print("Qwen3OmniMoeForConditionalGeneration" in dir(transformers))
EOF
ls "$ENV/bin/ffmpeg" "$ENV/bin/ffprobe"
