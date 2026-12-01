#!/usr/bin/env bash
# Download what the runs need, all on the shared disk (visible from every node):
#   1. the EvaOmni dataset, only test_file.json + resized_video/ (rawvideo/ is not used)
#        -> <repo>/data/
#   2. Qwen3-Omni-30B-A3B-Instruct at the pinned revision of custom/run_qwen_omni.py (~60 GB)
#        -> /nfs/data_lambda/enegrini/.cache/huggingface (HF_HOME, as in run_qwen_omni.py)
# Uses the `hf` CLI of av_env (create it first: custom/env/create_av_env_exact.sh).
# Safe to run again: files already downloaded are skipped, interrupted ones resume.
#
# Usage, from tmux on any node:   bash custom/env/download_data_and_model.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
CONDA_ROOT="${CONDA_ROOT:-/nfs/data_lambda/enegrini/miniconda3}"
HF="$CONDA_ROOT/envs/av_env/bin/hf"
export HF_HOME="${HF_HOME:-$(dirname "$REPO")/.cache/huggingface}"
export TMPDIR="$(dirname "$REPO")/tmp"   # home disk: 10 GB quota
mkdir -p "$HF_HOME" "$TMPDIR"
REVISION="$(sed -n 's/^MODEL_REVISION = "\(.*\)"/\1/p' "$REPO/custom/run_qwen_omni.py")"
MODEL="$(sed -n 's/^MODEL_ID = "\(.*\)"/\1/p' "$REPO/custom/run_qwen_omni.py")"

# The cluster's connection drops now and then (SSLError, "Connection interrupted"):
# each download is retried until it succeeds; finished files are skipped and the
# parts already downloaded are kept, so a retry continues where it stopped.
export HF_HUB_DOWNLOAD_TIMEOUT=60 HF_HUB_ETAG_TIMEOUT=60
retry() {
    local attempt
    for attempt in $(seq 1 50); do
        "$@" && return 0
        echo "!! download interrupted (attempt $attempt/50), retrying in 30 s"
        sleep 30
    done
    echo "!! giving up after 50 attempts"; return 1
}

echo "== dataset -> $REPO/data"
retry "$HF" download VisionXLab/EvaOmni-Dataset --repo-type dataset \
    --include "test_file.json" "resized_video/*" --local-dir "$REPO/data"

echo "== model $MODEL @ $REVISION -> $HF_HOME"
retry "$HF" download "$MODEL" --revision "$REVISION"

echo "== check"
echo "questions file: $(ls -la "$REPO/data/test_file.json")"
echo "videos:         $(ls "$REPO/data/resized_video" | wc -l) files, $(du -sh "$REPO/data/resized_video" | cut -f1)"
echo "model cache:    $(du -sh "$HF_HOME/hub" | cut -f1)"
