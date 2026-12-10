#!/usr/bin/env bash
# Download Punctum3-Omni-SFT (PunctumOmni, arXiv 2612.05855: Qwen3-Omni-30B-A3B-Instruct after SFT
# to write one evidence interval, then the answer; ~70.5 GB) at a pinned commit of the HF repo
# abdurad/PunctumOmni, into the shared HF cache (HF_HOME, as in run_qwen_omni.py).
# The checkpoint is the subfolder Punctum3-Omni-SFT/ of that repo; its local path is printed at the end.
# Safe to run again: files already downloaded are skipped, interrupted ones resume.
#
# Usage, from tmux on any node:   bash custom/env/download_punctum.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
CONDA_ROOT="${CONDA_ROOT:-/nfs/data_lambda/enegrini/miniconda3}"
HF="$CONDA_ROOT/envs/av_env/bin/hf"
export HF_HOME="${HF_HOME:-$(dirname "$REPO")/.cache/huggingface}"
export TMPDIR="$(dirname "$REPO")/tmp"   # home disk: 10 GB quota
mkdir -p "$HF_HOME" "$TMPDIR"
MODEL="abdurad/PunctumOmni"
REVISION="3a6fb85fc5357c81a590348802e5a6dd0862bcfa"   # 2026-12-09, Punctum3-Omni-SFT released
SUB="Punctum3-Omni-SFT"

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

echo "== $MODEL/$SUB @ $REVISION -> $HF_HOME  ($(date))"
retry "$HF" download "$MODEL" --revision "$REVISION" --include "$SUB/*" "README.md" "LICENSE_NOTES.md"

DIR="$HF_HOME/hub/models--abdurad--PunctumOmni/snapshots/$REVISION/$SUB"
echo "== check ($(date))"
echo "path:   $DIR"
echo "shards: $(ls "$DIR"/model-*.safetensors | wc -l) of 18, $(du -shL "$DIR" | cut -f1)"
