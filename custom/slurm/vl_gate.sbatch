#!/bin/bash
# Gate before the E5 full runs (deaf model Qwen3-VL-8B, custom/slurm/vl.sbatch). Exit 0 = the full runs
# may start (they depend on this job with afterok); exit 1 = something is wrong, they are cancelled.
# check50 tests, each must answer all 50 with readable output:
#   free and json for v / vavprompt / t; v free with max_num_seqs 1 must equal max_num_seqs 8;
#   same visual input as Qwen3-Omni: every question of qwen3vl8b_v_greedy_check50_lp has exactly the
#   video tokens of qwen3omni_v_greedy_check50_lp (same frames, same resolution).
# Launch from the login node, in the repo:  sbatch custom/slurm/vl_gate.sbatch
#SBATCH --job-name=vlgate
#SBATCH --partition=coruscant
#SBATCH --account=staff
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --open-mode=append
#SBATCH --output=custom/slurm/logs/%j_vlgate.out

set -uo pipefail
cd /nfs/data_lambda/enegrini/EvaOmni
source /nfs/data_lambda/enegrini/miniconda3/etc/profile.d/conda.sh
conda activate av_env
echo "=== job $SLURM_JOB_ID on $(hostname), $(date)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
fail=0
check() { python custom/tools/e4_check.py "$@" || fail=1; }

RUNS="v-free t-free vavprompt-free v-json t-json vavprompt-json" SUBSET=check50 bash custom/slurm/vl.sbatch
RUNS="v-free" SUBSET=check50 MNS=1 bash custom/slurm/vl.sbatch
check ok qwen3vl8b_v_greedy_check50_lp qwen3vl8b_t_greedy_check50_lp qwen3vl8b_v-avprompt_greedy_check50_lp \
         qwen3vl8b_v_greedy-json_check50_lp qwen3vl8b_t_greedy-json_check50_lp qwen3vl8b_v-avprompt_greedy-json_check50_lp
check same qwen3vl8b_v_greedy_check50_lp qwen3vl8b_v_greedy_check50_lp_mns1
python - <<'EOF' || fail=1
import sys
sys.path.insert(0, "custom")
from pathlib import Path
from runinfo import load_outputs
vl = load_outputs(Path("custom/output/qwen3vl8b_v_greedy_check50_lp"))
om = load_outputs(Path("custom/output/qwen3omni_v_greedy_check50_lp"))
bad = [q for q in om if vl.get(q, {}).get("video_tokens") != om[q].get("video_tokens")
       or vl.get(q, {}).get("frames") != om[q].get("frames")]
print(f"video tokens / frames equal to Qwen3-Omni v: {len(om) - len(bad)}/{len(om)}"
      + (f"; differ e.g. qa {bad[:5]}: VL {[vl.get(q, {}).get('video_tokens') for q in bad[:5]]} "
         f"Omni {[om[q].get('video_tokens') for q in bad[:5]]}" if bad else ""))
sys.exit(1 if bad else 0)
EOF
echo "=== gate: $([ $fail = 0 ] && echo PASS || echo FAIL) $(date)"
exit $fail
