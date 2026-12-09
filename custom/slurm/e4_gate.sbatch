#!/bin/bash
# Gate before the E4 full runs (custom/slurm/e4.sbatch). Exit 0 = the full runs may start (they depend on
# this job with afterok); exit 1 = something is wrong, the full runs are cancelled.
# 1. Waits until the GPU driver works: on 2026-12-04 coruscant had an NVML driver/library mismatch
#    (kernel module 595.91.07, library 595.112) and vLLM could not start. Checks every 20 min; before the
#    24 h limit the job requeues itself (same job id, so the dependent jobs keep waiting).
# 2. Determinism after the driver change: reruns an older deterministic check50 run and requires
#    bit-identical responses (and answer log-probabilities).
#      LANE=A: qwen3omni_av_greedy_check50_mns4 (plain av)
#      LANE=B: qwen3omni_av-maskall_greedy_check50_lp (audio + frames masked "all", forced readout)
# 3. check50 tests of the new options, each must answer all 50 with readable output:
#      LANE=A: json for a / v / t, free a / v; free a / v with max_num_seqs 1 must equal max_num_seqs 8
#      LANE=B: whole audio / whole video masked with noise, --drop-evidence, free and json
# Launch from the login node, in the repo:  sbatch --export=ALL,LANE=A custom/slurm/e4_gate.sbatch
#SBATCH --job-name=e4gate
#SBATCH --partition=coruscant
#SBATCH --account=staff
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=custom/slurm/logs/%j_e4gate.out

set -uo pipefail
cd /nfs/data_lambda/enegrini/EvaOmni
source /nfs/data_lambda/enegrini/miniconda3/etc/profile.d/conda.sh
conda activate av_env
LANE=${LANE:?LANE=A or B}
echo "=== job $SLURM_JOB_ID lane $LANE on $(hostname), restart ${SLURM_RESTART_COUNT:-0}, $(date)"

# 1. wait for a working driver
t0=$(date +%s)
until nvidia-smi > /dev/null 2>&1; do
    echo "$(date '+%F %T') nvidia-smi fails: $(nvidia-smi 2>&1 | head -1)"
    if [ $(( $(date +%s) - t0 )) -gt $(( 22 * 3600 )) ]; then
        echo "still broken after 22 h: requeue"; scontrol requeue "$SLURM_JOB_ID"; sleep 600; exit 0
    fi
    sleep 1200
done
echo "driver OK: $(head -1 /proc/driver/nvidia/version)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

fail=0
check() { python custom/tools/e4_check.py "$@" || fail=1; }
rerun() {  # rerun NEW_NAME REFERENCE: with the reference's own options (from its info.txt), no scoring
    local new=$1 ref=$2 opts
    opts=$(python custom/tools/e4_check.py opts "$ref") || { fail=1; return 1; }
    if [ -d "custom/output/$new" ]; then
        eval "python custom/run_qwen_omni.py --resume $new $opts --no-score"
    else
        eval "python custom/run_qwen_omni.py --run-name $new $opts --no-score" \
             "--description 'E4 gate: rerun of $ref after the coruscant driver change (2026-12-04), must be bit-identical'"
    fi
}

# 2. + 3.
case $LANE in
    A)
        rerun qwen3omni_av_greedy_check50_mns4_repro qwen3omni_av_greedy_check50_mns4
        check same qwen3omni_av_greedy_check50_mns4 qwen3omni_av_greedy_check50_mns4_repro
        if [ $fail = 0 ]; then
            RUNS="t-json a-json v-json a-free v-free" SUBSET=check50 bash custom/slurm/e4.sbatch
            RUNS="a-free v-free" SUBSET=check50 MNS=1 bash custom/slurm/e4.sbatch
            check ok qwen3omni_t_greedy-json_check50_lp qwen3omni_a_greedy-json_check50_lp \
                     qwen3omni_v_greedy-json_check50_lp qwen3omni_a_greedy_check50_lp qwen3omni_v_greedy_check50_lp
            check same qwen3omni_a_greedy_check50_lp qwen3omni_a_greedy_check50_lp_mns1
            check same qwen3omni_v_greedy_check50_lp qwen3omni_v_greedy_check50_lp_mns1
        fi ;;
    B)
        rerun qwen3omni_av-maskall_greedy_check50_lp_repro qwen3omni_av-maskall_greedy_check50_lp
        check same qwen3omni_av-maskall_greedy_check50_lp qwen3omni_av-maskall_greedy_check50_lp_repro
        if [ $fail = 0 ]; then
            RUNS="amaskall-noise-free amaskall-noise-json vmaskall-noise-free vmaskall-noise-json" SUBSET=check50 \
                bash custom/slurm/e4.sbatch
            check ok qwen3omni_av-amaskall-noise_greedy_check50_lp qwen3omni_av-amaskall-noise_greedy-json_check50_lp \
                     qwen3omni_av-vmaskall-noise_greedy_check50_lp qwen3omni_av-vmaskall-noise_greedy-json_check50_lp
        fi ;;
    *) echo "unknown LANE=$LANE"; exit 2 ;;
esac
echo "=== gate lane $LANE: $([ $fail = 0 ] && echo PASS || echo FAIL) $(date)"
exit $fail
