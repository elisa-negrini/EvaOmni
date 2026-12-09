#!/bin/bash
# E4 (2026-12-04), deterministic re-runs for the modality tables, free output AND --constrained json:
#  1. modality ablation: one input only (--input-mode a / v / t, missing input omitted, repository prompt
#     for that input; the json schema has only the fields that prompt asks for). E0 style:
#     greedy, --answer-logprobs, max_tokens 2048 free / 8192 json.
#  2. one modality masked WHOLE, the other intact (--audio-mask all or --video-mask all), and the masked
#     modality's evidence field removed from the video_audio prompt (--drop-evidence). No random control.
#     As E3: forced readout of the av reference's answer (free: qwen3omni_av_greedy_full_lp,
#     json: qwen3omni_av_greedy-json_full_lp), max_tokens 2048 free / 8192 json.
# All with --max-num-seqs 8 --batch-size 8 (deterministic: same answers as 1, custom/NOTE.md).
# RUNS = space-separated list, run one after the other in this job; each item is KIND-FMT with
#   KIND = a | v | t | amaskall-silence | amaskall-noise | vmaskall-black | vmaskall-noise
#          | askv-ansfirst | askv-anslast | aska-ansfirst | aska-anslast
#  3. (added 2026-12-04) audio and video both intact, the prompt asks for ONE evidence list only
#     (--drop-evidence of the other), answer before or after it (--field-order): askv = visual_evidence
#     only, aska = audio_evidence only. E0 style: --answer-logprobs, no forced readout (with the answer
#     last the reference's text before its letter does not fit this prompt).
#   FMT  = free | json
# SUBSET (default full). A run whose folder already exists is resumed (--resume), e.g. after a requeue
# (node failure / reboot). MNS overrides max_num_seqs
# (and batch size) and adds _mnsN to the name (test only).
# Run names: 1. qwen3omni_<a|v|t>_greedy[-json]_<SUBSET>_lp
#            2. and 3. qwen3omni_av-<KIND>_greedy[-json]_<SUBSET>_lp
# Launch from the login node, in the repo:
#     sbatch --export=ALL,RUNS="a-free a-json",SUBSET=check50 custom/slurm/e4.sbatch
#SBATCH --job-name=e4
#SBATCH --partition=coruscant
#SBATCH --account=staff
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=custom/slurm/logs/%j_e4.out
#SBATCH --open-mode=append
#SBATCH --requeue

set -uo pipefail
cd /nfs/data_lambda/enegrini/EvaOmni
source /nfs/data_lambda/enegrini/miniconda3/etc/profile.d/conda.sh
conda activate av_env
SUBSET=${SUBSET:-full}
MNS=${MNS:-8}
echo "job $SLURM_JOB_ID on $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, RUNS=${RUNS:-} SUBSET=$SUBSET MNS=$MNS, $(date)"

run() {  # run KIND-FMT
    local item=$1 kind fmt fmtopts tag fdesc desc name opts
    kind=${item%-*}; fmt=${item##*-}
    case $fmt in
        free) fmtopts="--max-tokens 2048"; tag="greedy"; fdesc="free output, max_tokens 2048" ;;
        json) fmtopts="--constrained json --max-tokens 8192"; tag="greedy-json"; fdesc="--constrained json, max_tokens 8192" ;;
        *) echo "unknown format in $item"; return 2 ;;
    esac
    local suffix=""; [ "$MNS" != 8 ] && suffix="_mns$MNS"
    case $kind in
        a|v|t)
            local label; case $kind in a) label="audio only (no frames)";; v) label="video only (no audio)";;
                                       t) label="text only (question and options)";; esac
            name="qwen3omni_${kind}_${tag}_${SUBSET}_lp${suffix}"
            opts="--input-mode $kind --answer-logprobs"
            desc="E4 modality ablation, deterministic: $label, missing input omitted, repository prompt for this input (json schema = its fields); greedy, $fdesc, --answer-logprobs, $SUBSET" ;;
        amaskall-silence|amaskall-noise|vmaskall-black|vmaskall-noise)
            local ref fill
            [ $fmt = free ] && ref=qwen3omni_av_greedy_full_lp || ref=qwen3omni_av_greedy-json_full_lp
            fill=${kind#*-}
            name="qwen3omni_av-${kind}_${tag}_${SUBSET}_lp${suffix}"
            if [ ${kind%%-*} = amaskall ]; then
                opts="--input-mode av --audio-mask all --mask-fill $fill --video-mask none --drop-evidence audio"
                desc="E4 whole audio masked ($fill), frames intact; audio_evidence removed from the prompt"
            else
                opts="--input-mode av --video-mask all --video-fill $fill --audio-mask none --drop-evidence visual"
                desc="E4 whole video masked ($fill frames), audio intact; visual_evidence removed from the prompt"
            fi
            opts="$opts --forced-answer-from $ref"
            desc="$desc (same length and timing); greedy, $fdesc, $SUBSET; forced readout of $ref's answer" ;;
        askv-ansfirst|askv-anslast|aska-ansfirst|aska-anslast)
            local order drop asked
            case $kind in
                askv-ansfirst) order=ans-v-a; drop=audio;  asked="answer, visual_evidence" ;;
                askv-anslast)  order=v-a-ans; drop=audio;  asked="visual_evidence, answer" ;;
                aska-ansfirst) order=ans-a-v; drop=visual; asked="answer, audio_evidence" ;;
                aska-anslast)  order=a-v-ans; drop=visual; asked="audio_evidence, answer" ;;
            esac
            name="qwen3omni_av-${kind}_${tag}_${SUBSET}_lp${suffix}"
            opts="--input-mode av --field-order $order --drop-evidence $drop --answer-logprobs"
            desc="E4 one evidence list asked: audio and video intact, video_audio prompt whose JSON block asks only for [$asked] in this order (--drop-evidence $drop, --field-order $order); greedy, $fdesc, --answer-logprobs, $SUBSET" ;;
        *) echo "unknown kind in $item"; return 2 ;;
    esac
    local common="--decoding greedy --subset $SUBSET --max-num-seqs $MNS --batch-size $(( MNS > 4 ? MNS : 4 ))"
    if [ -d "custom/output/$name" ]; then
        python custom/run_qwen_omni.py --resume "$name" $common $fmtopts $opts
    else
        python custom/run_qwen_omni.py --run-name "$name" $common $fmtopts $opts --description "$desc"
    fi
    local rc=$?
    echo "run $name done (exit $rc) $(date)"
    return $rc
}
status=0
for item in ${RUNS:-}; do run "$item" || status=1; done
echo "done $(date)"
exit $status
