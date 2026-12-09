#!/usr/bin/env bash
# CHiME-8 DASR integration test of gss-frontend on one session (default: DiPCo dev S28).
#
#   multi-channel diarization: pyannote on every channel -> DOVER-Lap   (gss-diarize)
#   -> GSS: one enhanced wav per diarized segment                        (gss-enhance)
#   -> Whisper ASR on each segment                                       (gss-asr)
#   -> hypothesis SegLST (one entry per segment)
#   -> tcpWER / cpWER (chime-utils score, the official CHiME-8 scoring) and DER (meeteval)
#
# Slurm jobs are submitted and tracked with rotari (https://github.com/rotari-dev/rotari).
# Finished outputs are skipped, so after a failure simply run the script again.
#
# Usage: ./run.sh [--stage N] [--stop-stage N]
#   stage 0: check the environment and data, cache the models (needs network access)
#   stage 1: diarization, GSS and ASR as Slurm jobs through rotari
#   stage 2: write the hypothesis SegLST and score it
# Settings below can be overridden by environment variables, e.g. SESSION=S29 ./run.sh;
# DIARIZATION=oracle ./run.sh replaces the diarization by the reference segments,
# DIAR_MODEL=pyannote/speaker-diarization ./run.sh uses the pyannote 2.1 pipeline, and
# NUM_SPEAKERS= ./run.sh keeps every speaker found by DOVER-Lap.
# RETRY_ON and NO_RETRY_ON are optional, space-separated rotari retry conditions,
# e.g. NO_RETRY_ON='exit:3 kind:oom' ./run.sh.
set -euo pipefail

script_path=$(readlink -f "$0")
cd "$(dirname "${script_path}")"
recipe_dir=$(pwd)

stage=0
stop_stage=2
while [ $# -gt 0 ]; do
    case "$1" in
        --stage) stage=$2; shift 2 ;;
        --stop-stage) stop_stage=$2; shift 2 ;;
        -h | --help) sed -n '2,22p' "${script_path}"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

# ------------------------------------------------------------------ configuration
chime8_root=${CHIME8_ROOT:?Set CHIME8_ROOT to the prepared CHiME-8 DASR data root}
dataset=${DATASET:-dipco}
split=${SPLIT:-dev}
session=${SESSION:-S28}
# pyannote: multi-channel pyannote + DOVER-Lap; oracle: reference segments (GSS/ASR upper bound)
diarization=${DIARIZATION:-pyannote}
diar_model=${DIAR_MODEL:-pyannote/speaker-diarization-3.1}
# Known number of speakers per session. pyannote estimates the count on every channel (forcing
# it per channel merged two speakers on S28); the DOVER-Lap output then keeps the
# NUM_SPEAKERS speakers with the most speech. Empty: keep every speaker.
case "${dataset}" in
    chime6 | dipco) default_num_speakers=4 ;;
    mixer6) default_num_speakers=2 ;;
    *) default_num_speakers= ;;  # notsofar1: varies per session
esac
num_speakers=${NUM_SPEAKERS-${default_num_speakers}}
if [ "${diarization}" = pyannote ]; then
    diar_tag=${diar_model##*/}
    diar_tag=pyannote-${diar_tag//[^A-Za-z0-9-]/-}  # e.g. pyannote-speaker-diarization-3-1
    if [ -n "${num_speakers}" ]; then
        diar_tag+=-${num_speakers}spk
    fi
else
    diar_tag=${diarization}
fi
exp_dir=${EXP_DIR:-${recipe_dir}/exp/${dataset}_${split}_${session}_${diar_tag}}

asr_model=${ASR_MODEL:-large-v3}
# Whisper checkpoints are downloaded here in stage 0 and read by every ASR job, so this
# directory should be on a fast file system that the ASR nodes see (see ASR_GPU_OPTS).
whisper_cache=${WHISPER_CACHE:-${recipe_dir}/cache/whisper}
num_groups=${NUM_GROUPS:-150}  # GSS matrix jobs (one GPU each)
# ASR matrix jobs over the segments of all GSS groups. Each job
# first loads the Whisper checkpoint, so many small tasks mostly spend their time loading it.
asr_num_groups=${ASR_NUM_GROUPS:-20}

rotari=${ROTARI:-rotari}
rotari_basedir=${ROTARI_BASEDIR:-${recipe_dir}/.rotari}
project=${ROTARI_PROJECT:-gss-${dataset}-${split}-${session}-${diar_tag}}
# Limits concurrent Slurm jobs, including rotari matrix jobs.
slurm_concurrency=${SLURM_CONCURRENCY:-25}
retry=${RETRY:-1}  # automatic retries of failed jobs (e.g. a broken GPU node)
retry_on=()
no_retry_on=()
if [ -n "${RETRY_ON:-}" ]; then
    read -r -a retry_on <<<"${RETRY_ON}"
fi
if [ -n "${NO_RETRY_ON:-}" ]; then
    read -r -a no_retry_on <<<"${NO_RETRY_ON}"
fi
retry_opts=()
for condition in "${retry_on[@]}"; do
    retry_opts+=(--retry-on "${condition}")
done
for condition in "${no_retry_on[@]}"; do
    retry_opts+=(--no-retry-on "${condition}")
done
gpu_opts=${GPU_OPTS:---gres=gpu:1 --cpus-per-task=4}
asr_gpu_opts=${ASR_GPU_OPTS:-${gpu_opts}}  # e.g. partitions that see WHISPER_CACHE
cpu_opts=${CPU_OPTS:---cpus-per-task=2}
exclude_nodes=${EXCLUDE_NODES-}
if [ -n "${exclude_nodes}" ]; then
    gpu_opts+=" --exclude=${exclude_nodes}"
    asr_gpu_opts+=" --exclude=${exclude_nodes}"
fi

bin=${recipe_dir}/.venv/bin
audio_dir=${chime8_root}/${dataset}/audio/${split}
uem=${chime8_root}/${dataset}/uem/${split}/all.uem
ref=${chime8_root}/${dataset}/transcriptions_scoring/${split}/${session}.json
# pyannote.audio 3.3 checkpoints cannot be loaded with torch>=2.6's weights_only=True default.
# Only the (trusted) pyannote checkpoints are loaded with this setting.
pyannote_env=TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

# Far-field array channels only (CHiME-6 also ships close-talk P*.wav files).
mapfile -t wavs < <(ls "${audio_dir}/${session}"_U*.wav 2>/dev/null || true)

# ------------------------------------------------------------------ stage 0
if [ "${stage}" -le 0 ] && [ "${stop_stage}" -ge 0 ]; then
    echo "Stage 0: check the environment and data, cache the models"
    if [ ! -x "${bin}/python" ]; then
        echo "Missing ${bin}/python: run ./setup_env.sh first." >&2
        exit 1
    fi
    if ! command -v "${rotari}" >/dev/null; then
        echo "rotari not found: install it from https://github.com/rotari-dev/rotari" >&2
        exit 1
    fi
    if ! "${bin}/chime-utils" score tcpwer --help >/dev/null; then
        echo "The chime-utils scoring CLI does not work: run ./setup_env.sh again." >&2
        exit 1
    fi
    for f in "${uem}" "${ref}"; do
        [ -f "${f}" ] || { echo "Missing ${f}" >&2; exit 1; }
    done
    [ "${#wavs[@]}" -gt 0 ] || { echo "No ${session}_U*.wav in ${audio_dir}" >&2; exit 1; }
    echo "  ${#wavs[@]} far-field channels for ${session}"

    # Jobs run with HF_HUB_OFFLINE=1, so every model must be cached here first.
    env "${pyannote_env}" "${bin}/python" - "${diarization}" "${diar_model}" "${asr_model}" \
        "${whisper_cache}" <<'EOF'
import sys

import whisper

diarization, diar_model, asr_model, whisper_cache = sys.argv[1:]
if diarization == "pyannote":
    from pyannote.audio import Pipeline

    if Pipeline.from_pretrained(diar_model) is None:
        sys.exit(
            f"Cannot load {diar_model}. Accept the user conditions of {diar_model} and of its "
            "segmentation model on huggingface.co, then run `huggingface-cli login`."
        )
    print(f"  cached {diar_model}")
elif diarization != "oracle":
    sys.exit(f"DIARIZATION must be 'pyannote' or 'oracle', not {diarization!r}")
if asr_model in whisper._MODELS:
    whisper._download(whisper._MODELS[asr_model], whisper_cache, False)
    print(f"  cached whisper {asr_model} in {whisper_cache}")
EOF
fi

# ------------------------------------------------------------------ stage 1
rotari_add() {
    "${rotari}" add -b "${rotari_basedir}" -p "${project}" --quiet -e slurm "$@"
}

if [ "${stage}" -le 1 ] && [ "${stop_stage}" -ge 1 ]; then
    echo "Stage 1: diarization -> GSS -> ASR on Slurm (rotari project ${project})"
    mkdir -p "${exp_dir}/diar/channels" "${exp_dir}/gss" "${exp_dir}/asr"
    "${rotari}" reset -b "${rotari_basedir}" -p "${project}" --quiet

    # Commands run without a shell; the jobs read these values from their environment.
    job_env=(
        --env "BIN=${bin}" --env "AUDIO_DIR=${audio_dir}" --env "SESSION=${session}"
        --env "UEM=${uem}" --env "EXP=${exp_dir}" --env "NUM_GROUPS=${num_groups}"
        --env "DIAR_MODEL=${diar_model}" --env "NUM_SPEAKERS=${num_speakers}"
        --env "ASR_MODEL=${asr_model}" --env "ASR_NUM_GROUPS=${asr_num_groups}"
        --env "WHISPER_CACHE=${whisper_cache}"
        --env "HF_HUB_OFFLINE=1"
    )
    queued=0
    deps=()

    if [ "${diarization}" = oracle ]; then
        if [ ! -s "${exp_dir}/diar/${session}.rttm" ]; then
            rm -f "${exp_dir}"/gss/* "${exp_dir}"/asr/*
            "${bin}/python" -c 'import sys, meeteval.io as m
m.RTTM.new(m.load(sys.argv[1])).dump(sys.argv[2])' "${ref}" "${exp_dir}/diar/${session}.rttm"
        fi
    else
        # 1a. pyannote on each channel (one job per channel).
        todo=()
        for wav in "${wavs[@]}"; do
            ch=$(basename "${wav}" .wav)
            ch=${ch#"${session}"_}
            [ -s "${exp_dir}/diar/channels/${ch}.rttm" ] || todo+=("${ch}")
        done
        if [ "${#todo[@]}" -gt 0 ]; then
            rm -f "${exp_dir}/diar/${session}.rttm"
            rotari_add --job-name diarize-channel --executor-option="${gpu_opts} --mem=16G" \
                "${job_env[@]}" --env "${pyannote_env}" \
                --matrix "CH=$(IFS=,; echo "${todo[*]}")" -- \
                bash -c 'echo "channel=$CH" > "$ROTARI_LABEL_FILE"
                    "$BIN/gss-diarize" --audio "$AUDIO_DIR/${SESSION}_$CH.wav" \
                    --session-id "$SESSION" --uem "$UEM" --model "$DIAR_MODEL" \
                    --output "$EXP/diar/channels/$CH.rttm"'
            deps=(--depends-on diarize-channel)
            queued=1
        fi

        # 1b. DOVER-Lap over all channel hypotheses, cropped to the UEM, keeping at most
        #     NUM_SPEAKERS speakers.
        if [ ! -s "${exp_dir}/diar/${session}.rttm" ]; then
            rm -f "${exp_dir}"/gss/* "${exp_dir}"/asr/*
            rotari_add --job-name diarize-merge --executor-option="${cpu_opts} --mem=16G" \
                "${job_env[@]}" "${deps[@]}" -- \
                bash -c '"$BIN/gss-diarize" --merge-only --audio "$EXP"/diar/channels/*.rttm \
                    --session-id "$SESSION" --uem "$UEM" \
                    ${NUM_SPEAKERS:+--max-output-speakers "$NUM_SPEAKERS"} \
                    --output "$EXP/diar/$SESSION.rttm"'
            deps=(--depends-on diarize-merge)
            queued=1
        fi
    fi

    # 1c. GSS: segments split into NUM_GROUPS duration-balanced groups. The SegLST names
    #     carry NUM_GROUPS, so groups of a run with another NUM_GROUPS are never reused.
    todo=()
    for ((g = 0; g < num_groups; g++)); do
        [ -s "${exp_dir}/gss/segments_${g}_of_${num_groups}.seglst" ] || todo+=("${g}")
    done
    if [ "${#todo[@]}" -gt 0 ]; then
        rm -f "${exp_dir}"/asr/*  # an ASR group may contain segments of every GSS group
        rotari_add --job-name gss --executor-option="${gpu_opts} --mem=16G" \
            "${job_env[@]}" "${deps[@]}" --matrix "GROUP=$(IFS=,; echo "${todo[*]}")" -- \
            bash -c 'echo "gss group=$GROUP" > "$ROTARI_LABEL_FILE"
                "$BIN/gss-enhance" --audio "$AUDIO_DIR/${SESSION}"_U*.wav \
                --channel-length-mode trim --diarization "$EXP/diar/$SESSION.rttm" \
                --diarization-session-id "$SESSION" --uem "$UEM" \
                --num-groups "$NUM_GROUPS" --group-id "$GROUP" \
                --output-dir "$EXP/gss" --output-seglst "segments_{group_id}_of_$NUM_GROUPS"'
        deps=(--depends-on gss)
        queued=1
    fi

    # 1d. Whisper on every enhanced segment: the segments of all GSS groups are split into
    #     ASR_NUM_GROUPS duration-balanced groups.
    todo=()
    for ((g = 0; g < asr_num_groups; g++)); do
        [ -s "${exp_dir}/asr/group_${g}_of_${asr_num_groups}.json" ] || todo+=("${g}")
    done
    if [ "${#todo[@]}" -gt 0 ]; then
        rotari_add --job-name asr --executor-option="${asr_gpu_opts} --mem=16G" \
            "${job_env[@]}" "${deps[@]}" --matrix "GROUP=$(IFS=,; echo "${todo[*]}")" -- \
            bash -c 'echo "asr group=$GROUP" > "$ROTARI_LABEL_FILE"
                "$BIN/gss-asr" --seglst "$EXP"/gss/segments_*_of_"$NUM_GROUPS".seglst \
                --num-groups "$ASR_NUM_GROUPS" --group-id "$GROUP" \
                --output "$EXP/asr/group_${GROUP}_of_${ASR_NUM_GROUPS}.json" \
                --model "$ASR_MODEL" --model-dir "$WHISPER_CACHE" --language en'
        queued=1
    fi

    if [ "${queued}" -eq 1 ]; then
        "${rotari}" run -b "${rotari_basedir}" -p "${project}" --async \
            --slurm-concurrency "${slurm_concurrency}" --retry "${retry}" "${retry_opts[@]}" \
            --note "run.sh stage 1: ${dataset} ${split} ${session}"
        echo "  Inspect jobs: ${rotari} show -b ${rotari_basedir} -p ${project}"
        echo "  Resubmit a running job: ${rotari} resubmit -b ${rotari_basedir} -p ${project} --cancel --executor-option=--exclude=NODE JOB_ID"
        if ! "${rotari}" wait -b "${rotari_basedir}" "${project}"; then
            echo "Some jobs failed. Inspect them with" >&2
            echo "  ${rotari} lineage -b ${rotari_basedir} -p ${project}" >&2
            echo "then fix the cause and run ./run.sh --stage 1 again." >&2
            exit 1
        fi
    else
        echo "  all outputs exist; nothing to submit"
    fi
fi

# ------------------------------------------------------------------ stage 2
if [ "${stage}" -le 2 ] && [ "${stop_stage}" -ge 2 ]; then
    echo "Stage 2: hypothesis SegLST and scoring"
    hyp=${exp_dir}/hyp/${session}.json
    scores=${exp_dir}/scores
    mkdir -p "${scores}"

    gss_out=()
    for ((g = 0; g < num_groups; g++)); do
        gss_out+=("${exp_dir}/gss/segments_${g}_of_${num_groups}.seglst")
    done
    asr_out=()
    for ((g = 0; g < asr_num_groups; g++)); do
        asr_out+=("${exp_dir}/asr/group_${g}_of_${asr_num_groups}.json")
    done
    for f in "${gss_out[@]}" "${asr_out[@]}"; do
        if [ ! -s "${f}" ]; then
            echo "Missing ${f}; run stage 1 first." >&2
            exit 1
        fi
    done
    "${bin}/python" local/make_hyp.py --asr "${asr_out[@]}" --gss "${gss_out[@]}" \
        --output "${hyp}"

    for collar in 0 0.25; do
        "${bin}/meeteval-der" md_eval_22 -r "${ref}" -h "${exp_dir}/diar/${session}.rttm" \
            --uem "${uem}" --collar "${collar}" \
            --average-out "${scores}/der_collar${collar}.json" \
            --per-reco-out "${scores}/der_collar${collar}_per_reco.json" \
            >"${scores}/der_collar${collar}.log" 2>&1
    done

    # tcpWER / cpWER with the official CHiME-8 DASR scoring (chime-utils score: meeteval with the
    # chime8 text normalizer, tcpWER collar 5 s, UEM). It scores every reference session of the
    # split, so it gets a dataset root that contains only this session, and the hypothesis in the
    # submission layout <split>/<dataset>.json.
    cu=${scores}/chime_utils
    rm -rf "${cu}"
    mkdir -p "${cu}/submission/${split}" \
        "${cu}/dasr_root/${dataset}/transcriptions_scoring/${split}" \
        "${cu}/dasr_root/${dataset}/uem/${split}"
    ln -s "$(readlink -f "${hyp}")" "${cu}/submission/${split}/${dataset}.json"
    ln -s "$(readlink -f "${ref}")" "${cu}/dasr_root/${dataset}/transcriptions_scoring/${split}/"
    awk -v s="${session}" '$1 == s' "${uem}" >"${cu}/dasr_root/${dataset}/uem/${split}/all.uem"
    for metric in tcpwer cpwer; do
        # --ignore-missing skips the other scenarios (chime6, mixer6, notsofar1).
        if ! "${bin}/chime-utils" score "${metric}" -s "${cu}/submission" -r "${cu}/dasr_root" \
            -d "${split}" --ignore-missing -o "${cu}/${metric}" >"${cu}/${metric}.log" 2>&1; then
            cat "${cu}/${metric}.log" >&2
            exit 1
        fi
    done

    "${bin}/python" local/summarize.py \
        --der "DER (collar 0)=${scores}/der_collar0.json" \
        "DER (collar 0.25)=${scores}/der_collar0.25.json" \
        --wer "tcpWER (collar 5)=${cu}/tcpwer/tcpWER_per_scenario.json" \
        "cpWER=${cu}/cpwer/cpWER_per_scenario.json" \
        --hyp "${hyp}" | tee "${scores}/summary.md"
    echo "Hypothesis SegLST: ${hyp}"
    echo "chime-utils logs: ${cu}/tcpwer.log ${cu}/cpwer.log"
fi
