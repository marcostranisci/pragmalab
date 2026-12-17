#!/bin/bash -l
#SBATCH --job-name=spans
#SBATCH --account=project_465003577
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=3
#SBATCH --cpus-per-task=21
#SBATCH --mem=180G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
# Span task (spans/): one vLLM server per model of $SPANS_MODELS, one GCD each (ports in spans/config.yml), then
#   STEP=optimize  the GEPA runs not yet finished (spans/runs.py list), SPANS_PARALLEL at once, each its own log in
#                  logs/spans-<job>/; then the analysis if every cross-validation run is done
#   STEP=predict   the combinations SPANS_COMBOS on the unseen sentences ($SPANS_OUT/unseen/sentences.csv, made
#                  from UNSEEN_OUTPUTS if missing); with two combinations, also their overlap
# Submit with:  bash lumi/submit_spans.sh smoke | optimize | predict <combo> <combo>
# Resumable: resubmit; finished runs are skipped, a run cut by the time limit resumes from its gepa/ state.
set -euo pipefail
module purge
module use /appl/local/laifs/modules
module load lumi-aif-singularity-bindings
source "$SLURM_SUBMIT_DIR/lumi/config.sh"      # after the purge: the bindings module may have set SINGULARITY_BIND
cd "$REPO"
: "${STEP:?submit with: bash lumi/submit_spans.sh smoke|optimize|predict}"

export JOBTMP=/tmp/$USER-spans-${SLURM_JOB_ID}
export MIOPEN_USER_DB_PATH=$JOBTMP/miopen MIOPEN_CUSTOM_CACHE_DIR=$JOBTMP/miopen
export VLLM_CACHE_ROOT=$JOBTMP/vllm TRITON_CACHE_DIR=$JOBTMP/triton
mkdir -p "$MIOPEN_USER_DB_PATH" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost   # the servers are local
export LOGDIR=$REPO/logs/spans-$SLURM_JOB_ID
mkdir -p "$LOGDIR" "$SPANS_OUT"
echo "job $SLURM_JOB_ID on $(hostname), $(date -Is), STEP=$STEP, out=$SPANS_OUT, GPUs: ${ROCR_VISIBLE_DEVICES:-?}"

# ---- servers: model i on GCD i (of the job's GCDs)
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; rm -rf "$JOBTMP"; }
trap cleanup EXIT
i=0
for m in $SPANS_MODELS; do
    port=$(grep -oP "^\s+$m:\s*\{port:\s*\K\d+" spans/config.yml) || { echo "!! no port for $m in spans/config.yml"; exit 1; }
    HIP_VISIBLE_DEVICES=$i singularity exec "$SIF" vllm serve "$MODELS_DIR/$m" --served-model-name "$m" \
        --host 127.0.0.1 --port "$port" --dtype bfloat16 --max-model-len "${SPANS_MAX_LEN:-16384}" \
        --gpu-memory-utilization 0.90 --enable-prefix-caching --generation-config auto --seed 0 \
        > "$LOGDIR/server-$m.log" 2>&1 &
    PIDS+=($!)
    echo "server $m: GCD $i, port $port, log $LOGDIR/server-$m.log"
    i=$((i + 1))
done
for m in $SPANS_MODELS; do
    port=$(grep -oP "^\s+$m:\s*\{port:\s*\K\d+" spans/config.yml)
    for t in $(seq 1 180); do
        curl -sf "http://127.0.0.1:$port/health" > /dev/null && break
        if (( t == 180 )); then echo "!! $m not up after 30 min:"; tail -30 "$LOGDIR/server-$m.log"; exit 1; fi
        sleep 10
    done
    echo "server $m up ($(date -Is))"
done

# ---- runs
if [[ $STEP == optimize ]]; then
    FILTER=()
    [[ -n ${SPANS_FOLDS:-} ]] && FILTER+=(--folds $SPANS_FOLDS)
    [[ -n ${SPANS_VERSIONS:-} ]] && FILTER+=(--versions $SPANS_VERSIONS)
    singularity exec "$SIF" python spans/runs.py list --out "$SPANS_OUT" "${FILTER[@]}" > "$LOGDIR/runs.txt"
    echo "=== $(wc -l < "$LOGDIR/runs.txt") GEPA runs to do, ${SPANS_PARALLEL:-18} at once ($(date -Is))"
    export SIF SPANS_OUT LOGDIR SPANS_BUDGET=${SPANS_BUDGET:-} SPANS_N_TRAIN=${SPANS_N_TRAIN:-} SPANS_N_VAL=${SPANS_N_VAL:-}
    xargs -P "${SPANS_PARALLEL:-18}" -L 1 -a "$LOGDIR/runs.txt" bash -c '
        log="$LOGDIR/$0-$1-$2-$3.log"
        if singularity exec "$SIF" python -u spans/gepa_spans.py --version "$0" --task "$1" --reflector "$2" \
               --fold "$3" --out "$SPANS_OUT" ${SPANS_BUDGET:+--budget $SPANS_BUDGET} \
               ${SPANS_N_TRAIN:+--n_train $SPANS_N_TRAIN} ${SPANS_N_VAL:+--n_val $SPANS_N_VAL} > "$log" 2>&1; then
            echo "done $0 $1 $2 fold $3 ($(date +%H:%M))"
        else
            echo "!! FAILED $0 $1 $2 fold $3: $log"
        fi' || true
    singularity exec "$SIF" python spans/runs.py status --out "$SPANS_OUT" "${FILTER[@]}"
    singularity exec "$SIF" python spans/runs.py summary --out "$SPANS_OUT" "${FILTER[@]}"
    if [[ -z ${SPANS_FOLDS:-} ]] && ! singularity exec "$SIF" python spans/runs.py list --out "$SPANS_OUT" | grep -qv ' all$'; then
        singularity exec "$SIF" python spans/analyze.py --out "$SPANS_OUT"
    fi
elif [[ $STEP == predict ]]; then
    : "${SPANS_COMBOS:?SPANS_COMBOS=\"<version>/<task>/<reflector> ...\"}"
    if [[ -n ${SPANS_DEST:-} ]]; then   # other sentences (e.g. the evaluation sample), other folder, no overlap
        singularity exec "$SIF" python -u spans/predict.py predict --out "$SPANS_OUT" --combos $SPANS_COMBOS \
            --sentences "$SPANS_SENTENCES" --dest "$SPANS_DEST"
        echo "spans $STEP done $(date -Is)"; exit 0
    fi
    if [[ ! -f $SPANS_OUT/unseen/sentences.csv ]]; then
        : "${UNSEEN_OUTPUTS:?no $SPANS_OUT/unseen/sentences.csv: set UNSEEN_OUTPUTS to a generation output folder}"
        singularity exec "$SIF" python spans/prepare_unseen.py --outputs "$UNSEEN_OUTPUTS" \
            --out "$SPANS_OUT/unseen/sentences.csv" ${UNSEEN_MODELS:+--models $UNSEEN_MODELS}
    fi
    singularity exec "$SIF" python -u spans/predict.py predict --out "$SPANS_OUT" --combos $SPANS_COMBOS
    set -- $SPANS_COMBOS
    if (( $# == 2 )); then
        singularity exec "$SIF" python spans/predict.py overlap --out "$SPANS_OUT" --combos "$1" "$2"
    fi
else
    echo "!! unknown STEP=$STEP"; exit 1
fi
echo "spans $STEP done $(date -Is)"
