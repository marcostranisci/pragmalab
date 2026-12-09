#!/bin/bash -l
# Submit one job per model (login node, from the repo root):
#   bash lumi/submit_all.sh smoke    [names...]   first 5 posts x 2 seeds, ≤ 1 h, into $SMOKE_OUT
#   bash lumi/submit_all.sh generate [names...]   all posts (1,000) x 2 seeds, both stages, into $OUT
# Default: every model in lumi/config_lumi.yml. Each job gets tensor_parallel_size GPUs (GCDs),
# 7 cores and 60 GB per GPU. Models not yet on scratch are refused before anything is queued.
# Optional: TIME=06:00:00 (generate, default 24 h), STAGE=first|follow_up|classify|all, SMOKE_N=10.
set -euo pipefail
cd "$(dirname "$0")/.."
source lumi/config.sh
STEP=${1:?usage: bash lumi/submit_all.sh smoke|generate [names...]}; shift
case $STEP in smoke|generate) ;; *) echo "unknown step '$STEP' (smoke | generate)"; exit 1 ;; esac
mkdir -p logs

LINES=(); while IFS= read -r l; do LINES+=("$l"); done < <(list_models "$@")
(( ${#LINES[@]} )) || exit 1
for line in "${LINES[@]}"; do
    key=${line%%$'\t'*}
    [[ -f $MODELS_DIR/$key/.download_ok ]] \
        || { echo "!! $key: not on scratch, run: bash lumi/02_stage_models.sh $key"; exit 1; }
done

for line in "${LINES[@]}"; do
    IFS=$'\t' read -r key name gpus fmt excl <<< "$line"
    RES=(--gpus-per-node="$gpus" --cpus-per-task=$((CPUS_PER_GPU * gpus)) --mem=$((MEM_PER_GPU * gpus))G)
    if [[ $STEP == smoke ]]; then
        # a fresh smoke test each time (the pipeline would otherwise resume and do nothing)
        rm -f "$SMOKE_OUT/first_replies/${key}_first.csv" "$SMOKE_OUT"/follow_up/"${key}"_*.csv "$SMOKE_OUT"/classification/"${key}"_classification*.csv
        id=$(sbatch --parsable --job-name="smoke-$key" --time=01:00:00 "${RES[@]}" \
             --export=ALL,MODEL_KEY="$key",SMOKE=1 lumi/03_generate.slurm)
        echo "$key ($gpus GPU): smoke test $id -> logs/smoke-$key-$id.out"
    else
        id=$(sbatch --parsable --job-name="gen-$key" --time="${TIME:-24:00:00}" "${RES[@]}" \
             --export=ALL,MODEL_KEY="$key",SMOKE=0 lumi/03_generate.slurm)
        echo "$key ($gpus GPU): generation $id -> logs/gen-$key-$id.out"
    fi
done
echo "Watch with: squeue --me"
