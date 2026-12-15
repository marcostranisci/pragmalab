#!/bin/bash -l
# Span task on LUMI (spans/, lumi/05_spans.slurm). Login node, from the repo root:
#   bash lumi/submit_spans.sh smoke                 every task x reflector x version, fold 0 only, small samples
#                                                   (40 train, 30 val sentences, budget 200: a few reflections),
#                                                   into $WORK/spans_smoke (fresh each time), <= 1 h
#   bash lumi/submit_spans.sh optimize              the whole grid (108 GEPA runs), resumable, into $SPANS_OUT
#   bash lumi/submit_spans.sh analyze               combos.csv and pairs.csv (login node, CPU, in the container)
#   bash lumi/submit_spans.sh predict <combo> ...   predictions on unseen sentences (+ overlap of two combos)
# A combo is <version>/<task>/<reflector>, e.g. in_agreement/qwen2_5_7b/llama3_8b (<version>/<task>/seed = the seed
# instruction). Optional: TIME=12:00:00, SPANS_PARALLEL=18, SPANS_BUDGET=..., SPANS_FOLDS="0 1",
# SPANS_VERSIONS=in_agreement, UNSEEN_OUTPUTS=$WORK/outputs_posts1000 UNSEEN_MODELS="qwen2_5_7b ..." (predict).
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} == predict ]]; then  # only the task models of the given setups, one GCD each
    shift_args=("${@:2}")
    SPANS_MODELS=$(for c in "${shift_args[@]}"; do echo "$c" | cut -d/ -f2; done | sort -u | tr '\n' ' ')
    export SPANS_MODELS=${SPANS_MODELS% }
fi
source lumi/config.sh
STEP=${1:?usage: bash lumi/submit_spans.sh smoke|optimize|analyze|predict [combos...]}; shift
mkdir -p logs

if [[ $STEP == analyze ]]; then
    exec singularity exec "$SIF" python spans/analyze.py --out "$SPANS_OUT"
fi

for m in $SPANS_MODELS; do
    [[ -f $MODELS_DIR/$m/.download_ok ]] || { echo "!! $m not on scratch: bash lumi/01_download_models.sh $m"; exit 1; }
done
singularity exec "$SIF" python -c "import os, sys; sys.path.append(os.environ['PRAGMALAB_PYLIB']); import gepa, openai" \
    2> /dev/null || { echo "!! gepa missing: bash lumi/00b_pylib.sh"; exit 1; }
N=$(wc -w <<< "$SPANS_MODELS")
RES=(--gpus-per-node=$N --cpus-per-task=$((7 * N)) --mem=$((60 * N))G)

case $STEP in
    smoke)
        rm -rf "$WORK/spans_smoke"
        id=$(sbatch --parsable --job-name=spans-smoke --time=01:00:00 "${RES[@]}" \
             --export=ALL,STEP=optimize,SPANS_OUT="$WORK/spans_smoke",SPANS_FOLDS=0,SPANS_BUDGET="${SPANS_BUDGET:-200}",SPANS_N_TRAIN=40,SPANS_N_VAL=30 \
             lumi/05_spans.slurm)
        echo "smoke test $id -> logs/spans-smoke-$id.out (runs: logs/spans-$id/)" ;;
    optimize)
        id=$(sbatch --parsable --job-name=spans-optimize --time="${TIME:-24:00:00}" "${RES[@]}" \
             --export=ALL,STEP=optimize lumi/05_spans.slurm)
        echo "GEPA grid $id -> logs/spans-optimize-$id.out (runs: logs/spans-$id/)" ;;
    predict)
        (( $# )) || { echo "usage: bash lumi/submit_spans.sh predict <version>/<task>/<reflector> ..."; exit 1; }
        id=$(sbatch --parsable --job-name=spans-predict --time="${TIME:-24:00:00}" "${RES[@]}" \
             --export=ALL,STEP=predict,SPANS_COMBOS="$*",SPANS_MODELS="$SPANS_MODELS" lumi/05_spans.slurm)
        echo "prediction $id ($SPANS_MODELS on $N GCD) -> logs/spans-predict-$id.out" ;;
    *) echo "unknown step '$STEP' (smoke | optimize | analyze | predict)"; exit 1 ;;
esac
echo "Watch with: squeue --me"
