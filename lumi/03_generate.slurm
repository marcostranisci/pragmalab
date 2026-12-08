#!/bin/bash -l
#SBATCH --job-name=pragmalab
#SBATCH --account=project_465003577
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# One model per job: first replies, then follow-ups (two processes: vLLM frees GPU memory
# reliably only on exit). GPUs, cores, memory and time are set by submit_all.sh from the
# model's tensor_parallel_size, so submit through it:
#   bash lumi/submit_all.sh smoke    [names...]
#   bash lumi/submit_all.sh generate [names...]
# STAGE=first|follow_up|both (default both). Resumable: resubmit and finished rows are skipped.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/lumi/job_env.sh"
cd "$REPO"

STAGE=${STAGE:-both}
ARGS=(--config "$CONFIG" --models "$MODEL_KEY" --models_dir "$MODELS_DIR")
if [[ ${SMOKE:-0} == 1 ]]; then ARGS+=(--limit "${SMOKE_N:-5}"); fi

if [[ $STAGE == first || $STAGE == both ]]; then
    echo "=== $MODEL_KEY: first replies ($(date -Is)) ==="
    srun singularity exec "$SIF" python src/generate_first_replies.py "${ARGS[@]}"
fi
if [[ $STAGE == follow_up || $STAGE == both ]]; then
    echo "=== $MODEL_KEY: follow-up replies ($(date -Is)) ==="
    srun singularity exec "$SIF" python src/generate_follow_up_replies.py "${ARGS[@]}"
fi

if [[ ${SMOKE:-0} == 1 ]]; then
    singularity exec "$SIF" python - "$PRAGMALAB_OUT" "$MODEL_KEY" <<'PY'
import glob, sys
import pandas as pd
out, key = sys.argv[1:3]
first = pd.read_csv(f"{out}/first_replies/{key}_first.csv", keep_default_na=False)
print(f"\nSMOKE {key}: {len(first)} first replies; finish reasons {first.first_finish_reason.value_counts().to_dict()}")
for r in first.head(2).itertuples():
    print(f"--- post {r.post_id} seed {r.seed}\n{r.first_response[:600]}")
for f in sorted(glob.glob(f"{out}/follow_up/{key}_*.csv"))[:1]:
    fu = pd.read_csv(f, keep_default_na=False)
    r = fu.iloc[0]
    print(f"--- follow-up '{r.follow_up_question}' ({len(fu)} rows in {f.split('/')[-1]})\n{r.follow_up_response[:600]}")
PY
else
    singularity exec "$SIF" python lumi/tools.py check --config "$CONFIG" "$MODEL_KEY" || true
fi
echo "$MODEL_KEY done $(date -Is)"
