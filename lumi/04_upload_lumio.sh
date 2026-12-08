#!/bin/bash -l
# Check every model's replies are complete, then copy them to LUMI-O and verify.
# Login node, from the repo root:
#   bash lumi/04_upload_lumio.sh [--allow-incomplete] [names...]     default: every model
# Copy to your machine afterwards, e.g.:
#   rsync -av lumi:/scratch/project_465003577/<user>/pragmalab/outputs/ outputs_lumi/
set -euo pipefail
cd "$(dirname "$0")/.."
source lumi/config.sh
ALLOW=0
if [[ ${1:-} == --allow-incomplete ]]; then ALLOW=1; shift; fi
module load lumio

if ! PRAGMALAB_OUT=$OUT singularity exec "$SIF" python lumi/tools.py check --config "$CONFIG" "$@"; then
    (( ALLOW )) || { echo "!! incomplete: finish the runs (resubmit generate) or use --allow-incomplete"; exit 1; }
fi
DEST="$LUMIO_REMOTE:$BUCKET/outputs"
rclone mkdir "$LUMIO_REMOTE:$BUCKET"
rclone copy -P --transfers 8 "$OUT" "$DEST"          # all models' CSVs (small: MBs)
rclone copy "$CONFIG" "$DEST/"
[[ -f $SIF.info ]] && rclone copy "$SIF.info" "$DEST/"
rclone check --one-way "$OUT" "$DEST"
rclone size "$DEST"
