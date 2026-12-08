#!/bin/bash -l
# Restore models from LUMI-O to scratch, e.g. after scratch was purged (login node):
#   bash lumi/02_stage_models.sh                  every model in lumi/config_lumi.yml
#   bash lumi/02_stage_models.sh qwen2_5_32b      only these names
# Models already complete on scratch are left as they are. No Hugging Face access needed.
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$REPO"
module load lumio

LINES=(); while IFS= read -r l; do LINES+=("$l"); done < <(list_models "$@")
(( ${#LINES[@]} )) || exit 1
for line in "${LINES[@]}"; do
    key=${line%%$'\t'*}
    dest=$MODELS_DIR/$key
    remote="$LUMIO_REMOTE:$BUCKET/models/$key"
    if [[ -f $dest/.download_ok ]]; then
        echo "== $key: already on scratch ($dest)"
        continue
    fi
    rclone lsf "$remote/.download_ok" 2>/dev/null | grep -q . \
        || { echo "!! $key is not on LUMI-O yet: run lumi/01_download_models.sh $key"; exit 1; }
    echo "== $key: restoring from $remote"
    mkdir -p "$dest"
    rclone copy -P --transfers 8 --exclude .download_ok "$remote" "$dest"
    rclone check --one-way --exclude .download_ok "$remote" "$dest"
    rclone copy "$remote/.download_ok" "$dest/"     # marker last: only a complete copy has it
done
echo "done"
