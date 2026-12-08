#!/bin/bash -l
# Build the generation image on LUMI with PRoot (no root needed). Login node, from the repo root:
#   bash lumi/00_build_container.sh 2>&1 | tee logs/build.log
# Needed once (and after changing lumi/vllm.def). Code changes need no rebuild.
set -euo pipefail
source "$(dirname "$0")/config.sh"
unset SINGULARITY_BIND APPTAINER_BIND SINGULARITY_BINDPATH   # binds are for running, not building
cd "$REPO"

BASE=$(readlink -f "$BASE_SIF")
[[ -f $BASE ]] || { echo "Base image not found: $BASE_SIF  (ls /appl/local/laifs/containers)"; exit 1; }
echo "Base image: $BASE"

module load CrayEnv PRoot
mkdir -p "$(dirname "$SIF")" logs
export SINGULARITY_CACHEDIR=$WORK/singularity_cache SINGULARITY_TMPDIR=$WORK/singularity_tmp
mkdir -p "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR"

DEF=$(mktemp --suffix=.def)
sed "s|@BASE_SIF@|$BASE|" lumi/vllm.def > "$DEF"
singularity build --force "$SIF.tmp" "$DEF"
mv "$SIF.tmp" "$SIF"
rm -f "$DEF"

{
  echo "built: $(date -Is)"
  echo "base:  $BASE"
  echo "code:  $(git rev-parse HEAD 2>/dev/null || echo 'not a git repo')"
} > "$SIF.info"
singularity exec "$SIF" cat /opt/pragmalab/pip-freeze.txt >> "$SIF.info"

singularity test "$SIF"
echo "Image ready: $SIF ($(du -h "$SIF" | cut -f1))"
