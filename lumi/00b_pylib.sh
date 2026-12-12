#!/bin/bash -l
# Install gepa (pure Python, no dependencies) into $PRAGMALAB_PYLIB, next to the image, for the span task (spans/).
# Login node, from the repo root, once:   bash lumi/00b_pylib.sh
# Needed only for an image built before gepa was added to lumi/vllm.def; no rebuild.
set -euo pipefail
cd "$(dirname "$0")/.."
source lumi/config.sh
[[ -f $SIF ]] || { echo "!! no image at $SIF: bash lumi/00_build_container.sh"; exit 1; }
mkdir -p "$PRAGMALAB_PYLIB"
singularity exec "$SIF" python -m pip install --no-cache-dir --no-deps --upgrade --target "$PRAGMALAB_PYLIB" gepa==0.1.4
singularity exec "$SIF" python -c "import os, sys; sys.path.append(os.environ['PRAGMALAB_PYLIB']); import gepa, openai, pandas, yaml; print('gepa', gepa.__file__, 'and openai', openai.__version__, 'OK')"
