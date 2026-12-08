#!/bin/bash -l
# Download models from Hugging Face into plain folders on scratch, check they load offline,
# and archive them on LUMI-O. Login node, in tmux, from the repo root:
#   bash lumi/01_download_models.sh                       every model in lumi/config_lumi.yml
#   bash lumi/01_download_models.sh llama3_70b_base ...   only these names
# Gated models (Llama 3.1): first accept the license on each model's Hugging Face
# page, then once:  singularity exec $SIF hf auth login   (the token is kept in $HF_HOME).
# A model already downloaded and archived is skipped. Sizes: ~16 GB per 8B, 48-65 GB per ~27B, ~141 GB per 70B.
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$REPO"
module load lumio

LINES=(); while IFS= read -r l; do LINES+=("$l"); done < <(list_models "$@")
(( ${#LINES[@]} )) || exit 1
mkdir -p "$MODELS_DIR" "$HF_HOME"
rclone mkdir "$LUMIO_REMOTE:$BUCKET"

for line in "${LINES[@]}"; do
    IFS=$'\t' read -r key name gpus fmt excl <<< "$line"
    dest=$MODELS_DIR/$key
    remote="$LUMIO_REMOTE:$BUCKET/models/$key"

    if [[ -f $dest/.download_ok ]] && rclone lsf "$remote/.download_ok" 2>/dev/null | grep -q .; then
        echo "== $key ($name): already downloaded and on LUMI-O, skipping"
        continue
    fi

    echo "== $key: downloading $name"
    EXCL=()
    if [[ $excl != - ]]; then
        IFS=, read -ra pats <<< "$excl"
        for p in "${pats[@]}"; do EXCL+=(--exclude "$p"); done
    fi
    singularity exec "$SIF" hf download "$name" --local-dir "$dest" "${EXCL[@]}"
    rm -rf "$dest/.cache"            # hf's bookkeeping, not part of the model

    # Check it loads with no network, exactly as the GPU jobs will load it.
    HF_HUB_OFFLINE=1 singularity exec "$SIF" python - "$dest" "$name" "$fmt" <<'PY'
import glob, os, sys
from transformers import AutoConfig, AutoTokenizer
path, name, fmt = sys.argv[1:4]
weights = glob.glob(os.path.join(path, "*.safetensors"))
assert weights, f"no *.safetensors in {path}: check download_exclude in the config"
cfg = AutoConfig.from_pretrained(path)
tok = AutoTokenizer.from_pretrained(path)
gb = sum(os.path.getsize(w) for w in weights) / 1e9
print(f"   offline load OK: {name} | {cfg.model_type} | {len(weights)} weight files, {gb:.1f} GB | "
      f"chat template: {'yes' if tok.chat_template else 'no'} | prompt_format: {fmt}")
if fmt == "chat" and not tok.chat_template:
    sys.exit(f"!! {name} has no chat template but prompt_format is chat")
PY
    date -Is > "$dest/.download_ok"
    echo "$name" >> "$dest/.download_ok"

    echo "   archiving on LUMI-O: $remote"
    # Weights first and checked, the completion marker last: an interrupted upload never
    # leaves a marker next to incomplete weights.
    rclone copy --transfers 8 --s3-chunk-size 64M --exclude .download_ok "$dest" "$remote"
    rclone check --one-way --exclude .download_ok "$dest" "$remote"
    rclone copy "$dest/.download_ok" "$remote/"
    echo "   $(du -sh "$dest" | cut -f1) on scratch, checked on LUMI-O"
done
echo "done"
