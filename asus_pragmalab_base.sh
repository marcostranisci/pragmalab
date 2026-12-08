#!/bin/bash
#SBATCH --job-name=pragmalab_base
#SBATCH --output=pragmalab_base_%j.out
#SBATCH --error=pragmalab_base_%j.err
#SBATCH --cpus-per-task=10
#SBATCH --nodes=1
#SBATCH --nodelist=asus1
#SBATCH --partition=asus1
#SBATCH --time=08:30:00

# Base-model replies with vLLM on asus1, set up like asus_marco.sh: Miniconda and
# the environment live on the node's local disk (/temp), the project is copied
# there, and results are copied back to the project folder.
#
# Submit from the project root:
#   sbatch asus_pragmalab_base.sh                                         # all models, both stages
#   sbatch --export=ALL,CONFIG=config_test.yml asus_pragmalab_base.sh     # smoke test (0.5B models)
#   sbatch --export=ALL,MODELS="qwen2_5_7b_base",STAGE=first asus_pragmalab_base.sh
#
# Variables (all optional):
#   CONFIG         config file                       (default config_base.yml)
#   MODELS         space-separated model names       (default: every model in CONFIG)
#   STAGE          first | follow_up | both          (default both)
#   VLLM_PIP_ARGS  how to pip-install vLLM           (default "vllm"); e.g. for CUDA 13 wheels:
#                  "vllm --extra-index-url https://wheels.vllm.ai/nightly/cu130"
#   REINSTALL=1    rebuild the conda env
#   CLEANUP=1      delete env, model cache and work dir at the end (as asus_marco.sh did);
#                  by default they are kept so the next run skips install and downloads.
# Re-submitting the same command resumes: rows already generated are skipped.

set -euo pipefail

CONFIG="${CONFIG:-config_base.yml}"
STAGE="${STAGE:-both}"
VLLM_PIP_ARGS="${VLLM_PIP_ARGS:-vllm}"
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"

BASE=/temp/${USER}_pragmalab
CONDA_DIR=$BASE/miniconda
ENV_DIR=$BASE/env
WORK=$BASE/work
export CONDA_PKGS_DIRS=$BASE/conda_pkgs
export PIP_CACHE_DIR=$BASE/pip_cache
export HF_HOME=$BASE/hf_cache                # model downloads (~16 GB per 8B model)
export TMPDIR=$BASE/tmp TMP=$BASE/tmp TEMP=$BASE/tmp TMP_DIR=$BASE/tmp
mkdir -p "$BASE" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$HF_HOME" "$TMPDIR" "$WORK"

echo "START: $(date) on $(hostname), job ${SLURM_JOB_ID:-local}"
echo "project: $PROJECT_DIR | config: $CONFIG | stage: $STAGE"
nvidia-smi || echo "WARNING: nvidia-smi failed"

# --- Miniconda (once) ---------------------------------------------------------
ARCH=$(uname -m)                              # aarch64 on asus1
if [[ ! -x "$CONDA_DIR/bin/conda" ]]; then
    echo "installing Miniconda ($ARCH)"
    INSTALLER=Miniconda3-py312_26.1.1-1-Linux-${ARCH}.sh
    wget -q -O "$BASE/$INSTALLER" "https://repo.anaconda.com/miniconda/$INSTALLER"
    bash "$BASE/$INSTALLER" -b -p "$CONDA_DIR"
    rm -f "$BASE/$INSTALLER"
fi
set +u                                         # conda activation scripts use unset variables
source "$CONDA_DIR/etc/profile.d/conda.sh"
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main >/dev/null 2>&1 || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r >/dev/null 2>&1 || true

# --- environment (once) ---------------------------------------------------------
if [[ "${REINSTALL:-0}" == "1" ]]; then rm -rf "$ENV_DIR"; fi
if [[ ! -d "$ENV_DIR" ]]; then
    echo "creating env and installing vLLM: pip install $VLLM_PIP_ARGS"
    conda create -y -p "$ENV_DIR" python=3.12
    conda activate "$ENV_DIR"
    pip install --upgrade pip
    # shellcheck disable=SC2086
    pip install $VLLM_PIP_ARGS
    pip install "bitsandbytes>=0.46.1" mistral_common pandas pyyaml huggingface_hub
else
    conda activate "$ENV_DIR"
fi
set -u

echo "testing the environment"
python - <<'EOF'
import torch, vllm, bitsandbytes
print("vllm", vllm.__version__, "| torch", torch.__version__, "| CUDA", torch.version.cuda,
      "| bitsandbytes", bitsandbytes.__version__)
assert torch.cuda.is_available(), "torch sees no GPU: wrong vLLM/torch build for this node (see VLLM_PIP_ARGS)"
print("GPU:", torch.cuda.get_device_name(0), "| capability", torch.cuda.get_device_capability(0))
EOF

# --- Hugging Face token for gated models (Llama); never printed --------------------
if [[ -z "${HF_TOKEN:-}" && -f "$HOME/.cache/huggingface/token" ]]; then
    HF_TOKEN=$(cat "$HOME/.cache/huggingface/token"); export HF_TOKEN
fi
[[ -n "${HF_TOKEN:-}" ]] || echo "WARNING: no HF token (run 'huggingface-cli login' once): gated models will fail"

# --- copy the project to local disk ---------------------------------------------------
cd "$PROJECT_DIR"
read -r FIRST_DIR FOLLOW_DIR < <(python -c "
import yaml; o = yaml.safe_load(open('$CONFIG'))['output']
print(o.get('first_replies_dir', 'output/first_replies'), o['dir'])")
ALL_MODELS=$(python -c "
import yaml; print(' '.join(m['name'] for m in yaml.safe_load(open('$CONFIG'))['models']))")
MODELS="${MODELS:-$ALL_MODELS}"

mkdir -p "$WORK/project"
rsync -a src data "$CONFIG" "$WORK/project/"
for d in "$FIRST_DIR" "$FOLLOW_DIR"; do          # earlier results, so the run resumes
    if [[ -d "$d" ]]; then mkdir -p "$WORK/project/$d"; rsync -a "$d/" "$WORK/project/$d/"; fi
done

copy_back() {
    cd "$WORK/project" 2>/dev/null || return 0
    for d in "$FIRST_DIR" "$FOLLOW_DIR"; do
        if [[ -d "$d" ]]; then mkdir -p "$PROJECT_DIR/$d"; rsync -a "$d/" "$PROJECT_DIR/$d/"; fi
    done
    echo "results copied to $PROJECT_DIR ($FIRST_DIR, $FOLLOW_DIR)"
}
trap copy_back EXIT                              # also when the job fails or times out

# --- generate: one process per model (vLLM frees GPU memory reliably only on exit) --------
cd "$WORK/project"
for M in $MODELS; do
    if [[ "$STAGE" == "first" || "$STAGE" == "both" ]]; then
        echo "=== $M: first replies ($(date)) ==="
        python src/generate_first_replies.py --config "$CONFIG" --models "$M"
    fi
    if [[ "$STAGE" == "follow_up" || "$STAGE" == "both" ]]; then
        echo "=== $M: follow-up replies ($(date)) ==="
        python src/generate_follow_up_replies.py --config "$CONFIG" --models "$M"
    fi
    copy_back
done

echo "FINISH: $(date)"

if [[ "${CLEANUP:-0}" == "1" ]]; then
    copy_back
    trap - EXIT
    cd /temp
    rm -rf "$BASE"
    echo "removed $BASE"
fi
echo "DONE"
