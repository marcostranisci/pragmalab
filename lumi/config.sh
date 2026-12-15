# Source this from every LUMI script:  source lumi/config.sh   (from the repository root)
# Same layout as llmpedia/lumi: code in /project, data on /scratch, durable copy on LUMI-O.
export PROJECT=${PROJECT:-project_465003577}
export LUMIO_REMOTE=lumi-465003577-private   # rclone remote created by lumio-conf (check: rclone listremotes)
export BUCKET=pragmalab                      # S3 bucket names: lowercase, digits, hyphens

# Container: the LUMI AI Factory image (vLLM built for MI250X) + pandas, pyyaml, mistral_common.
# Same pinned base as llmpedia. The llmpedia image works too:  export SIF=.../llmpedia_vllm.sif
export BASE_SIF=/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t211-20261028_090706/lumi-multitorch-full-u24r72f21m50t211-20261028_090706.sif
export SIF=${SIF:-/project/$PROJECT/$USER/containers/pragmalab_vllm.sif}

export REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export CONFIG=${CONFIG:-$REPO/lumi/config_lumi.yml}   # models, prompts, sampling: one file
export WORK=/scratch/$PROJECT/$USER/pragmalab        # scratch is purged: LUMI-O is the durable copy
# One output folder per set of posts. posts1000 = data/seed_posts_1000.csv (the posts in
# config_lumi.yml); the earlier 600-post run is in $WORK/outputs and LUMI-O pragmalab/outputs.
export RUN=${RUN:-posts1000}
export OUT=$WORK/outputs_$RUN                        # -> first_replies/, follow_up/, classification/
export SMOKE_OUT=$WORK/smoke_$RUN                    # smoke tests, same layout
export MODELS_DIR=$WORK/models                       # -> $MODELS_DIR/<name>/ (plain weight folders)
export HF_HOME=$WORK/hf_home                         # HF token and cache, off $HOME

# Span task (spans/, lumi/05_spans.slurm): GEPA prompt optimisation and prediction on unseen sentences.
# gepa (pure Python) is installed next to the image by lumi/00b_pylib.sh, so the image needs no rebuild;
# the code adds this folder to its path itself (the image sets its own PYTHONPATH).
export PRAGMALAB_PYLIB=/project/$PROJECT/$USER/containers/pylib
export SPANS_OUT=${SPANS_OUT:-$WORK/spans}           # -> <version>/<task>__<reflector>/fold<k>|all/, analysis/, unseen/
export SPANS_MODELS=${SPANS_MODELS:-"qwen2_5_7b llama3_8b ministral"}  # models of spans/config.yml, one GCD each

export CPUS_PER_GPU=7 MEM_PER_GPU=60                 # one small-g billing slice per GCD

# Lustre paths visible inside the container (/scratch etc. are links into /pfs).
# If the bindings module (lumi-aif-singularity-bindings) already set them, keep its list.
case ",${SINGULARITY_BIND:-}," in
    *,/pfs,*|*,/pfs:*) ;;
    *) export SINGULARITY_BIND=${SINGULARITY_BIND:+$SINGULARITY_BIND,}/pfs,/scratch,/project,/projappl,/flash,/appl ;;
esac

# Model list from the config, one tab-separated line each: name, hf_repo_id, GPUs, prompt_format, excludes.
#   list_models [names...]
list_models() { singularity exec "$SIF" python "$REPO/lumi/tools.py" list --config "$CONFIG" "$@"; }
