# Sourced by lumi/03_generate.slurm: GPU libraries, node-local caches, output folder.
module purge
module use /appl/local/laifs/modules
module load lumi-aif-singularity-bindings
source "$SLURM_SUBMIT_DIR/lumi/config.sh"      # again: the bindings module may have set SINGULARITY_BIND

: "${MODEL_KEY:?submit with: bash lumi/submit_all.sh smoke|generate [names...]}"
export MODEL_KEY
export MODEL_PATH=$MODELS_DIR/$MODEL_KEY
if [[ ! -f $MODEL_PATH/.download_ok ]]; then
    echo "!! $MODEL_KEY is not on scratch: bash lumi/02_stage_models.sh $MODEL_KEY"
    exit 1
fi

# Smoke tests write to their own folder, so they never mix with (or count as) the real run.
if [[ ${SMOKE:-0} == 1 ]]; then export PRAGMALAB_OUT=$SMOKE_OUT; else export PRAGMALAB_OUT=$OUT; fi

# Caches in node-local /tmp: MIOpen's file-locked database can hang on Lustre, and
# compile caches written by many jobs at once are best kept apart.
export JOBTMP=/tmp/$USER-pragmalab-${SLURM_JOB_ID}
export MIOPEN_USER_DB_PATH=$JOBTMP/miopen MIOPEN_CUSTOM_CACHE_DIR=$JOBTMP/miopen
export VLLM_CACHE_ROOT=$JOBTMP/vllm TRITON_CACHE_DIR=$JOBTMP/triton
mkdir -p "$MIOPEN_USER_DB_PATH" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR"
trap 'rm -rf "$JOBTMP"' EXIT

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # the model is a local folder (steps 01/02)
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn        # tensor-parallel workers (~27B and 70B models)
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK
echo "job ${SLURM_JOB_ID} on $(hostname), $(date -Is), GPUs: ${SLURM_GPUS_ON_NODE:-?}"
echo "model=$MODEL_KEY path=$MODEL_PATH sif=$SIF out=$PRAGMALAB_OUT smoke=${SMOKE:-0}"
