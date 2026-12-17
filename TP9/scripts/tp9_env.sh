eval "$(mamba shell hook --shell bash)"
mamba activate tp6

export TP9_SHARED=${TP9_SHARED:-/mnt/hdd/homes/jromero/tp9}
export TP9_DATA=${TP9_DATA:-$TP9_SHARED}
export TP9_WORK=${TP9_WORK:-./work}
export HF_HUB_CACHE=${HF_HUB_CACHE:-$TP9_SHARED/hf_hub}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

mkdir -p logs runs figs "$TP9_WORK/preds"
