#!/bin/bash
# Step 8 (TrainWaveDiffPSF) on one PPO. Submit from this jobs/ folder:
#
#   sbatch train_wavediff.sh <ppo_hash> [-t training_config] [-d data_config] [-q quality_control_config] [-s she_psf_dataset.npy]
#   sbatch train_wavediff.sh a0c6db68 -t ../configs/training_config_lr_low.yaml
#
# Configs not given default to ../configs/*_baseline.yaml. Each run writes to
# its own folder, <ppo>/wavediff_runs/<training config name>_<job id>/, and
# keeps the configs it used in its config/ folder. The dataset defaults to
# <ppo>/workdir/she_psf_dataset.npy; -s takes one made by prepare_wavediff.sh.
#SBATCH --job-name=wd_train
#SBATCH --gpus 1
#SBATCH --mem 32G
#SBATCH --cpus-per-task=5
#SBATCH -p gpu_v100
#SBATCH --hint=nomultithread
#SBATCH --time=0-20:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-user=tobias.liaudat@cea.fr
#SBATCH --mail-type=ALL
#SBATCH -A euclid

PPO=${1:?usage: sbatch train_wavediff.sh <ppo_hash> [-t training] [-d data] [-q quality_control] [-s dataset]}
shift
CONFIGS=$SLURM_SUBMIT_DIR/../configs
TRAINING=$CONFIGS/training_config_baseline.yaml
DATA=$CONFIGS/data_config_baseline.yaml
QC=$CONFIGS/quality_control_config_baseline.yaml
DATASET=
while getopts t:d:q:s: opt; do
  case $opt in
    t) TRAINING=$OPTARG ;;
    d) DATA=$OPTARG ;;
    q) QC=$OPTARG ;;
    s) DATASET=$OPTARG ;;
    *) exit 1 ;;
  esac
done
TRAINING=$(realpath "$TRAINING"); DATA=$(realpath "$DATA"); QC=$(realpath "$QC")

PPODIR=/sps/euclid/Users/tliaudat/dr1/ppo_$PPO
DATASET=${DATASET:-$PPODIR/workdir/she_psf_dataset.npy}
[ -f "$DATASET" ] || { echo "no dataset: $DATASET"; exit 1; }
DATASET=$(realpath "$DATASET")
OUT=$PPODIR/wavediff_runs/$(basename "$TRAINING" .yaml)_$SLURM_JOB_ID
mkdir -p "$OUT/config"
cp "$QC" "$OUT/config/"   # step 8 copies the training and data configs itself

module purge
source /sps/euclid/OU-SHE/SHE_PSF_WaveDiff/env-dev-tl.sh

TF_CPP_MIN_LOG_LEVEL=3 python -m SHE_PSF_WaveDiff.TrainWaveDiffPSF \
    --workdir "$OUT" \
    --she_psf_dataset "$DATASET" \
    --training_config "$TRAINING" \
    --data_config "$DATA" \
    --quality_control_config "$QC" \
    > "$OUT/train.log" 2>&1
