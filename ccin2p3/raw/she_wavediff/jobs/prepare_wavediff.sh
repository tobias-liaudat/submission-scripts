#!/bin/bash
# Step 7 (PreparePSFTraining) on one PPO. Submit from this jobs/ folder:
#
#   sbatch prepare_wavediff.sh <ppo_hash> [-p quality_control_config_prepare] [-t training_config]
#   sbatch prepare_wavediff.sh a0c6db68 -p ../configs/quality_control_config_prepare_strict.yaml
#
# Configs not given default to ../configs/*_baseline.yaml (the training config
# only sets the stamp size). Steps 1-6 must have run in <ppo>/workdir. Each run
# writes to its own folder, <ppo>/datasets/<prepare config name>_<job id>/:
# she_psf_dataset.npy, qc_result.npz, prepare.log and a copy of the configs.
# Train on it with: sbatch train_wavediff.sh <ppo_hash> -s <that folder>/she_psf_dataset.npy
#SBATCH --job-name=wd_prepare
#SBATCH --ntasks=1
#SBATCH --mem 32G
#SBATCH --time=0-02:00
#SBATCH --hint=nomultithread
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-user=tobias.liaudat@cea.fr
#SBATCH --mail-type=ALL
#SBATCH -A euclid

PPO=${1:?usage: sbatch prepare_wavediff.sh <ppo_hash> [-p quality_control_prepare] [-t training]}
shift
CONFIGS=$SLURM_SUBMIT_DIR/../configs
QC_PREPARE=$CONFIGS/quality_control_config_prepare_baseline.yaml
TRAINING=$CONFIGS/training_config_baseline.yaml
while getopts p:t: opt; do
  case $opt in
    p) QC_PREPARE=$OPTARG ;;
    t) TRAINING=$OPTARG ;;
    *) exit 1 ;;
  esac
done
QC_PREPARE=$(realpath "$QC_PREPARE"); TRAINING=$(realpath "$TRAINING")

PPODIR=/sps/euclid/Users/tliaudat/dr1/ppo_$PPO
OUT=$PPODIR/datasets/$(basename "$QC_PREPARE" .yaml)_$SLURM_JOB_ID
mkdir -p "$OUT/config"
cp "$QC_PREPARE" "$TRAINING" "$OUT/config/"

module purge
source /cvmfs/euclid-dev.in2p3.fr/EDEN-3.1/bin/activate
export User_area=/sps/euclid/Users/tliaudat/Work/Projects

E-Run SHE_PSF_WaveDiff 1.0 PreparePSFTraining \
    --workdir "$PPODIR/workdir" \
    --detregion_listfile preprocess_ccds.reduce/detregion_images.json \
    --catalogue_listfile preprocess_ccds.reduce/detregion_catalogue.json \
    --psf_calibration_product None \
    --number_of_detectors 144 \
    --number_of_exposures 4 \
    --training_config "$TRAINING" \
    --quality_control_config_prepare "$QC_PREPARE" \
    --qc_result_dataset "$OUT/qc_result.npz" \
    --she_psf_dataset "$OUT/she_psf_dataset.npy" \
    > "$OUT/prepare.log" 2>&1
