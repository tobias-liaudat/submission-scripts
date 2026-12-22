#!/bin/bash
# Step 8, step 9 and the DR1-report plots on one PPO: submits train_wavediff.sh, validate_wavediff.sh and
# plot_she_validation.sh, each one starting when the previous one succeeds. Run it on the login node (not
# with sbatch):
#
#   ./train_validate_plot.sh <ppo_hash> [-t training_config] [-d data_config] [-q quality_control_config]
#                            [-s she_psf_dataset.npy] [-c stamp_size] [-b she_validation_clone]
#   ./train_validate_plot.sh a0c6db68 -t ../configs/training_config_renorm_loss.yaml -c 32
#
# -t, -d, -q and -s go to train_wavediff.sh, -c to validate_wavediff.sh (its -s) and -b to
# plot_she_validation.sh. Options not given take the defaults of those jobs. If a job fails, SLURM
# cancels the ones after it.

JOBS=$(dirname "$(realpath "$0")")
USAGE="usage: ./train_validate_plot.sh <ppo_hash> [-t training] [-d data] [-q quality_control] [-s dataset] [-c stamp_size] [-b she_validation_clone]"
PPO=${1:?$USAGE}
shift
TRAINING=$JOBS/../configs/training_config_baseline.yaml
TRAIN_OPTS=()
STAMP=20
PLOT_OPTS=()
while getopts t:d:q:s:c:b: opt; do
  case $opt in
    t) TRAINING=$OPTARG ;;
    d | q | s) [ -f "$OPTARG" ] || { echo "no file: $OPTARG"; exit 1; }; TRAIN_OPTS+=("-$opt" "$(realpath "$OPTARG")") ;;
    c) STAMP=$OPTARG ;;
    b) PLOT_OPTS=(-b "$(realpath "$OPTARG")") ;;
    *) echo "$USAGE"; exit 1 ;;
  esac
done
[ -f "$TRAINING" ] || { echo "no file: $TRAINING"; exit 1; }
TRAINING=$(realpath "$TRAINING")

# the jobs read ../configs/ and write logs/ relative to the folder they are submitted from
cd "$JOBS" || exit 1
CHAIN=(--parsable --kill-on-invalid-dep=yes)

TRAIN_ID=$(sbatch --parsable train_wavediff.sh "$PPO" -t "$TRAINING" "${TRAIN_OPTS[@]}") || exit 1
TRAIN_ID=${TRAIN_ID%%;*}
RUN=$(basename "$TRAINING" .yaml)_$TRAIN_ID   # the folder train_wavediff.sh writes to

VALIDATE_ID=$(sbatch "${CHAIN[@]}" --dependency=afterok:"$TRAIN_ID" validate_wavediff.sh "$PPO" -r "$RUN" -s "$STAMP") || exit 1
VALIDATE_ID=${VALIDATE_ID%%;*}
VALIDATION=she_validation_s${STAMP}_$VALIDATE_ID   # the folder validate_wavediff.sh writes to

PLOT_ID=$(sbatch "${CHAIN[@]}" --dependency=afterok:"$VALIDATE_ID" plot_she_validation.sh "$PPO" -r "$RUN" -v "$VALIDATION" "${PLOT_OPTS[@]}") || exit 1
PLOT_ID=${PLOT_ID%%;*}

echo "run folder: /sps/euclid/Users/tliaudat/dr1/ppo_$PPO/wavediff_runs/$RUN"
echo "  train     $TRAIN_ID"
echo "  validate  $VALIDATE_ID  -> $VALIDATION/"
echo "  plots     $PLOT_ID  -> $VALIDATION/plots/"
