#!/bin/bash
# DR1-report plots of a step-9 run made by validate_wavediff.sh. Submit from this jobs/ folder:
#
#   sbatch plot_she_validation.sh <ppo_hash> -r <run name> [-v validation_folder] [-b she_validation_clone]
#   sbatch plot_she_validation.sh a0c6db68 -r training_config_baseline_123456
#
# <validation_folder> is a she_validation_s<stamp_size>_<job id> folder of the run (default: the most
# recent one). The plots go to <validation_folder>/plots/, with plot.log. The script is SCRIPT below.
# It needs SHE_Validation_PSF from the branch feature-updated-psf-reports, as the 10.5 release that
# E-Run provides lacks its plot functions: give a clone of that branch with -b, or set
# SHE_VALIDATION_CLONE below. The clone needs no build; E-Run provides the other dependencies.
#SBATCH --job-name=wd_plot_validation
#SBATCH --ntasks=1
#SBATCH --mem 8G
#SBATCH --time=0-01:00
#SBATCH --hint=nomultithread
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-user=tobias.liaudat@cea.fr
#SBATCH --mail-type=ALL
#SBATCH -A euclid

SCRIPT=/sps/euclid/Users/tliaudat/dr1/ppo_a0c6db68/wavediff_runs/scripts/plot_she_validation.py
SHE_VALIDATION_CLONE=SHE_VALIDATION_CLONE=/sps/euclid/Users/tliaudat/dr1/SHE_Validation_reports   # clone of SHE_Validation on feature-updated-psf-reports

PPO=${1:?usage: sbatch plot_she_validation.sh <ppo_hash> -r <run name> [-v validation_folder] [-b she_validation_clone]}
shift
RUN=
VALIDATION=
while getopts r:v:b: opt; do
  case $opt in
    r) RUN=$OPTARG ;;
    v) VALIDATION=$OPTARG ;;
    b) SHE_VALIDATION_CLONE=$OPTARG ;;
    *) exit 1 ;;
  esac
done
[ -n "$RUN" ] || { echo "usage: sbatch plot_she_validation.sh <ppo_hash> -r <run name> [-v validation_folder] [-b she_validation_clone]"; exit 1; }
[ -d "$SHE_VALIDATION_CLONE/SHE_Validation_PSF" ] || { echo "no clone of SHE_Validation (branch feature-updated-psf-reports): give it with -b or set SHE_VALIDATION_CLONE"; exit 1; }
[ -f "$SCRIPT" ] || { echo "no plot script: $SCRIPT"; exit 1; }

RUNDIR=/sps/euclid/Users/tliaudat/dr1/ppo_$PPO/wavediff_runs/$RUN
if [ -n "$VALIDATION" ]; then
  VALDIR=$RUNDIR/$VALIDATION
else
  VALDIR=$(ls -dt "$RUNDIR"/she_validation_s* 2>/dev/null | head -1)
fi
[ -d "$VALDIR/data" ] || { echo "no step-9 output in ${VALDIR:-$RUNDIR}"; exit 1; }
mkdir -p "$VALDIR/plots"

module purge
source /cvmfs/euclid-dev.in2p3.fr/EDEN-3.1/bin/activate
export User_area=/sps/euclid/Users/tliaudat/Work/Projects

E-Run SHE_Validation 10.5 python "$SCRIPT" "$VALDIR" --she_validation "$SHE_VALIDATION_CLONE" \
    > "$VALDIR/plots/plot.log" 2>&1
