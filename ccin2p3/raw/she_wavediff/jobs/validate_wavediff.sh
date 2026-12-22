#!/bin/bash
# Step 9 (SHE_Validation ValidatePSFResStarPos, WaveDiff mode) on one step-8 run.
# Submit from this jobs/ folder:
#
#   sbatch validate_wavediff.sh <ppo_hash> -r <run name> [-s stamp_size]
#   sbatch validate_wavediff.sh a0c6db68 -r training_config_baseline_123456 -s 32
#
# <run name> is a folder of <ppo>/wavediff_runs/ made by train_wavediff.sh. The
# chi2 is computed in the central <stamp_size> px cutout (default 20; the IAL
# uses the whole 32 px stamp). Outputs go to <run>/she_validation_s<stamp_size>_<job id>/:
# validate.log, validation_output_wavediff.xml and data/EUC_SHE_VALIDATION-DATA__*.fits.
#
# Step 9 reads the listfiles and VIS products of steps 1-6 from its workdir and
# writes its FITS table to <workdir>/data/. The output folder is therefore the
# workdir, with symlinks to <ppo>/workdir that are removed at the end.
#SBATCH --job-name=wd_validate
#SBATCH --ntasks=1
#SBATCH --mem 8G
#SBATCH --time=0-04:00
#SBATCH --hint=nomultithread
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-user=tobias.liaudat@cea.fr
#SBATCH --mail-type=ALL
#SBATCH -A euclid

PPO=${1:?usage: sbatch validate_wavediff.sh <ppo_hash> -r <run name> [-s stamp_size]}
shift
RUN=
STAMP=20
while getopts r:s: opt; do
  case $opt in
    r) RUN=$OPTARG ;;
    s) STAMP=$OPTARG ;;
    *) exit 1 ;;
  esac
done
[ -n "$RUN" ] || { echo "usage: sbatch validate_wavediff.sh <ppo_hash> -r <run name> [-s stamp_size]"; exit 1; }

PPODIR=/sps/euclid/Users/tliaudat/dr1/ppo_$PPO
PPOWORK=$PPODIR/workdir
RUNDIR=$PPODIR/wavediff_runs/$RUN
[ -f "$RUNDIR/wf_validation_dataset.h5" ] || { echo "no wf_validation_dataset.h5 in $RUNDIR"; exit 1; }
OUT=$RUNDIR/she_validation_s${STAMP}_$SLURM_JOB_ID
mkdir -p "$OUT/data" && cd "$OUT" || exit 1

ln -s "$PPOWORK"/she_select_exposures_for_fitting "$PPOWORK"/she_select_infoc_stars "$PPOWORK"/unzip_products_* .
find "$PPOWORK/data" -mindepth 1 -maxdepth 1 -exec ln -s -t data {} +

module purge
source /cvmfs/euclid-dev.in2p3.fr/EDEN-3.1/bin/activate
export User_area=/sps/euclid/Users/tliaudat/Work/Projects

E-Run SHE_Validation 10.5 SHE_Validation_ValidatePSFResStarPos --psf_fit_mode=WaveDiff \
    --workdir "$OUT" \
    --fitting_starcats "$RUNDIR/wf_validation_dataset.h5" \
    --vis_products she_select_exposures_for_fitting/selected_vis_products.xml \
    --starselection_catalogues she_select_infoc_stars/output_starcats.json \
    --she_validation_test_results_product validation_output_wavediff.xml \
    --stamp_size "$STAMP" \
    > validate.log 2>&1
STATUS=$?   # the job's exit status, which train_validate_plot.sh waits on

find "$OUT" -type l -delete
exit $STATUS
