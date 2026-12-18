#!/bin/bash
#SBATCH --job-name=sv-location
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --qos=coc-ice
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:19:00
#SBATCH --no-requeue
#SBATCH --output=/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/site_value_20261214/check-%j.log
set -eu
umask 077
export CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
py="$SLURM_SUBMIT_DIR/phase1/envs/models/bin/python"
cd "/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/site_value_20261214"
export XDG_CACHE_HOME=$(mktemp -d)
export HOME="$XDG_CACHE_HOME"
export TEMP="$XDG_CACHE_HOME" TMPDIR="$XDG_CACHE_HOME"
export MPLBACKEND=Agg
date
for file in "$@"; do
 echo "Running $file"
 case "$file" in
  stage|fit|test|external|verify|analysis|plots|audit|budget|assemble|distribution|sanity) "$py" -Bu "$file.py" ;;
  typeset) /usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3 -Bu typeset.py ;;
  *) exit 22;;
 esac
done
date
