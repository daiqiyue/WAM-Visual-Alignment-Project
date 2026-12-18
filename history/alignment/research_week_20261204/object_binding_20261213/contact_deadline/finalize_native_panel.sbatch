#!/bin/bash
#SBATCH --job-name=cosmos-paired-native-report
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=5G
#SBATCH --time=00:12:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/object_binding_20261213/contact_deadline/finalize-native-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
base=alignment/research_week_20261204/object_binding_20261213/contact_deadline
python3 -Bu "$base/finalize_panel.py" --original 7733952 7733953 7733954 7733955 7733957 --recovered "$@" --out "$base/native_panel/verified.json"
python3 -Bu "$base/describe_native_panel.py" "$base/native_panel/verified.json"
