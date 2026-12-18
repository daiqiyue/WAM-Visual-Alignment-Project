#!/bin/bash
#SBATCH --job-name=v95-reader-fixture
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v95_parallel_reader_use/CPU-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD/alignment"
phase1/envs/models/bin/python -u -m v95_parallel_reader_use.test_cpu
