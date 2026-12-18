#!/bin/bash
#SBATCH --job-name=v8-resume-artifact-check
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=alignment/v8/evidence/resume-artifact-check-%j.log
set -euo pipefail
phase1/envs/models/bin/python -u alignment/v8/verify_continuation_smoke_cpu.py
