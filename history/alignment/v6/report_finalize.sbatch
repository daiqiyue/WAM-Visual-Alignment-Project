#!/bin/bash
#SBATCH --job-name=v6-report-final
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=alignment/v6/evidence/finalize-%j.log
set -euo pipefail
python3 alignment/v6/refresh_report.py
sacct -j 6834639,6834842,6835102 -nP -X --format=JobIDRaw,State,ElapsedRaw,AllocTRES,ExitCode > alignment/v6/evidence/GPU_accounting_final_snapshot.txt
