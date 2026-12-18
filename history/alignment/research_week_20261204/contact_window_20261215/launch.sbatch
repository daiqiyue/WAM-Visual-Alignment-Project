#!/bin/bash
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --qos=coe-ice
#SBATCH --job-name=ol-when
#SBATCH --constraint=gold6226
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:12:00
#SBATCH --open-mode=append
#SBATCH --no-requeue
#SBATCH --output=/path/to/Conv_AI/alignment/research_week_20261204/contact_window_20261215/slurm.log
set -euo pipefail
umask 077
export ND=/path/to/Conv_AI/alignment/research_week_20261204/contact_window_20261215
export TF=$ND/../terminal_guidance_20261215
export HOME=$(mktemp -d)
export XDG_CACHE_HOME="$HOME" TMPDIR="$HOME" TEMP="$HOME" MPLCONFIGDIR="$HOME" TORCH_HOME="$HOME" PYTHONDONTWRITEBYTECODE=1
echo "LAUNCH $SLURM_JOB_ID $* $(hostname) $(date -Iseconds)"
start_gpu=${CUDA_VISIBLE_DEVICES:-}
. /path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/second_grasp/cpu.sh
g="$TF"
dir="$PWD/alignment/research_week_20261204"
bd="$dir/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named"
export PYTHONPATH="$HOME:$g:$bd/response_20261215:$bd:$dir/phase_policy_20261215:$PYTHONPATH"
py=phase1/envs/models/bin/python
$py -B - <<'PY'
import fcntl,os,zipfile,pathlib
with open(os.environ['ND']+'/sources.zip','rb')as f:
 fcntl.flock(f,fcntl.LOCK_SH)
 with zipfile.ZipFile(f)as z:
    assert all(pathlib.Path(k).name==k for k in z.namelist())
    z.extractall(os.environ['HOME'])
PY
if [[ "$1" == actor* ]];then
    export CUDA_VISIBLE_DEVICES="$start_gpu" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4
    export __GL_THREADED_OPTIMIZATIONS=0 __GL_SHADER_DISK_CACHE=0
    export PYTHONPATH="$HOME:$g:$bd/response_20261215:$bd:$dir/object_binding_20261213/contact_deadline:$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
    export SLURM_JOB_END_TIME=${SLURM_JOB_END_TIME:-$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e)" +%s)}
    export DIT4DIT_ROBOT_DIR="/tmp/researcher_cosmos_${SLURM_JOB_ID}/robot"
    cp "$TF/node_copy.py" "$HOME/node_copy.py"
    $py -Bu "$HOME/render_check.py"
    $py -Bu "$HOME/node_copy.py"
    trap '$py -Bu "$HOME/node_copy.py" finish' EXIT
fi
$py -Bu "$HOME/$1.py" "${@:2}"
echo "COMPLETED $SLURM_JOB_ID $* $(date -Iseconds)"
