#!/usr/bin/env bash
# The fourth round: script 14, one run at a time. New checkpoints are stored in fp16 to fit the disk.
#   tmux new -s 3d_round4
#   bash ~/Convolutional-Linear-Attention/3D-problems/experiments/run_round4.sh 2>&1 | tee -a ~/3d_round4.log
# Finished runs are skipped, so running it again resumes.
export HALF_CKPT=${HALF_CKPT:-1}
export SCRIPTS=${SCRIPTS:-"14_local_kernel_fine"}
bash "$(dirname "${BASH_SOURCE[0]}")/run_all.sh"
status=$?
"$(command -v python3)" "$(dirname "${BASH_SOURCE[0]}")/seeds.py"
exit $status
