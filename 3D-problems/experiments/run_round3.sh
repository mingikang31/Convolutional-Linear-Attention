#!/usr/bin/env bash
# The third round: FLICK (scripts 11-13), one run at a time. New checkpoints are stored in fp16 to fit the disk.
#   tmux new -s 3d_round3
#   bash ~/Convolutional-Linear-Attention/3D-problems/experiments/run_round3.sh 2>&1 | tee -a ~/3d_round3.log
# Finished runs are skipped, so running it again resumes.
export HALF_CKPT=${HALF_CKPT:-1}
export SCRIPTS=${SCRIPTS:-"11_flick 12_flick_seeds 13_flick_fine"}
bash "$(dirname "${BASH_SOURCE[0]}")/run_all.sh"
status=$?
"$(command -v python3)" "$(dirname "${BASH_SOURCE[0]}")/seeds.py"
exit $status
