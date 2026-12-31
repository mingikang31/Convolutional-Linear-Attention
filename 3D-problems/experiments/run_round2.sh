#!/usr/bin/env bash
# The second round: scripts 06-10, one run at a time. New checkpoints are stored in fp16 to fit the disk.
#   tmux new -s 3d_round2
#   bash ~/Convolutional-Linear-Attention/3D-problems/experiments/run_round2.sh 2>&1 | tee -a ~/3d_round2.log
# Finished runs are skipped, so running it again resumes.
export HALF_CKPT=${HALF_CKPT:-1}
export SCRIPTS=${SCRIPTS:-"06_local_kernel 07_seeds_video 08_seeds_spleen 09_feature_maps 10_seeds_local"}
bash "$(dirname "${BASH_SOURCE[0]}")/run_all.sh"
status=$?
"$(command -v python3)" "$(dirname "${BASH_SOURCE[0]}")/seeds.py"
exit $status
