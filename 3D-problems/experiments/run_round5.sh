#!/usr/bin/env bash
# The fifth round (2026-12-31): MixFFN (15) and CLA with a 3x3x3 dynamic kernel + local branch (16), one run at a time.
# New checkpoints are stored in fp16 to fit the disk.
#   tmux new -s 3d_round5
#   bash ~/Convolutional-Linear-Attention/3D-problems/experiments/run_round5.sh 2>&1 | tee -a ~/3d_round5.log
# Two nodes: SCRIPTS=15_mixffn on one and SCRIPTS=16_dynkernel_local on the other (no configuration is in both).
# Rough time on one A100, from the training times of the same models (not measured): 15 ~45 h (of which ~20 h for the
# three fine runs), 16 ~30 h plus the cost of the 27-offset dynamic kernel (4.5x plain CLA's attention at 1-16K
# positions in the 2026-12-31 benchmark; 16 has no 10,240-position runs because they would not fit in memory).
# Finished runs are skipped, so running it again resumes. Do not pull 3D-problems/ or Module/ while it runs.
export HALF_CKPT=${HALF_CKPT:-1}
export SCRIPTS=${SCRIPTS:-"15_mixffn 16_dynkernel_local"}
bash "$(dirname "${BASH_SOURCE[0]}")/run_all.sh"
status=$?
"$(command -v python3)" "$(dirname "${BASH_SOURCE[0]}")/seeds.py"
exit $status
