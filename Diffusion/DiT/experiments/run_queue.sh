#!/usr/bin/env bash
# Run several experiment scripts one after the other on this GPU. A failed run does not stop the next one.
#
#   tmux new -d -s cla_queue 'bash ~/Convolutional-Linear-Attention/Diffusion/DiT/experiments/run_queue.sh \
#       19_dit_b2_cla_dynkernel3 18_dit_b2_cla_dynkernel2 14_dit_b2_cla_focused'
#
# Status: ~/dit_queue.log. Output of each run: ~/dit_<script>.log.
# After a crash or restart, run the same command again: finished training runs and evaluations are skipped, but an
# interrupted training starts over (train.py cannot resume).
# Every run loads the code when it starts: do not edit or pull Module/ or Diffusion/DiT/ while the queue is running.

set -uo pipefail
DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STATUS=$HOME/dit_queue.log
[ $# -gt 0 ] || { echo "usage: run_queue.sh <script name> ..." >&2; exit 2; }
for NAME in "$@"; do
  [ -f "$DIR/$NAME.sh" ] || { echo "no such script: $DIR/$NAME.sh" >&2; exit 2; }
done

say() { echo "$(date '+%F %T %Z')  $*" | tee -a "$STATUS"; }
FAILED=0
say "QUEUE START  $*"
for NAME in "$@"; do
  say "START  $NAME"
  if bash "$DIR/$NAME.sh" >> "$HOME/dit_$NAME.log" 2>&1; then
    say "DONE   $NAME"
  else
    say "FAILED $NAME (exit $?), see ~/dit_$NAME.log"
    FAILED=$((FAILED + 1))
  fi
done
say "QUEUE END  $FAILED failed"
exit "$FAILED"
