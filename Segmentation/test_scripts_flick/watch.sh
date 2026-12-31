#!/usr/bin/env bash
# Slack messages for run_flick_and_seeds.sh:  tmux new -d -s slack_flick "bash <this file> 2>&1 | tee -a ~/slack_flick.log"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export WATCH_LOG=$HOME/seg_flick.log WATCH_SESSION=flick_seg WATCH_NAME="FLICK + seeds suite (segmentation)"
export WATCH_RUNS=$HERE/runs.txt PYTHONDONTWRITEBYTECODE=1
exec python3 -u "$HERE/../test_scripts_sameinit/slack_watch.py"
