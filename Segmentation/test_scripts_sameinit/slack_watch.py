#!/usr/bin/env python3
"""Slack messages about the sameinit suite, through ~/Slack-Integration/notify.py. Only reads the suite's files.

    tmux new -d -s slack_watch "python3 ~/Convolutional-Linear-Attention/Segmentation/test_scripts_sameinit/slack_watch.py 2>&1 | tee -a ~/slack_watch.log"

Sends a message for each newly evaluated run, each failed run, low disk, a silent log, a dead tmux session, and the end
of the suite; then exits. Runs that are already evaluated when it starts are not announced.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HOME = Path.home()
SEG = Path(__file__).resolve().parents[1]
LOG = Path(os.environ.get("WATCH_LOG", HOME / "seg_sameinit_all.log"))
NEW = Path(os.environ.get("WATCH_EVAL", SEG / "eval_sameinit"))
OLD = SEG / "eval" / "experiments"
SESSION = os.environ.get("WATCH_SESSION", "sameinit_all")
POLL = float(os.environ.get("WATCH_POLL", 60))
SENDER, TOTAL = "A100 Torch 2 of 7", 240
LOW_DISK_GB, SILENT_MIN = 5, 60

sys.path.insert(0, os.environ.get("NOTIFY_DIR", str(HOME / "Slack-Integration")))
from notify import send  # noqa: E402

queue = []  # (header, text); notify.py puts every message in the layout its README describes


def flush():
    """Send queued messages in order; keep whatever Slack did not accept for the next round."""
    while queue:
        try:
            header, text = queue[0]
            send(text, sender=SENDER, header=header)
        except Exception as e:  # a Slack problem must not stop the watcher
            print(time.strftime("%F %T"), "not sent, will retry:", e, flush=True)
            return
        print(time.strftime("%F %T"), "sent:", queue.pop(0), flush=True)
        time.sleep(1)


def runs():
    return {f"{p.parent.parent.name}/{p.parent.name}" for p in NEW.glob("*/*/metrics.json")}


def miou(root, run):
    try:
        return 100 * json.loads((root / run / "metrics.json").read_text())["miou"]
    except (OSError, ValueError, KeyError):
        return None


def describe(run):
    old = miou(OLD, run)
    return f"{run}: test mIoU {miou(NEW, run):.2f}%" + (f" (old suite: {old:.2f}%)" if old is not None else "")


def failures(lines):
    return [s for s in lines if "FAILED" in s]


def session_alive():
    return subprocess.run(["tmux", "has-session", "-t", f"={SESSION}"], capture_output=True).returncode == 0


def main():
    known, start, warned = runs(), runs(), set()
    n_failed = len(failures(LOG.read_text(errors="replace").splitlines()))
    print(time.strftime("%F %T"), f"watching, {len(known)} of {TOTAL} evaluated", flush=True)
    while True:
        alive = session_alive()              # before the log, so a suite that just ended is not taken for a crash
        lines = LOG.read_text(errors="replace").splitlines()
        for run in sorted(runs() - known):
            if miou(NEW, run) is not None:   # None: still being written
                known.add(run)
                queue.append(("Run finished", f"{describe(run)}\n{len(known)} of {TOTAL} runs evaluated"))
        failed = failures(lines)
        queue.extend(("Run FAILED", s.strip()) for s in failed[n_failed:])
        n_failed = max(n_failed, len(failed))

        end = [s for s in lines if s.startswith("######## Finished")]
        if end or not alive:
            if end:
                missing = TOTAL - len(known)
                head = f"{len(known)} of {TOTAL} runs evaluated" + (
                    f", {missing} MISSING (see eval_sameinit/failed.txt)." if missing else ", none missing.")
                queue.append(("Segmentation suite finished", "\n".join([head, "Results: Segmentation/eval_sameinit/ (summary.md, report/report.md)"]
                                       + [f"- {describe(r)}" for r in sorted(known - start)])))
            else:
                queue.append(("Segmentation suite STOPPED early",
                              f"tmux session {SESSION} is gone, {len(known)} of {TOTAL} runs evaluated. "
                              "Rerun run_all_sameinit.sh to resume."))
            flush()
            while queue:
                time.sleep(POLL)
                flush()
            return

        free = shutil.disk_usage(HOME).free / 2**30
        silent = (time.time() - LOG.stat().st_mtime) / 60
        for key, bad, text in (("Low disk", free < LOW_DISK_GB, f"{free:.1f} GB free."),
                               ("Training is silent", silent > SILENT_MIN, f"No output for {silent:.0f} min; it may hang.")):
            if bad and key not in warned:
                warned.add(key)
                queue.append((key, text))
            elif not bad:
                warned.discard(key)
        flush()
        time.sleep(POLL)


if __name__ == "__main__":
    main()
