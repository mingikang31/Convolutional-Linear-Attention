"""Slack messages about a running experiment suite, from its log file. Read-only: it never touches the training.

    tmux new -s notify
    python3 experiments/notify_watch.py --log ~/3d_round2.log --total 37        # --replay: print old events, send nothing

Sends a message when a run finishes (with its test result), a run fails, a script finishes (with a table), the whole
suite finishes (with the seed averages), the suite stops early, the log is silent for --stall-minutes, or the disk
is almost full.
Slack settings: ~/Slack-Integration (notify.py and its .env).
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "experiments")
START = re.compile(r"^=== \[(\w+)\] (\w+) (\S+): training")
GROUP = re.compile(r"^#{16} (\d\d_\w+): (ok|some runs failed) after (.+)$")


def result(task, name):
    paths = sorted(glob.glob(os.path.join(ROOT, task, name, "*", "metrics.json")))
    if not paths:
        return None
    with open(paths[-1]) as f:
        return json.load(f)


def score(task, m):
    t = m["test"]
    if task.startswith("mmnist"):
        return f"MSE {t['mse']:.2f}, SSIM {t['ssim']:.4f}"
    return f"Dice {t['dice']:.4f}, IoU {t['iou']:.4f}"


def group_configs(group):
    with open(os.path.join(ROOT, "groups", group + ".txt")) as f:
        return [line.split("|")[:2] for line in f if "|" in line and not line.startswith("#")]


def standing(group, task, name):
    """One line: where a run ranks among the finished runs of its script on the same task."""
    rows = [(n, result(t, n)) for t, n in group_configs(group) if t == task]
    video = task.startswith("mmnist")
    rows = sorted(((n, m) for n, m in rows if m), key=lambda r: r[1]["test"]["mse"] if video else -r[1]["test"]["dice"])
    names = [n for n, _ in rows]
    if name not in names or len(rows) < 2:
        return ""
    best = rows[0]
    return f"\nRank {names.index(name) + 1} of {len(rows)} finished in {group} ({task}); best: {best[0]}, {score(task, best[1])}"


def group_table(group):
    configs = group_configs(group)
    out = []
    for task in dict.fromkeys(t for t, _ in configs):
        rows = [(n, result(t, n)) for t, n in configs if t == task]
        rows = [(n, m) for n, m in rows if m]
        video = task.startswith("mmnist")
        rows.sort(key=lambda r: r[1]["test"]["mse"] if video else -r[1]["test"]["dice"])
        out.append(f"{task} (best first)")
        out += [f"  {n:<26}{score(task, m)}" for n, m in rows]
    return "```\n" + "\n".join(out) + "\n```"


def suite_running():
    return subprocess.run(["pgrep", "-f", "^bash [^ ]*experiments/run_(all|round[0-9]+)[.]sh"], stdout=subprocess.DEVNULL).returncode == 0


class Watcher:
    def __init__(self, total):
        self.total, self.done, self.current, self.finished = total, 0, None, False
        self.group = None

    def line(self, line):
        """The message for one log line, or None."""
        if line.startswith("=== 3D experiments on"):      # the suite was (re)started
            self.finished = False
        elif m := START.match(line):
            self.group, self.current = m.group(1), m.group(2, 3)
        elif "] Test (" in line and self.current:
            (task, name), self.current = self.current, None
            self.done += 1
            text = f"Run finished ({self.done} of {self.total}): {task} {name}\n"
            m = result(task, name)
            if not m:
                return text + line.split("] ", 1)[-1]
            text += f"{score(task, m)}, trained {m['train_seconds'] / 3600:.1f} h"
            try:
                return text + standing(self.group, task, name)
            except OSError:
                return text
        elif line.startswith("!!! FAILED"):
            self.current = None
            return f"Run FAILED\n{line[12:].split(' (see')[0]}\nThe suite continues with the next run."
        elif m := GROUP.match(line):
            return f"Script {m.group(1)} finished ({m.group(2)}, {m.group(3)})\n{group_table(m.group(1))}"
        elif "All scripts finished" in line:
            self.finished = True


def seeds_message(watcher):
    subprocess.run([sys.executable, os.path.join(ROOT, "..", "..", "experiments", "seeds.py"), ROOT],
                   stdout=subprocess.DEVNULL, check=False)
    text = f"All experiments finished\n{watcher.done} of {watcher.total} runs done."
    try:
        with open(os.path.join(ROOT, "seeds.md")) as f:
            text += "\nMean ± std over seeds:\n```\n" + f.read().split("\n", 2)[2].strip() + "\n```"
    except (OSError, IndexError):
        pass
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log", default="~/3d_round2.log")
    p.add_argument("--total", type=int, required=True, help="runs the suite trains, for 'x of N'")
    p.add_argument("--sender", default="A100 Torch 1 of 7")
    p.add_argument("--notify-dir", default="~/Slack-Integration")
    p.add_argument("--stall-minutes", type=float, default=60)
    p.add_argument("--min-free-gb", type=float, default=3, help="warn below this much free disk")
    p.add_argument("--replay", action="store_true", help="print the messages for the existing log and exit")
    a = p.parse_args()
    sys.path.insert(0, os.path.expanduser(a.notify_dir))
    from notify import send

    def post(text):                         # first line: the header; the rest: the message
        header, _, body = text.partition("\n")
        print(time.strftime("%F %T"), text, flush=True)
        for wait in (30, 120, 600, 0):
            try:
                return send(body, sender=a.sender, header=header)
            except Exception as error:      # a Slack problem must not end the watcher
                print("not sent:", error, flush=True)
                time.sleep(wait)

    w = Watcher(a.total)
    with open(os.path.expanduser(a.log), errors="replace") as f:
        for line in f:                      # events before the watcher started: count them, send nothing
            text = w.line(line.rstrip("\n"))
            if a.replay and text:
                print(text, "\n")
        if a.replay:
            if w.finished:
                print(seeds_message(w))
            return
        print(f"watching; {w.done} of {w.total} runs done, current: {w.current}", flush=True)
        last, stalled, low_disk, partial = time.time(), False, False, ""
        while True:
            running = suite_running()       # checked before reading, so the last lines are never missed
            chunk = f.read()
            if chunk:
                last, stalled = time.time(), False
                *lines, partial = (partial + chunk).split("\n")
                for line in lines:
                    if text := w.line(line):
                        post(text)
            if not running:
                if w.finished:
                    post(seeds_message(w))
                else:
                    post(f"Experiments STOPPED before finishing\n{w.done} of {w.total} runs done. "
                         f"Last run: {' '.join(w.current) if w.current else 'none'}")
                return
            free = shutil.disk_usage(ROOT).free / 1e9
            if free < a.min_free_gb and not low_disk:
                post(f"Disk almost full\n{free:.1f} GB free: saving checkpoints may fail soon.")
            low_disk = free < a.min_free_gb
            if not stalled and time.time() - last > 60 * a.stall_minutes:
                stalled = True
                post(f"Training may be stuck\nNo log output for {a.stall_minutes:.0f} minutes: the current run may be stuck "
                     f"({' '.join(w.current) if w.current else 'between runs'})")
            time.sleep(20)


if __name__ == "__main__":
    main()
