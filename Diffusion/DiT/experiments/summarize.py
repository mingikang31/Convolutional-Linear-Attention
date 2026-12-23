"""
Summary table of every evaluated DiT run: the experiment scripts, dit_script_3.sh and dit_eval_script1.sh.

    python experiments/summarize.py EVAL_OUT

Reads EVAL_OUT/<run>/metrics.json (evaluate_metrics.py). For the experiment scripts it also reads
run_info.json and the training log.txt it points to: model, attention, parameters, final training loss,
training speed and time. If that log is not on this machine, those columns are kept from the existing
summary.csv. Writes EVAL_OUT/summary.md and summary.csv as well. Standard library only, so it runs
with either venv.
"""

import csv
import json
import os
import re
import sys
from datetime import datetime
from glob import glob

COLUMNS = ["run", "model", "attention", "FID", "sFID", "IS", "Prec", "Recall", "params (M)", "loss", "steps/s",
           "train h"]
STAMP = re.compile(r"\[(?:\x1b\[34m)?(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")


def read_log(path):
    info = {}
    if not os.path.exists(path):
        return info
    lines = open(path, errors="replace").read().splitlines()
    stamps = [STAMP.search(line) for line in lines]
    stamps = [datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S") for m in stamps if m]
    if len(stamps) > 1:
        info["train h"] = (stamps[-1] - stamps[0]).total_seconds() / 3600
    speeds, losses = [], []
    for line in lines:
        if m := re.search(r"Train Loss: ([\d.]+), Train Steps/Sec: ([\d.]+)", line):
            losses.append(float(m.group(1)))
            speeds.append(float(m.group(2)))
        elif m := re.search(r"DiT Parameters: ([\d,]+)", line):
            info["params (M)"] = int(m.group(1).replace(",", "")) / 1e6
        elif m := re.search(r"Model: (\S+), attention: (.+)$", line):
            info["model"], info["attention"] = m.group(1), m.group(2).strip()
    if speeds:
        info["steps/s"] = sorted(speeds)[len(speeds) // 2]   # median: the first interval includes start-up
        info["loss"] = sum(losses[-10:]) / len(losses[-10:])  # mean of the last 10 logged losses
    return info


def read_previous(path):
    """Rows of an earlier summary.csv by run name, numbers as floats, without empty cells."""
    if not os.path.exists(path):
        return {}
    rows = {}
    for row in csv.DictReader(open(path, newline="")):
        if row.get("run"):
            rows[row["run"]] = {c: v if c in ("run", "model", "attention") else float(v)
                                for c, v in row.items() if c in COLUMNS and v}
    return rows


def fmt(value, column):
    if value is None:
        return "-"
    if isinstance(value, float):
        digits = {"Prec": 3, "Recall": 3, "loss": 4, "params (M)": 1}.get(column, 2)
        return f"{value:.{digits}f}"
    return str(value)


def main():
    eval_out = sys.argv[1]
    rows = []
    previous = read_previous(os.path.join(eval_out, "summary.csv"))
    for path in sorted(glob(os.path.join(eval_out, "*", "metrics.json"))):
        run_dir = os.path.dirname(path)
        m = json.load(open(path))
        row = {"run": os.path.basename(run_dir), "FID": m.get("fid"), "sFID": m.get("sfid"),
               "IS": m.get("inception_score"), "Prec": m.get("precision"), "Recall": m.get("recall")}
        info_path = os.path.join(run_dir, "run_info.json")
        if os.path.exists(info_path):
            info = json.load(open(info_path))
            row.update(model=info.get("model"), attention=info.get("attention"))
            log = read_log(os.path.join(info.get("exp_dir", ""), "log.txt"))
            if not log:  # trained on another machine
                old = previous.get(row["run"], {})
                log = {c: old[c] for c in ("model", "attention", "params (M)", "loss", "steps/s", "train h") if c in old}
            row.update(log)
        rows.append(row)
    if not rows:
        sys.exit(f"no */metrics.json in {eval_out}")
    rows.sort(key=lambda r: (r["FID"] is None, r["FID"]))

    cells = [[fmt(r.get(c), c) for c in COLUMNS] for r in rows]
    widths = [max(len(c), *(len(row[i]) for row in cells)) for i, c in enumerate(COLUMNS)]
    line = lambda vals: "  ".join(v.ljust(w) if i < 3 else v.rjust(w) for i, (v, w) in enumerate(zip(vals, widths)))
    print()
    print(line(COLUMNS))
    for row in cells:
        print(line(row))
    print("\nSorted by FID. FID/sFID: lower is better. IS/Precision/Recall: higher is better. loss: mean of the "
          "last 10 logged training losses. steps/s: median. train h: first to last log line.")

    with open(os.path.join(eval_out, "summary.md"), "w") as f:
        f.write("| " + " | ".join(COLUMNS) + " |\n|" + "|".join("---" for _ in COLUMNS) + "|\n")
        f.writelines("| " + " | ".join(row) + " |\n" for row in cells)
    with open(os.path.join(eval_out, "summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Also written to {os.path.join(eval_out, 'summary.md')} and summary.csv")


if __name__ == "__main__":
    main()
