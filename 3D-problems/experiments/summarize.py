"""Tables of the 3D experiments.

    python experiments/summarize.py RESULTS_ROOT            # all groups -> summary.md, all_results.csv/json
    python experiments/summarize.py RESULTS_ROOT 03_hippocampus

Reads RESULTS_ROOT/groups/<group>.txt (written by the scripts: "task|name|flags" per line) and, for each
configuration, the newest run folder under RESULTS_ROOT/<task>/<name>/ that has metrics.json. Runs not in any
group (e.g. trained by hand into RESULTS_ROOT) are listed at the end.

Video (Moving MNIST, test set): MSE and MAE per frame (summed over pixels; lower is better), SSIM, PSNR,
MSE of the last predicted frame. Segmentation (held-out cases): mean Dice and per-class Dice, IoU.
Both: parameters, training time, seconds per step, peak training memory, test inference time.
"""

import csv
import glob
import json
import os
import sys

VIDEO_TASKS = ("mmnist", "mmnist_fine")


def latest_metrics(results_root, task, name):
    runs = sorted(glob.glob(os.path.join(results_root, task, name, "*", "metrics.json")))
    if not runs:
        return None
    with open(runs[-1]) as f:
        m = json.load(f)
    m["run_dir"] = os.path.dirname(runs[-1])
    return m


def _f(v, fmt):
    return "-" if v is None else format(v, fmt)


def row_for(task, name, m):
    test = m["test"]
    row = {"task": task, "name": name, "tag": m.get("tag"), "params_m": m.get("params", 0) / 1e6,
           "train_h": (m.get("train_seconds") or 0) / 3600, "sec_per_step": m.get("sec_per_step"),
           "train_peak_mem_gib": m.get("train_peak_mem_gib"), "run_dir": m["run_dir"]}
    if task in VIDEO_TASKS:
        steps = test.get("mse_per_step") or [None]
        row.update(mse=test["mse"], mae=test["mae"], ssim=test["ssim"], psnr=test["psnr"], mse_last=steps[-1],
                   test_set=m.get("test_set"), test_seconds=test.get("seconds"))
    else:
        row.update(dice=test["dice"], iou=test["iou"], seconds_per_case=test.get("seconds_per_case"))
        row.update({k: v for k, v in test.items() if k.startswith("dice_")})
    return row


def table(rows):
    if not rows:
        return ["(no finished runs yet)"]
    video = rows[0]["task"] in VIDEO_TASKS
    if video:
        head = ["name", "params (M)", "MSE ↓", "MAE ↓", "SSIM ↑", "PSNR ↑", "MSE frame 10 ↓", "s/step", "peak GiB",
                "train h"]
        lines = [[r["name"], _f(r["params_m"], ".2f"), _f(r["mse"], ".2f"), _f(r["mae"], ".2f"),
                  _f(r["ssim"], ".4f"), _f(r["psnr"], ".2f"), _f(r["mse_last"], ".2f"), _f(r["sec_per_step"], ".3f"),
                  _f(r["train_peak_mem_gib"], ".1f"), _f(r["train_h"], ".2f")] for r in rows]
    else:
        classes = sorted({k for r in rows for k in r if k.startswith("dice_")})
        head = ["name", "params (M)", "Dice ↑"] + [c.replace("dice_", "") for c in classes] + \
               ["IoU ↑", "s/step", "peak GiB", "s/case", "train h"]
        lines = [[r["name"], _f(r["params_m"], ".2f"), _f(r["dice"], ".4f")] +
                 [_f(r.get(c), ".4f") for c in classes] +
                 [_f(r["iou"], ".4f"), _f(r["sec_per_step"], ".3f"), _f(r["train_peak_mem_gib"], ".1f"),
                  _f(r["seconds_per_case"], ".2f"), _f(r["train_h"], ".2f")] for r in rows]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(line) + " |" for line in lines]
    return out


def read_group(path):
    with open(path) as f:
        lines = [line.rstrip("\n") for line in f if line.strip()]
    title = lines[0].lstrip("# ") if lines and lines[0].startswith("#") else os.path.basename(path)
    configs = [line.split("|", 2) for line in lines[1:] if not line.startswith("#")]
    return title, [(c[0], c[1]) for c in configs if len(c) >= 2]


def main(results_root, only=None):
    groups = sorted(glob.glob(os.path.join(results_root, "groups", "*.txt")))
    md, all_rows, seen = ["# 3D experiments", ""], [], set()
    for path in groups:
        group = os.path.basename(path)[:-4]
        if only and group != only:
            continue
        title, configs = read_group(path)
        md += [f"## {group}: {title}", ""]
        by_task = {}
        for task, name in configs:
            m = latest_metrics(results_root, task, name)
            seen.add((task, name))
            if m is None:
                continue
            row = row_for(task, name, m)
            row["group"] = group
            by_task.setdefault(task, []).append(row)
            all_rows.append(row)
        missing = [f"{t}/{n}" for t, n in configs if latest_metrics(results_root, t, n) is None]
        for task, rows in by_task.items():
            md += [f"**{task}**", ""] + table(rows) + [""]
        if missing:
            md += [f"Not finished: {', '.join(missing)}", ""]
    if not only:   # runs outside the groups
        extra = {}
        for p in sorted(glob.glob(os.path.join(results_root, "*", "*", "*", "metrics.json"))):
            task, name = p.split(os.sep)[-4], p.split(os.sep)[-3]
            if (task, name) not in seen and task not in ("groups", "logs"):
                row = row_for(task, name, latest_metrics(results_root, task, name))
                extra.setdefault(task, {})[name] = row
        if extra:
            md += ["## Other runs", ""]
            for task, rows in extra.items():
                md += [f"**{task}**", ""] + table(list(rows.values())) + [""]
                all_rows += list(rows.values())
    text = "\n".join(md)
    print(text)
    if only:
        return
    with open(os.path.join(results_root, "summary.md"), "w") as f:
        f.write(text + "\n")
    # one row per (task, name): a configuration listed in several groups appears once
    unique = list({(r["task"], r["name"]): r for r in all_rows}.values())
    keys = []
    for r in unique:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(results_root, "all_results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(unique)
    with open(os.path.join(results_root, "all_results.json"), "w") as f:
        json.dump(unique, f, indent=2)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
