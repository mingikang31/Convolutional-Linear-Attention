"""
Summary tables for the experiment scripts: one table per script and dataset, rows in the script's order.

    python experiments/summarize.py EVAL_ROOT [GROUP ...]

Prints the tables of the given groups (default: all), and always rewrites EVAL_ROOT/summary.md (every group)
and EVAL_ROOT/summary.csv (one row per dataset x configuration). Runs that have not finished show as "-".

Columns: test mIoU of the final-epoch model; foreground IoU (CUB, Pets); pixel accuracy; validation mIoU at
the final epoch, and the best over training with its epoch; parameters;
inference ms per image (batch 1, original resolution); training hours (without validation); peak training
GPU memory.
"""

import csv
import json
import os
import sys
from glob import glob

DATASET_NAMES = {"cub": "CUB-200-2011", "pets": "Oxford-IIIT Pet", "voc": "Pascal VOC 2012 (val)"}
COLUMNS = ["config", "model", "attention", "mIoU", "fg IoU", "pix acc", "val mIoU", "best val (ep)", "params (M)",
           "ms/img", "train h", "peak GiB"]


def load_groups(eval_root):
    groups = {}
    for path in sorted(glob(os.path.join(eval_root, "groups", "*.txt"))):
        lines = [line.rstrip("\n") for line in open(path) if line.strip()]
        title = lines[0].lstrip("# ") if lines and lines[0].startswith("#") else ""
        configs = [line.split("|") for line in lines if not line.startswith("#")]
        groups[os.path.splitext(os.path.basename(path))[0]] = (title, configs)
    return groups


def datasets_present(eval_root):
    found = [d for d in os.listdir(eval_root) if os.path.isdir(os.path.join(eval_root, d)) and d in DATASET_NAMES]
    return [d for d in DATASET_NAMES if d in found]


def load_row(eval_root, dataset, name, model):
    row = {"config": name, "model": model}
    path = os.path.join(eval_root, dataset, name, "metrics.json")
    if not os.path.exists(path):
        return row
    m = json.load(open(path))
    row.update({"attention": m.get("attention"), "mIoU": m["miou"], "fg IoU": m.get("fg_iou"),
                "pix acc": m["pixel_acc"], "val mIoU": m.get("val_miou"), "params (M)": m["params"] / 1e6,
                "ms/img": m["ms_per_image"]})
    history_path = os.path.join(os.path.dirname(m["checkpoint"]), "history.json")
    if os.path.exists(history_path):
        history = json.load(open(history_path))
        if history:
            best = max(history, key=lambda h: h["miou"])
            row["best val (ep)"] = f"{best['miou']:.4f} ({best['epoch']})"
        if history and history[-1].get("train_seconds") is not None:
            row["train h"] = history[-1]["train_seconds"] / 3600
            row["peak GiB"] = history[-1].get("peak_mem_gib")
    return row


def fmt(value, column):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.1f}" if column in ("params (M)", "ms/img", "peak GiB") else \
               f"{value:.2f}" if column == "train h" else f"{value:.4f}"
    return str(value)


def table(rows, markdown):
    cells = [[fmt(r.get(c), c) for c in COLUMNS] for r in rows]
    widths = [max(len(c), *(len(row[i]) for row in cells)) for i, c in enumerate(COLUMNS)]
    if markdown:
        lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "|".join("---" for _ in COLUMNS) + "|"]
        lines += ["| " + " | ".join(row) + " |" for row in cells]
    else:
        lines = ["  ".join(c.ljust(w) if i < 3 else c.rjust(w) for i, (c, w) in enumerate(zip(COLUMNS, widths)))]
        lines += ["  ".join(v.ljust(w) if i < 3 else v.rjust(w) for i, (v, w) in enumerate(zip(row, widths)))
                  for row in cells]
    return "\n".join(lines)


def main():
    eval_root = sys.argv[1]
    wanted = sys.argv[2:]
    groups = load_groups(eval_root)
    datasets = datasets_present(eval_root)

    md = ["# Segmentation experiments", "",
          "Test split at each image's original resolution (VOC: val). fg IoU: foreground IoU (CUB, Pets). "
          "ms/img: inference, batch 1. train h: training time without validation. peak GiB: training memory.",
          ""]
    csv_rows = []
    for group, (title, configs) in groups.items():
        md += [f"## {group}: {title}", ""]
        for dataset in datasets:
            rows = [load_row(eval_root, dataset, name, model) for name, model, *_ in configs]
            csv_rows += [{"group": group, "dataset": dataset, **r} for r in rows]
            md += [f"### {DATASET_NAMES[dataset]}", "", table(rows, markdown=True), ""]
            if not wanted or group in wanted:
                print(f"\n{group}: {title}\n{DATASET_NAMES[dataset]}\n{table(rows, markdown=False)}")

    with open(os.path.join(eval_root, "summary.md"), "w") as f:
        f.write("\n".join(md))
    with open(os.path.join(eval_root, "summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["group", "dataset"] + COLUMNS)
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"\nTables for every group: {os.path.join(eval_root, 'summary.md')} (and summary.csv)")


if __name__ == "__main__":
    main()
