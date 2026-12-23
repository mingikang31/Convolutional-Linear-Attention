"""Old vs. new test mIoU (%) and final training loss of every run in the new evaluation folder.

    python compare.py OLD_EVAL_ROOT NEW_EVAL_ROOT      # prints the table and writes NEW_EVAL_ROOT/comparison.md

Training loss comes from results<suffix>/ next to eval<suffix>/ (located from the evaluation path, not from the
checkpoint path stored in metrics.json, which may point to another machine).
"""
import json
import os
import sys
from glob import glob


def load(root, dataset, name):
    path = os.path.join(root, dataset, name, "metrics.json")
    if not os.path.exists(path):
        return None, None
    miou = 100 * json.load(open(path))["miou"]
    head, sep, tail = os.path.abspath(root).rpartition("/eval")
    runs = sorted(glob(os.path.join(head + "/results" + tail, dataset, name, "*", "history.json")))
    return miou, json.load(open(runs[-1]))[-1]["train_loss"] if runs else None


def fmt(v, digits):
    return "-" if v is None else f"{v:.{digits}f}"


old_root, new_root = sys.argv[1:3]
lines = ["| dataset | config | old mIoU | new mIoU | change | old train loss | new train loss |", "|---|---|---|---|---|---|---|"]
for dataset in ("cub", "pets", "voc"):
    for path in sorted(glob(os.path.join(new_root, dataset, "*", "metrics.json"))):
        name = os.path.basename(os.path.dirname(path))
        (old, old_loss), (new, new_loss) = load(old_root, dataset, name), load(new_root, dataset, name)
        change = "-" if old is None else f"{new - old:+.2f}"
        lines.append(f"| {dataset} | {name} | {fmt(old, 2)} | {fmt(new, 2)} | {change} | {fmt(old_loss, 3)} | {fmt(new_loss, 3)} |")
print("\n".join(lines))
with open(os.path.join(new_root, "comparison.md"), "w") as f:
    f.write("# Before and after the shared attention init and the SegFormer LayerNorm fix\n\n" + "\n".join(lines) + "\n")
