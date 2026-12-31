"""
Collect every segmentation result into one report for final viewing.

    python aggregate_results.py                         # scans eval/ and results/, writes eval/report/
    python aggregate_results.py --roots eval/experiments --out eval/report_experiments

Finds every *metrics.json written by evaluate.py under --roots: the experiment suite
(eval/experiments/<dataset>/<name>/), seg_script_1.sh (eval/<dataset>_<name>/) and test runs
(results/test_run/<run>/test_metrics.json). For each one it also reads the training run's args.json and
history.json (found through the checkpoint path in the metrics) and the experiment scripts' group lists.

Writes to --out:
    report.md         everything below, with the visualizations embedded (open in VS Code's Markdown preview)
    all_results.csv   one row per evaluated run: settings, test metrics, per-class IoU, training cost
    all_results.json  the same records as JSON

report.md sections:
    1. Best configuration per dataset
    2. mIoU of every configuration on every dataset, ranked by the mean over datasets
    3. Leaderboard per dataset: all test metrics, validation mIoU, parameters, speed, training time and memory
    4. Convolutions replaced by attention: U-Net, attention x levels; DeepLabV3+ / PSPNet context module
    5. Attention added after the convolutions: U-Net, attention x levels; models with pretrained backbones
    6. SegFormer: variant x attention
    7. CLA variants (feature map, blocks, local branch, ...)
    8. Image size (512 px runs next to their 256 px counterparts)
    9. Pascal VOC per-class IoU
   10. Failed runs (from the experiment suite's failed.txt)
   11. Visualizations (vis_test.png of every run)
   12. FLICK next to softmax, MHLA and CLA in the same model
   13. Mean and standard deviation over seeds (configuration X with X_s1, X_s2, ...)
Sections 4-6 use only seed 0 runs with default attention options at the most common image size; variants are in 7-8,
FLICK in 12.
"""

import argparse
import csv
import json
import os
import re
import statistics
import time
from collections import Counter, defaultdict
from glob import glob

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET_NAMES = {"cub": "CUB-200-2011", "pets": "Oxford-IIIT Pet", "voc": "Pascal VOC 2012 (val)"}
ATTENTIONS = ["none", "mha", "mhla", "cla", "kvt", "convnn", "convnn-sampled", "convnn-fast", "flick"]
# tag pieces that mark a non-default attention option (see models.describe)
VARIANT = re.compile(r"-(relu|softmax|focused|blk\d+|loc\d+|dyn\d+|mixffn|convbk|hd\d+|d\d+|kv\d+)(?=-|$)")


# ---------------------------------------------------------------- loading

def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def parse_tag(tag):
    """(mode, attention, levels) from a run tag such as 'rep-cla-blk2-lv3' (for runs without args.json)."""
    mode = "replace" if tag.startswith("rep-") else "insert"
    rest = tag[4:] if mode == "replace" else tag
    attention = next((a for a in sorted(ATTENTIONS, key=len, reverse=True) if rest == a or rest.startswith(a + "-")),
                     rest.split("-")[0])
    levels = re.search(r"-lv(\d+)", tag)
    return mode, attention, int(levels.group(1)) if levels else 1


def load_groups(roots):
    """config name -> experiment scripts listing it, and the scripts' titles."""
    member, titles = defaultdict(list), {}
    for root in roots:
        for path in sorted(glob(os.path.join(root, "**", "groups", "*.txt"), recursive=True)):
            group = os.path.splitext(os.path.basename(path))[0]
            for line in open(path):
                line = line.strip()
                if line.startswith("#"):
                    titles[group] = line.lstrip("# ")
                elif line:
                    member[line.split("|")[0]].append(group)
    return member, titles


def load_record(path, base):
    m = read_json(path)
    if not m or "miou" not in m:
        return None
    dataset = m.get("dataset", "?")
    folder = os.path.dirname(path)
    # suite: where the run's folder sits, relative to the roots' common parent (eval/experiments, eval, ...)
    rel_parts = os.path.relpath(folder, base).split(os.sep)
    if os.path.basename(path) == "metrics.json":
        name = rel_parts[-1]
        if name.startswith(dataset + "_"):                       # seg_script_1.sh: eval/<dataset>_<name>/
            name = name[len(dataset) + 1:]
    else:                                                        # test_metrics.json inside the run folder
        name = re.sub(r"^\d{3}-", "", os.path.basename(folder))
    suite = "/".join(p for p in rel_parts[:-1] if p != dataset) or os.path.basename(base)

    run_dir = os.path.dirname(m.get("checkpoint", ""))
    args = read_json(os.path.join(run_dir, "args.json")) or {}
    history = read_json(os.path.join(run_dir, "history.json")) or []
    tag = m.get("attention", "")
    mode, attention, levels = parse_tag(tag)
    mode = args.get("attn_mode", mode)
    attention = args.get("attention") or attention
    levels = args.get("attn_levels", levels) if m.get("model") == "unet" else None

    rec = {
        "suite": suite, "config": name, "dataset": dataset, "model": m.get("model"), "tag": tag,
        "mode": mode, "attention": attention, "levels": levels, "seed": args.get("seed", 0),
        "variant": bool(VARIANT.search(tag)) or attention == "flick" or bool(args.get("seed", 0)),
        "image_size": m.get("image_size"), "epochs": args.get("epochs", m.get("epoch")),
        "batch_size": args.get("batch_size"), "split": m.get("split"), "num_images": m.get("num_images"),
        "miou": m["miou"], "fg_iou": m.get("fg_iou"), "fg_dice": m.get("fg_dice"), "mdice": m.get("mdice"),
        "pixel_acc": m.get("pixel_acc"), "mean_acc": m.get("mean_acc"),
        "val_miou": m.get("val_miou"), "best_val_miou": None, "best_val_epoch": None,
        "params_m": m["params"] / 1e6 if m.get("params") else None, "ms_per_image": m.get("ms_per_image"),
        "train_hours": None, "peak_mem_gib": None,
        "iou_per_class": m.get("iou_per_class") or {},
        "metrics_path": os.path.abspath(path), "run_dir": run_dir, "mtime": os.path.getmtime(path),
        "vis": next(iter(sorted(glob(os.path.join(folder, "vis_*.png")))), None),
    }
    if history:
        best = max(history, key=lambda h: h["miou"])
        rec.update(best_val_miou=best["miou"], best_val_epoch=best["epoch"])
        if history[-1].get("train_seconds") is not None:
            rec.update(train_hours=history[-1]["train_seconds"] / 3600, peak_mem_gib=history[-1].get("peak_mem_gib"))
    return rec


def collect(roots):
    records = {}
    roots = [os.path.abspath(r) for r in roots]
    base = os.path.commonpath(roots)
    base = os.path.dirname(base) if len(roots) == 1 or base in roots else base
    for root in roots:
        for path in glob(os.path.join(root, "**", "*metrics.json"), recursive=True):
            rec = load_record(path, base)
            if rec is None:
                continue
            key = rec["metrics_path"]
            records[key] = rec
    # the same run evaluated twice (e.g. found under two roots): keep the newest evaluation
    by_run = {}
    for rec in sorted(records.values(), key=lambda r: r["mtime"]):
        by_run[(rec["run_dir"] or rec["metrics_path"], rec["split"])] = rec
    records = list(by_run.values())
    # several suites (experiments, seg_script_1, ...) may reuse a config name: label them apart
    suites_per_name = defaultdict(set)
    for rec in records:
        suites_per_name[rec["config"]].add(rec["suite"])
    for rec in records:
        rec["label"] = rec["config"] if len(suites_per_name[rec["config"]]) == 1 else f"{rec['suite']}:{rec['config']}"
    return records


# ---------------------------------------------------------------- formatting

def f4(x):
    return "-" if x is None else f"{x:.4f}"


def f1(x):
    return "-" if x is None else f"{x:.1f}"


def f2(x):
    return "-" if x is None else f"{x:.2f}"


def md_table(headers, rows):
    if not rows:
        return "_no runs_\n"
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def bold_best(rows, col, higher=True):
    """Bold the best numeric value of one column (in place)."""
    values = [(float(r[col]), i) for i, r in enumerate(rows) if r[col] not in ("-", "")]
    if values:
        i = (max if higher else min)(values)[1]
        rows[i][col] = f"**{rows[i][col]}**"
    return rows


def newest(records):
    """One record per key: the most recently evaluated."""
    return sorted(records, key=lambda r: r["mtime"])


def pivot(records, row_key, col_key, row_order=None, col_order=None, row_name=""):
    cells, rows, cols = {}, [], []
    for r in newest(records):
        rk, ck = row_key(r), col_key(r)
        cells[(rk, ck)] = r["miou"]
        rows.append(rk) if rk not in rows else None
        cols.append(ck) if ck not in cols else None
    order = lambda keys, pref: sorted(keys, key=lambda k: (pref.index(k) if pref and k in pref else len(pref or []),
                                                           str(k)))
    rows, cols = order(rows, row_order), order(cols, col_order)
    table = [[str(rk)] + [f4(cells.get((rk, ck))) for ck in cols] for rk in rows]
    for j in range(1, len(cols) + 1):
        bold_best(table, j)
    return md_table([row_name] + [str(c) for c in cols], table)


# ---------------------------------------------------------------- report

def build_report(records, titles, member, failed, out_dir):
    datasets = [d for d in DATASET_NAMES if any(r["dataset"] == d for r in records)]
    sizes = Counter(r["image_size"] for r in records)
    main_size = sizes.most_common(1)[0][0] if sizes else None
    plain = [r for r in records if not r["variant"] and r["image_size"] == main_size]
    md = [
        "# Segmentation results",
        "",
        f"{len(records)} evaluated runs, generated {time.strftime('%Y-%m-%d %H:%M')}. Test split at each image's "
        "original resolution (VOC: val). mIoU over all classes, background included; fg IoU = foreground class "
        "(CUB, Pets). Best value per column in **bold**.",
        "",
    ]

    # 1. best per dataset
    md += ["## 1. Best configuration per dataset", ""]
    rows = []
    for d in datasets:
        best = max((r for r in records if r["dataset"] == d), key=lambda r: r["miou"])
        rows.append([DATASET_NAMES[d], best["label"], best["model"], best["tag"], f4(best["miou"]),
                     f4(best["fg_iou"]), f1(best["params_m"])])
    md += [md_table(["dataset", "config", "model", "attention", "mIoU", "fg IoU", "params (M)"], rows)]

    # 2. cross-dataset
    md += ["## 2. All configurations across datasets", "",
           "Ranked by the mean mIoU over the datasets a configuration has run on (n = how many).", ""]
    by_label = defaultdict(dict)
    meta = {}
    for r in newest(records):
        by_label[r["label"]][r["dataset"]] = r
        meta[r["label"]] = r
    rows = []
    for label, per in by_label.items():
        vals = [per[d]["miou"] for d in datasets if d in per]
        rows.append((sum(vals) / len(vals), label, per, len(vals)))
    table = []
    for mean, label, per, n in sorted(rows, key=lambda x: -x[0]):
        r = meta[label]
        table.append([label, r["model"], r["tag"]] + [f4(per[d]["miou"]) if d in per else "-" for d in datasets]
                     + [f4(mean), n, f1(r["params_m"])])
    for j in range(3, 3 + len(datasets) + 1):
        bold_best(table, j)
    md += [md_table(["config", "model", "attention"] + datasets + ["mean", "n", "params (M)"], table)]

    # 3. leaderboard per dataset
    md += ["## 3. Leaderboard per dataset", "",
           "val = validation mIoU (held-out 10% of the training split) of the evaluated checkpoint; best val = "
           "best during training (epoch). ms/img: inference at batch 1. train h: training time without validation.",
           ""]
    for d in datasets:
        rows = []
        for r in sorted((r for r in records if r["dataset"] == d), key=lambda r: -r["miou"]):
            best_val = "-" if r["best_val_miou"] is None else f"{r['best_val_miou']:.4f} ({r['best_val_epoch']})"
            rows.append([r["label"], r["model"], r["tag"], f4(r["miou"]), f4(r["fg_iou"]), f4(r["mdice"]),
                         f4(r["pixel_acc"]), f4(r["val_miou"]), best_val, f1(r["params_m"]), f1(r["ms_per_image"]),
                         f2(r["train_hours"]), f1(r["peak_mem_gib"]),
                         r["image_size"], r["epochs"]])
        for col, higher in ((3, True), (4, True), (5, True), (6, True), (10, False), (12, False)):
            bold_best(rows, col, higher)
        md += [f"### {DATASET_NAMES[d]}", "",
               md_table(["config", "model", "attention", "mIoU", "fg IoU", "mDice", "pix acc", "val", "best val (ep)",
                         "params (M)", "ms/img", "train h", "peak GiB", "px", "epochs"], rows)]

    def reference(d, model):
        refs = [r for r in plain if r["dataset"] == d and r["model"] == model and r["attention"] == "none"
                and r["mode"] == "insert"]
        return f"Plain {model} (no attention): mIoU {f4(newest(refs)[-1]['miou'])}\n" if refs else ""

    level_name = lambda lv: {1: "lv1 (1/16)", 2: "lv2 (+1/8)", 3: "lv3 (+1/4)", 4: "lv4 (+1/2)", 5: "lv5 (all)"}.get(lv, lv)
    level_order = [level_name(i) for i in range(1, 6)]

    # 4. conv replacement
    md += ["## 4. Convolutions replaced by attention (`--attn-mode replace`)", "",
           "U-Net: mIoU by the attention in the replaced stages (rows) and how many of the lowest-resolution levels "
           "were replaced (columns). `none` = the same stages without spatial mixing.", ""]
    for d in datasets:
        sel = [r for r in plain if r["dataset"] == d and r["model"] == "unet" and r["mode"] == "replace"]
        if sel:
            md += [f"### {DATASET_NAMES[d]}", "", reference(d, "unet"),
                   pivot(sel, lambda r: r["attention"], lambda r: level_name(r["levels"]), ATTENTIONS, level_order,
                         "attention")]
        sel = [r for r in plain if r["dataset"] == d and r["model"] in ("deeplabv3plus", "pspnet")
               and (r["mode"] == "replace" or r["attention"] == "none")]
        if any(r["mode"] == "replace" for r in sel):
            md += ["Context module (ASPP / pyramid pooling) replaced by an attention stage; `original` = unchanged:", "",
                   pivot(sel, lambda r: r["model"], lambda r: r["attention"] if r["mode"] == "replace" else "original",
                         None, ["original"] + ATTENTIONS, "model")]

    # 5. insertion
    md += ["## 5. Attention added after the convolutions (`--attn-mode insert`)", "",
           "U-Net: attention after the bottleneck (lv1) and after the decoder stages down to the given level.", ""]
    for d in datasets:
        sel = [r for r in plain if r["dataset"] == d and r["model"] == "unet" and r["mode"] == "insert"
               and r["attention"] != "none"]
        if sel:
            md += [f"### {DATASET_NAMES[d]}", "", reference(d, "unet"),
                   pivot(sel, lambda r: r["attention"], lambda r: level_name(r["levels"]), ATTENTIONS, level_order,
                         "attention")]
        sel = [r for r in plain if r["dataset"] == d and r["model"] in ("fcn8s", "segnet", "pspnet", "deeplabv3plus")
               and r["mode"] == "insert"]
        if sel:
            md += ["Models with pretrained backbones (`none` = the original model):", "",
                   pivot(sel, lambda r: r["model"], lambda r: r["attention"], None, ATTENTIONS, "model")]

    # 6. SegFormer
    md += ["## 6. SegFormer", "", "`mha` = SegFormer's reduced (sr ratio) attention; mhla / cla attend everywhere.", ""]
    for d in datasets:
        sel = [r for r in plain if r["dataset"] == d and r["model"].startswith("segformer")]
        if sel:
            md += [f"### {DATASET_NAMES[d]}", "",
                   pivot(sel, lambda r: r["model"], lambda r: r["attention"], None, ATTENTIONS, "variant")]

    # 7. CLA variants
    md += ["## 7. CLA variants", "", "Every CLA run, grouped by model and placement; options in the attention tag.", ""]
    for d in datasets:
        sel = [r for r in records if r["dataset"] == d and r["attention"] == "cla"]
        if sel:
            sel.sort(key=lambda r: (r["model"], r["mode"], r["levels"] or 0, r["image_size"], -r["miou"]))
            rows = [[r["label"], r["model"], r["tag"], r["image_size"], f4(r["miou"]), f4(r["fg_iou"]),
                     f1(r["params_m"]), f1(r["ms_per_image"]), f1(r["peak_mem_gib"])] for r in sel]
            md += [f"### {DATASET_NAMES[d]}", "",
                   md_table(["config", "model", "attention", "px", "mIoU", "fg IoU", "params (M)", "ms/img",
                             "peak GiB"], rows)]

    # 8. image size
    other = [r for r in records if r["image_size"] != main_size]
    if other:
        md += ["## 8. Image size", "", f"Runs at other sizes next to the {main_size} px run of the same model and "
               "attention (matched by model and attention tag).", ""]
        rows = []
        for r in sorted(other, key=lambda r: (r["dataset"], r["model"], r["tag"])):
            base = [b for b in records if b["dataset"] == r["dataset"] and b["model"] == r["model"]
                    and b["tag"] == r["tag"] and b["image_size"] == main_size and not b["seed"]]
            b = newest(base)[-1] if base else None
            pair = lambda key, fmt: f"{fmt(b[key]) if b else '-'} -> {fmt(r[key])}"
            rows.append([r["dataset"], r["model"], r["tag"], f"{main_size} -> {r['image_size']}",
                         pair("miou", f4), pair("ms_per_image", f1), pair("peak_mem_gib", f1),
                         pair("train_hours", f2)])
        md += [md_table(["dataset", "model", "attention", "px", "mIoU", "ms/img", "peak GiB", "train h"], rows)]

    # 9. VOC per class
    voc = sorted((r for r in records if r["dataset"] == "voc" and r["iou_per_class"]), key=lambda r: -r["miou"])
    if voc:
        classes = list(voc[0]["iou_per_class"])
        rows = [[r["label"], f4(r["miou"])] + [f"{100 * v:.1f}" if v is not None else "-"
                                              for v in (r["iou_per_class"].get(c) for c in classes)] for r in voc]
        for j in range(1, len(classes) + 2):
            bold_best(rows, j)
        md += ["## 9. Pascal VOC per-class IoU (%)", "", md_table(["config", "mIoU"] + classes, rows)]

    # 10. failures
    md += ["## 10. Failed runs", ""]
    md += (["```", *failed, "```", ""] if failed else ["None recorded.", ""])

    # 12. FLICK, 13. seeds (numbered after the gallery's 11 so that the older section numbers stay valid)
    place = lambda r: (r["model"], r["mode"], r["levels"] or 0, r["image_size"])
    flick = {(r["dataset"],) + place(r) for r in records if r["attention"] == "flick"}
    if flick:
        md += ["## 12. FLICK", "", "FLICK configurations next to the default softmax, MHLA and CLA runs of the same model "
               "and placement (seed 0). sector1 = one global summary, sector2 = 2x2 regions, conv3-r8 = 3x3 "
               "input-dependent conv, static3 = learned 3x3 conv (control).", ""]
        for d in datasets:
            sel = [r for r in records if r["dataset"] == d and (d,) + place(r) in flick and not r["seed"]
                   and (r["attention"] == "flick" or (r["attention"] in ("mha", "mhla", "cla") and not r["variant"]))]
            sel.sort(key=lambda r: place(r) + (-r["miou"],))
            rows = [[r["label"], r["model"], r["tag"], r["image_size"], f4(r["miou"]), f4(r["fg_iou"]),
                     f1(r["params_m"]), f1(r["ms_per_image"]), f2(r["train_hours"]), f1(r["peak_mem_gib"])] for r in sel]
            md += [f"### {DATASET_NAMES[d]}", "", md_table(["config", "model", "attention", "px", "mIoU", "fg IoU",
                                                            "params (M)", "ms/img", "train h", "peak GiB"], rows)] if rows else []
    seeds = defaultdict(dict)
    for r in newest(records):
        seeds[(r["dataset"], re.sub(r"_s\d+$", "", r["config"]))][r["seed"]] = r
    seeds = {k: v for k, v in seeds.items() if len(v) > 1}
    if seeds:
        md += ["## 13. Seeds", "", "Test mIoU, mean and sample standard deviation over seeds.", ""]
        for d in datasets:
            rows = []
            for (dd, config), runs in seeds.items():
                if dd == d:
                    v = [runs[s]["miou"] for s in sorted(runs)]
                    rows.append((statistics.mean(v), [config, len(v), f"{statistics.mean(v):.4f} ± {statistics.stdev(v):.4f}",
                                                      ", ".join(f4(x) for x in v)]))
            md += [f"### {DATASET_NAMES[d]}", "", md_table(["config", "seeds", "mIoU", "per seed"],
                                                           [r for _, r in sorted(rows, key=lambda x: -x[0])])] if rows else []

    # 11. gallery
    md += ["## 11. Visualizations", "", "Columns: test images. Rows: image, prediction, ground truth.", ""]
    for d in datasets:
        md += [f"### {DATASET_NAMES[d]}", ""]
        for r in sorted((r for r in records if r["dataset"] == d and r["vis"]), key=lambda r: -r["miou"]):
            rel = os.path.relpath(r["vis"], out_dir).replace(os.sep, "/")
            md += [f"**{r['label']}**: {r['model']} [{r['tag']}], mIoU {f4(r['miou'])}", "", f"![{r['label']}]({rel})", ""]

    groups_md = ["## Experiment scripts", ""] + [f"- `{g}`: {t}" for g, t in sorted(titles.items())] + [""]
    return "\n".join(md[:4] + (groups_md if titles else []) + md[4:])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--roots", nargs="+", default=[os.path.join(HERE, "eval"), os.path.join(HERE, "results")],
                        help="folders searched recursively for *metrics.json")
    parser.add_argument("--out", default=os.path.join(HERE, "eval", "report"), help="output folder")
    args = parser.parse_args()

    roots = [r for r in args.roots if os.path.isdir(r)]
    records = collect(roots)
    if not records:
        raise SystemExit(f"no *metrics.json found under {args.roots}")
    member, titles = load_groups(roots)
    for r in records:
        r["groups"] = ",".join(member.get(r["config"], []))
    failed = []
    for root in roots:
        for path in glob(os.path.join(root, "**", "failed.txt"), recursive=True):
            failed += [line.rstrip() for line in open(path) if line.strip()]

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "report.md"), "w") as f:
        f.write(build_report(records, titles, member, failed, args.out))

    records.sort(key=lambda r: (r["dataset"], -r["miou"]))
    with open(os.path.join(args.out, "all_results.json"), "w") as f:
        json.dump(records, f, indent=2)
    classes = sorted({c for r in records for c in r["iou_per_class"]})
    fields = [k for k in records[0] if k not in ("iou_per_class", "mtime")] + [f"iou_{c}" for c in classes]
    with open(os.path.join(args.out, "all_results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            writer.writerow(r | {f"iou_{c}": v for c, v in r["iou_per_class"].items()})

    per_dataset = Counter(r["dataset"] for r in records)
    print(f"{len(records)} runs ({', '.join(f'{d}: {n}' for d, n in per_dataset.items())}) from {', '.join(roots)}")
    for d in DATASET_NAMES:
        if per_dataset.get(d):
            best = max((r for r in records if r["dataset"] == d), key=lambda r: r["miou"])
            print(f"  best on {d}: {best['label']} ({best['model']}, {best['tag']}) mIoU {best['miou']:.4f}")
    if failed:
        print(f"  {len(failed)} failed runs listed in the report")
    print(f"Report: {os.path.join(args.out, 'report.md')}\nTable:  {os.path.join(args.out, 'all_results.csv')}")


if __name__ == "__main__":
    main()
