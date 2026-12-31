"""Mean and sample std over seeds: configuration X (seed 0) with X_s1, X_s2, ...

    python experiments/seeds.py [RESULTS_ROOT]      # prints and writes RESULTS_ROOT/seeds.md
"""
import glob
import json
import os
import re
import statistics as st
import sys

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results", "experiments")
runs = {}
for path in sorted(glob.glob(os.path.join(root, "*", "*", "*", "metrics.json"))):
    task, name = path.split(os.sep)[-4:-2]
    base, seed = re.fullmatch(r"(.*?)(?:_s(\d+))?", name).groups()
    with open(path) as f:
        runs.setdefault((task, base), {})[int(seed or 0)] = json.load(f)["test"]      # the newest run wins
out = ["# Mean ± sample std over seeds", ""]
for task in sorted({t for t, _ in runs}):
    metrics = ("mse", "ssim") if task.startswith("mmnist") else ("dice", "iou")
    rows = [(b, s) for (t, b), s in runs.items() if t == task and len(s) > 1]
    if not rows:
        continue
    out += [f"**{task}**", "", "| name | seeds | " + " | ".join(m.upper() for m in metrics) + f" | {metrics[0]} per seed |",
            "|" + "---|" * (len(metrics) + 3)]
    rows.sort(key=lambda r: st.mean(t[metrics[0]] for t in r[1].values()), reverse=metrics[0] == "dice")
    for base, seeds in rows:
        cells = []
        for m in metrics:
            v, d = [t[m] for t in seeds.values()], 2 if m == "mse" else 4
            cells.append(f"{st.mean(v):.{d}f} ± {st.stdev(v):.{d}f}")
        d = 2 if metrics[0] == "mse" else 4
        each = ", ".join(f"{seeds[s][metrics[0]]:.{d}f}" for s in sorted(seeds))
        out.append(f"| {base} | {len(seeds)} | " + " | ".join(cells) + f" | {each} |")
    out.append("")
text = "\n".join(out)
print(text)
with open(os.path.join(root, "seeds.md"), "w") as f:
    f.write(text)
