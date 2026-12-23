"""Builds the paper's appendix figures (figures/appendix/*.jpg) from the saved result images.

    python figures/make_appendix_figures.py

Segmentation: the first 8 test images of each dataset, as saved by evaluate.py (not selected).
Diffusion: the sample grids of sample.py (seed 0, one image per class). Run 06 is added once its sample.png exists.
"""
import csv
import json
from glob import glob
from pathlib import Path

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "Segmentation/eval/experiments"
OUT = ROOT / "figures/appendix"
TILE, PAD, LABEL = 200, 4, 330
BLUE = (0, 70, 200)
MIOU = {(r["config"], r["dataset"]): 100 * float(r["mIoU"]) for r in csv.DictReader(open(EVAL / "summary.csv"))}
FID = {Path(p).parent.name[:2]: json.load(open(p))["fid"]
       for p in glob(str(ROOT / "Diffusion/DiT/eval/dit_eval_1/*/metrics.json"))}


def font(size, bold=False):
    return ImageFont.truetype(font_manager.findfont(
        font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")), size)


def compose(rows, path, header=None):
    """rows: (label, sublabel, tiles, is_cla, is_best)."""
    n, top = len(rows[0][2]), 36 if header else 0
    im = Image.new("RGB", (LABEL + n * (TILE + PAD), top + len(rows) * (TILE + PAD)), "white")
    draw = ImageDraw.Draw(im)
    for i, name in enumerate(header or []):
        draw.text((LABEL + i * (TILE + PAD) + TILE / 2, top / 2), name, font=font(21), fill="black", anchor="mm")
    for j, (label, sub, tiles, is_cla, is_best) in enumerate(rows):
        y, color = top + j * (TILE + PAD), BLUE if is_cla else "black"
        draw.text((10, y + TILE / 2 - 18), label, font=font(27, is_cla), fill=color, anchor="lm")
        draw.text((10, y + TILE / 2 + 20), sub, font=font(25, is_best), fill=color, anchor="lm")
        for i, tile in enumerate(tiles):
            im.paste(tile.resize((TILE, TILE), Image.LANCZOS), (LABEL + i * (TILE + PAD), y))
        if is_best:
            draw.rectangle((2, y, im.width - PAD, y + TILE), outline=BLUE, width=6)
    im.save(path, quality=88)
    print(path.name, im.size)


def seg_tiles(dataset, config, row):  # row: 0 image, 1 prediction, 2 ground truth
    im = Image.open(EVAL / dataset / config / "vis_test.png").convert("RGB")
    y = 4 + 256 * row
    return [im.crop((4 + i * 260, y, 260 + i * 260, y + 256)) for i in range(8)]


def segmentation(name, dataset, configs, best=None):
    """best: config framed as the best mIoU of the figure; must really be the best."""
    if best:
        assert MIOU[best, dataset] == max(MIOU[c, dataset] for _, c in configs), (name, best)
    ref = configs[0][1]
    rows = [("Image", "", seg_tiles(dataset, ref, 0), False, False),
            ("Ground truth", "", seg_tiles(dataset, ref, 2), False, False)]
    rows += [(label, f"mIoU {MIOU[c, dataset]:.1f}" + (" (best)" if c == best else ""),
              seg_tiles(dataset, c, 1), "CLA" in label, c == best) for label, c in configs]
    compose(rows, OUT / f"{name}.jpg")


def diffusion():
    names = ["tench", "springer", "cassette pl.", "chain saw", "church", "French horn", "garbage truck", "gas pump",
             "golf ball", "parachute"]
    rows = []
    for run, label in [("01", "DiT, softmax"), ("05", "FCDiT, softmax"), ("02", "DiT, MHLA"), ("03", "DiT, CLA"),
                       ("04", "FCDiT, CLA"), ("06", "FCDiT, CLA+blk+loc")]:
        found = glob(str(ROOT / f"Diffusion/DiT/results_experiments/{run}_*/*/images/final_ema/sample.png"))
        if not found:
            print(f"diffusion: no sample.png for run {run}, skipped")
            continue
        im = Image.open(found[0]).convert("RGB")
        tiles = [im.crop((2 + c * 258, 2 + r * 258, 258 + c * 258, 258 + r * 258)) for r in range(2) for c in range(5)]
        rows.append((label, f"FID {FID[run]:.1f}", tiles, "CLA" in label, False))
    compose(rows, OUT / "diffusion.jpg", header=names)


UNET = [("U-Net (conv)", "unet"), ("Softmax", "unet_rep_mha_lv2"), ("MHLA", "unet_rep_mhla_lv2"),
        ("KVT", "unet_rep_kvt_lv2"), ("ConvNN", "unet_rep_convnn_lv2"), ("CLA", "unet_rep_cla_lv2"),
        ("CLA + local", "unet_rep_cla_lv2_loc3")]
SEGF = [("Softmax (SR)", "segformer_b1_mha"), ("MHLA", "segformer_b1_mhla"), ("CLA", "segformer_b1_cla"),
        ("CLA + local", "segformer_b1_cla_loc3")]
PSP = [("PSPNet (PPM)", "pspnet"), ("No mixing", "pspnet_rep_none"), ("Softmax", "pspnet_rep_mha"),
       ("CLA", "pspnet_rep_cla")]

OUT.mkdir(parents=True, exist_ok=True)
segmentation("unet_cub", "cub", UNET, best="unet_rep_cla_lv2_loc3")
segmentation("unet_pets", "pets", UNET, best="unet_rep_cla_lv2_loc3")
segmentation("pspnet_voc", "voc", PSP)
segmentation("segformer_pets", "pets", SEGF)
diffusion()
