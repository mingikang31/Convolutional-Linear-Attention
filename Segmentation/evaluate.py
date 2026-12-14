"""
Evaluate a train.py checkpoint on a dataset split at each image's original resolution.

    python evaluate.py --ckpt results/000-cub-unet-cla/best.pt --out results/000-cub-unet-cla/test_metrics.json
    python evaluate.py --ckpt .../best.pt --save-vis 16   # also vis_test.png: a column per image (image, prediction, truth)

The model, dataset and image size come from the checkpoint's args. Reports mIoU, pixel accuracy, mean
class accuracy, mean Dice, per-class IoU, foreground IoU/Dice for 2-class datasets, parameter count and
forward time per image (batch 1, at the training image size).
"""

import argparse
import json
import os

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from datasets import IGNORE_INDEX, MEAN, STD, build_test_dataset, class_names, num_classes
from metrics import evaluate
from models import build_model, describe
from train import resolve_device


def colorize(mask):
    """PASCAL VOC color map; ignored pixels are white. mask: (H, W) long -> (3, H, W) float."""
    cmap = torch.zeros(256, 3)
    for i in range(256):
        c, r, g, b = i, 0, 0, 0
        for j in range(8):
            r |= ((c >> 0) & 1) << (7 - j)
            g |= ((c >> 1) & 1) << (7 - j)
            b |= ((c >> 2) & 1) << (7 - j)
            c >>= 3
        cmap[i] = torch.tensor([r, g, b]) / 255
    cmap[IGNORE_INDEX] = 1.0
    return cmap[mask].permute(2, 0, 1)


@torch.no_grad()
def save_visualizations(model, dataset, n, device, path, tile=256):
    """One column per image, side by side: the image on top, then the prediction, then the ground truth."""
    model.eval()
    columns = []
    for i in range(min(n, len(dataset))):
        image, mask = dataset[i]
        logits = model(image[None].to(device)).float()
        logits = torch.nn.functional.interpolate(logits, size=mask.shape, mode="bilinear", align_corners=False)
        pred = logits.argmax(1)[0].cpu()
        shown = torch.nn.functional.interpolate(image[None], size=mask.shape, mode="bilinear", align_corners=False)[0]
        shown = (shown * torch.tensor(STD)[:, None, None] + torch.tensor(MEAN)[:, None, None]).clamp(0, 1)
        column = torch.cat([shown, colorize(pred), colorize(mask)], dim=1)
        columns.append(torch.nn.functional.interpolate(column[None], size=(3 * tile, tile), mode="nearest")[0])
    save_image(torch.stack(columns), path, nrow=len(columns), padding=4)


def main(args):
    device = resolve_device(args.device)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    train_args = argparse.Namespace(**ckpt["args"])
    data_root = args.data_root or train_args.data_root
    n_classes, names = num_classes(train_args.dataset), class_names(train_args.dataset)

    model = build_model(train_args, n_classes, pretrained_backbone=False).to(device)
    model.load_state_dict(ckpt["model"])
    dataset = build_test_dataset(train_args.dataset, data_root, train_args.image_size, args.split)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers)
    amp_dtype = {"none": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.amp]

    result = evaluate(model, loader, n_classes, device, amp_dtype, names)
    result.update(
        checkpoint=os.path.abspath(args.ckpt), epoch=ckpt.get("epoch"), split=args.split, num_images=len(dataset),
        dataset=train_args.dataset, model=train_args.model, attention=describe(train_args),
        image_size=train_args.image_size, params=sum(p.numel() for p in model.parameters()),
        val_miou=ckpt.get("val", {}).get("miou"),
    )
    fg = f"  fg IoU {result['fg_iou']:.4f}  fg Dice {result['fg_dice']:.4f}" if "fg_iou" in result else ""
    print(f"{train_args.dataset} {args.split} ({len(dataset)} images)  {train_args.model} [{result['attention']}]  "
          f"mIoU {result['miou']:.4f}{fg}  pixel acc {result['pixel_acc']:.4f}  "
          f"{result['ms_per_image']:.1f} ms/image  {result['params'] / 1e6:.1f}M params")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
    if args.save_vis:
        path = os.path.join(os.path.dirname(os.path.abspath(args.out or args.ckpt)), f"vis_{args.split}.png")
        save_visualizations(model, dataset, args.save_vis, device, path)
        print(f"Saved visualizations to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True, help="best.pt or last.pt from train.py")
    parser.add_argument("--split", choices=["test", "train"], default="test")
    parser.add_argument("--data-root", default=None, help="default: the one used for training")
    parser.add_argument("--out", default=None, help="JSON file for the metrics")
    parser.add_argument("--save-vis", type=int, default=0, help="save this many images as columns (image / prediction / truth)")
    parser.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default=None)
    main(parser.parse_args())
