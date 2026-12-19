"""3D medical segmentation: Medical Segmentation Decathlon tasks (http://medicaldecathlon.com, CC-BY-SA 4.0).

    hippocampus  Task04: 260 labelled MRI crops (~36x50x35 voxels, 1 mm), anterior + posterior hippocampus.
                 Whole volumes padded to 48x64x48 (one window covers a case). Small and quick: the 3D CIFAR.
    spleen       Task09: 41 labelled CT scans (512x512x31..168). Resampled to 1.5 x 1.5 x 2.0 mm, HU clipped to
                 [-57, 164] and scaled to [0, 1] (the MONAI / UNETR recipe), 96^3 training crops (half centred
                 on spleen), sliding-window inference over the whole scan.

Only the training cases have labels, so they are split (fixed seed) into train / val / test: hippocampus
182 / 26 / 52, spleen 29 / 4 / 8. The split is written to <root>/<Task>/split.json.

Data: --download fetches the task tar from the MONAI mirror of the MSD (Hippocampus 27 MB, Spleen 1.5 GB) into
<root>/, extracting only imagesTr/labelsTr/dataset.json (macOS "._" files skipped). Preprocessed volumes are
cached as .npy in <root>/<Task>/preprocessed/, so later runs start immediately.
NIfTI files are read with nibabel when installed, else with the minimal NIfTI-1 reader below.
Volumes are kept in the stored voxel order (no reorientation): every case of a task is stored the same way.
"""

import gzip
import json
import os
import random
import tarfile
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

TASKS = {
    "hippocampus": dict(folder="Task04_Hippocampus", classes=("background", "anterior", "posterior"),
                        modality="mri", spacing=None, crop=(48, 64, 48)),
    "spleen": dict(folder="Task09_Spleen", classes=("background", "spleen"), modality="ct",
                   spacing=(1.5, 1.5, 2.0), crop=(96, 96, 96), hu_range=(-57.0, 164.0)),
}
MIRROR = "https://msd-for-monai.s3-us-west-2.amazonaws.com/{folder}.tar"


def num_classes(task):
    return len(TASKS[task]["classes"])


def class_names(task):
    return TASKS[task]["classes"]


# ------------------------------------------------------------------------------------------- NIfTI reading
_NIFTI_DTYPES = {2: "u1", 4: "i2", 8: "i4", 16: "f4", 64: "f8", 256: "i1", 512: "u2", 768: "u4", 1024: "i8",
                 1280: "u8"}


def _read_nifti_builtin(path):
    """Minimal NIfTI-1 reader: returns (array in x, y, z order, voxel spacing)."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        raw = f.read()
    endian = "<" if int.from_bytes(raw[0:4], "little") == 348 else ">"
    if int.from_bytes(raw[0:4], "little" if endian == "<" else "big") != 348:
        raise ValueError(f"{path}: not a NIfTI-1 file")
    dim = np.frombuffer(raw, dtype=endian + "i2", count=8, offset=40)
    datatype = int(np.frombuffer(raw, dtype=endian + "i2", count=1, offset=70)[0])
    pixdim = np.frombuffer(raw, dtype=endian + "f4", count=8, offset=76)
    vox_offset = int(np.frombuffer(raw, dtype=endian + "f4", count=1, offset=108)[0])
    slope, inter = np.frombuffer(raw, dtype=endian + "f4", count=2, offset=112)
    if datatype not in _NIFTI_DTYPES:
        raise ValueError(f"{path}: unsupported NIfTI datatype {datatype}")
    ndim = int(dim[0])
    shape = tuple(int(d) for d in dim[1:1 + ndim])
    count = int(np.prod(shape))
    data = np.frombuffer(raw, dtype=endian + _NIFTI_DTYPES[datatype], count=count, offset=vox_offset)
    data = data.reshape(shape, order="F")
    if slope not in (0.0, 1.0) or inter != 0.0:
        data = data.astype(np.float32) * (slope if slope != 0 else 1.0) + inter
    if data.ndim > 3:
        data = data[..., 0]
    return np.ascontiguousarray(data), tuple(float(p) for p in pixdim[1:4])


def read_nifti(path):
    try:
        import nibabel as nib
    except ImportError:
        return _read_nifti_builtin(path)
    img = nib.load(path)
    data = np.asanyarray(img.dataobj)
    if data.ndim > 3:
        data = data[..., 0]
    return np.ascontiguousarray(data), tuple(float(z) for z in img.header.get_zooms()[:3])


# ------------------------------------------------------------------------------------------- download
def download_task(root, task):
    folder = TASKS[task]["folder"]
    dest = os.path.join(root, folder)
    if os.path.exists(os.path.join(dest, "dataset.json")):
        return dest
    os.makedirs(root, exist_ok=True)
    tar_path = os.path.join(root, folder + ".tar")
    if not os.path.exists(tar_path):
        url = MIRROR.format(folder=folder)
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, tar_path + ".part")
        os.replace(tar_path + ".part", tar_path)
    print(f"extracting {tar_path}")
    with tarfile.open(tar_path) as tar:
        members = []
        for m in tar.getmembers():
            name = os.path.normpath(m.name)
            base = os.path.basename(name)
            if not m.isfile() or base.startswith("._") or name.startswith(("/", "..")):
                continue
            parts = name.split(os.sep)
            if len(parts) < 2 or parts[0] != folder:
                continue
            if parts[1] == "dataset.json" or (parts[1] in ("imagesTr", "labelsTr") and len(parts) == 3):
                members.append(m)
        try:
            tar.extractall(root, members=members, filter="data")
        except TypeError:  # Python < 3.12 without extraction filters (members were checked above)
            tar.extractall(root, members=members)
    os.remove(tar_path)
    return dest


# ------------------------------------------------------------------------------------------- preprocessing
def _resample(volume, spacing, target, is_label):
    """Resample (X, Y, Z) to the target spacing with torch (trilinear / nearest)."""
    size = [max(1, int(round(s * sp / tg))) for s, sp, tg in zip(volume.shape, spacing, target)]
    if list(volume.shape) == size:
        return volume
    t = torch.from_numpy(np.ascontiguousarray(volume)).float()[None, None]
    if is_label:
        out = F.interpolate(t, size=size, mode="nearest")
    else:
        out = F.interpolate(t, size=size, mode="trilinear", align_corners=False)
    return out[0, 0].numpy()


def _normalize(image, cfg):
    image = image.astype(np.float32)
    if cfg["modality"] == "ct":
        lo, hi = cfg["hu_range"]
        return (np.clip(image, lo, hi) - lo) / (hi - lo)
    mask = image > 0
    vals = image[mask] if mask.any() else image
    return (image - vals.mean()) / max(vals.std(), 1e-6)


def preprocess_task(task_dir, task):
    """Cache normalized (and resampled) volumes: preprocessed/<case>_img.npy (float16), _lbl.npy (uint8)."""
    cfg = TASKS[task]
    out_dir = os.path.join(task_dir, "preprocessed")
    with open(os.path.join(task_dir, "dataset.json")) as f:
        entries = json.load(f)["training"]
    cases = []
    for e in entries:
        case = os.path.basename(e["image"]).replace(".nii.gz", "").replace(".nii", "")
        cases.append(case)
        img_out = os.path.join(out_dir, f"{case}_img.npy")
        lbl_out = os.path.join(out_dir, f"{case}_lbl.npy")
        if os.path.exists(img_out) and os.path.exists(lbl_out):
            continue
        os.makedirs(out_dir, exist_ok=True)
        image, spacing = read_nifti(os.path.join(task_dir, e["image"]))
        label, _ = read_nifti(os.path.join(task_dir, e["label"]))
        if cfg["spacing"] is not None:
            image = _resample(image.astype(np.float32), spacing, cfg["spacing"], is_label=False)
            label = _resample(label.astype(np.float32), spacing, cfg["spacing"], is_label=True)
        image = _normalize(image, cfg)
        np.save(img_out + ".tmp.npy", image.astype(np.float16))
        np.save(lbl_out + ".tmp.npy", np.rint(label).astype(np.uint8))
        os.replace(img_out + ".tmp.npy", img_out)
        os.replace(lbl_out + ".tmp.npy", lbl_out)
    return out_dir, sorted(cases)


def make_split(task_dir, cases, val_fraction=0.1, test_fraction=0.2, seed=0):
    path = os.path.join(task_dir, "split.json")
    if os.path.exists(path):
        with open(path) as f:
            split = json.load(f)
        if sorted(split["train"] + split["val"] + split["test"]) == sorted(cases):
            return split
    rng = random.Random(seed)
    order = sorted(cases)
    rng.shuffle(order)
    n_test = max(1, round(len(order) * test_fraction))
    n_val = max(1, round(len(order) * val_fraction))
    split = {"test": sorted(order[:n_test]), "val": sorted(order[n_test:n_test + n_val]),
             "train": sorted(order[n_test + n_val:])}
    with open(path, "w") as f:
        json.dump(split, f, indent=1)
    return split


# ------------------------------------------------------------------------------------------- datasets
def pad_volume(x, size, value=0.0):
    """Pad the last three dims of a tensor up to `size` (symmetric). Returns (padded, crop slices)."""
    spatial = x.shape[-3:]
    pads, slices = [], []
    for s, t in zip(spatial, size):
        total = max(0, t - s)
        pads.append((total // 2, total - total // 2))
        slices.append(slice(total // 2, total // 2 + s))
    flat = [p for pair in reversed(pads) for p in pair]
    if any(flat):
        x = F.pad(x, flat, value=value)
    return x, tuple(slices)


class Volumes:
    """Loads (and keeps) the preprocessed volumes of some cases as tensors."""

    def __init__(self, pre_dir, cases):
        self.cases = list(cases)
        self.images, self.labels = [], []
        for c in self.cases:
            img = torch.from_numpy(np.load(os.path.join(pre_dir, f"{c}_img.npy")).astype(np.float32))[None]
            lbl = torch.from_numpy(np.load(os.path.join(pre_dir, f"{c}_lbl.npy")).astype(np.int64))
            self.images.append(img)
            self.labels.append(lbl)


class CropDataset(Dataset):
    """Random training crops: `samples_per_volume` per case per epoch, `pos_fraction` centred on foreground.
    Augmentation: random flips on each axis, intensity scale (x0.9-1.1) and shift (+-0.1)."""

    def __init__(self, volumes, crop, samples_per_volume=1, pos_fraction=0.5, augment=True):
        self.v, self.crop = volumes, tuple(crop)
        self.spv, self.pos_fraction, self.augment = samples_per_volume, pos_fraction, augment
        self.fg = [torch.nonzero(lbl > 0) for lbl in volumes.labels]

    def __len__(self):
        return len(self.v.cases) * self.spv

    def __getitem__(self, idx):
        i = idx % len(self.v.cases)
        img, lbl = self.v.images[i], self.v.labels[i]
        img, _ = pad_volume(img, self.crop)
        lbl, _ = pad_volume(lbl[None].float(), self.crop)
        lbl = lbl[0].long()
        shape = img.shape[1:]
        fg = self.fg[i]
        if len(fg) and torch.rand(()) < self.pos_fraction:
            # a foreground voxel (in padded coordinates) becomes the crop centre
            offset = torch.tensor([(p - s) // 2 for p, s in zip(shape, self.v.labels[i].shape)])
            centre = fg[torch.randint(len(fg), ())] + offset
            start = [int(min(max(c - k // 2, 0), s - k)) for c, k, s in zip(centre.tolist(), self.crop, shape)]
        else:
            start = [int(torch.randint(s - k + 1, ())) for s, k in zip(shape, self.crop)]
        sl = tuple(slice(a, a + k) for a, k in zip(start, self.crop))
        img, lbl = img[(slice(None),) + sl], lbl[sl]
        if self.augment:
            for axis in range(3):
                if torch.rand(()) < 0.5:
                    img, lbl = img.flip(axis + 1), lbl.flip(axis)
            img = img * (0.9 + 0.2 * torch.rand(())) + (torch.rand(()) - 0.5) * 0.2
        return img.contiguous(), lbl.contiguous()


def build_task(root, task, download=False):
    """Returns (task_dir, preprocessed dir, split dict)."""
    root = os.path.expanduser(root)
    task_dir = os.path.join(root, TASKS[task]["folder"])
    if download:
        download_task(root, task)
    if not os.path.exists(os.path.join(task_dir, "dataset.json")):
        raise FileNotFoundError(f"{task_dir}/dataset.json not found: pass --download or set --data-root")
    pre_dir, cases = preprocess_task(task_dir, task)
    return task_dir, pre_dir, make_split(task_dir, cases)


# ------------------------------------------------------------------------------------------- inference
def _window_starts(size, window, step):
    if size <= window:
        return [0]
    starts = list(range(0, size - window + 1, step))
    if starts[-1] != size - window:
        starts.append(size - window)
    return starts


def _gaussian_importance(window, device, sigma_scale=0.125):
    grids = torch.meshgrid(*[torch.arange(w, device=device, dtype=torch.float32) for w in window], indexing="ij")
    g = sum(((x - (w - 1) / 2) / (w * sigma_scale)) ** 2 for x, w in zip(grids, window))
    imp = torch.exp(-0.5 * g)
    return (imp / imp.max()).clamp_min(1e-3)


@torch.no_grad()
def sliding_window(model, image, window, num_classes, overlap=0.5, batch_size=4, amp_dtype=None):
    """image: (C, X, Y, Z) on the model's device -> softmax probabilities (num_classes, X, Y, Z).
    Gaussian-weighted windows (nnU-Net), padded to at least one window."""
    device = image.device
    padded, crop = pad_volume(image, window)
    shape = padded.shape[1:]
    steps = [max(1, int(w * (1 - overlap))) for w in window]
    starts = [(a, b, c) for a in _window_starts(shape[0], window[0], steps[0])
              for b in _window_starts(shape[1], window[1], steps[1])
              for c in _window_starts(shape[2], window[2], steps[2])]
    imp = _gaussian_importance(window, device)
    probs = torch.zeros((num_classes,) + tuple(shape), device=device)
    weight = torch.zeros(tuple(shape), device=device)
    for i in range(0, len(starts), batch_size):
        chunk = starts[i:i + batch_size]
        batch = torch.stack([padded[:, a:a + window[0], b:b + window[1], c:c + window[2]] for a, b, c in chunk])
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(batch)
        out = out.float().softmax(1)
        for (a, b, c), p in zip(chunk, out):
            sl = (slice(a, a + window[0]), slice(b, b + window[1]), slice(c, c + window[2]))
            probs[(slice(None),) + sl] += p * imp
            weight[sl] += imp
    probs /= weight
    return probs[(slice(None),) + crop]


__all__ = ["TASKS", "CropDataset", "Volumes", "build_task", "class_names", "num_classes", "read_nifti",
           "sliding_window"]
