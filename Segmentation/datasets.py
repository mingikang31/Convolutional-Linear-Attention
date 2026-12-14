"""Segmentation datasets with one interface: each sample is (image (3, H, W) float, mask (H, W) long).

    cub   CUB-200-2011 birds, foreground/background (2 classes). Masks are the 5-annotator average shipped
          as a separate archive; a pixel is "bird" when at least 3 of 5 annotators marked it (value >= 128).
          train 5,994 / test 5,794 images.
    pets  Oxford-IIIT Pet, pet/background (2 classes). The trimap's "border" region is ignored (255) in
          training and evaluation. trainval 3,680 / test 3,669 images.
    voc   Pascal VOC 2012, 20 objects + background (21 classes); object borders are ignored (255).
          train 1,464 / val 1,449 images (val is the test split here).

Layout under --data-root (made by --download):
    cub:  CUB_200_2011/{images, images.txt, train_test_split.txt} and segmentations/<class>/<image>.png
    pets: oxford-iiit-pet/                  (torchvision.datasets.OxfordIIITPet)
    voc:  VOCdevkit/VOC2012/                (torchvision.datasets.VOCSegmentation)

Training uses random resized crops, flips and color jitter at --image-size. Evaluation resizes only the
image to --image-size; the mask keeps its original resolution and the logits are resized to it.
"""

import os

import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import Dataset, Subset
from torchvision import tv_tensors
from torchvision.datasets.utils import download_and_extract_archive
from torchvision.transforms import v2

IGNORE_INDEX = 255
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

CUB_URLS = {  # CaltechDATA records for CUB-200-2011 (images) and its segmentation masks
    "CUB_200_2011.tgz": "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1",
    "segmentations.tgz": "https://data.caltech.edu/records/w9d68-gec53/files/segmentations.tgz?download=1",
}


class CUBBirds(Dataset):
    """Raw CUB-200-2011 samples: (PIL image, uint8 mask with 0 = background, 1 = bird)."""
    def __init__(self, root, split="train", download=False):
        base = os.path.join(root, "CUB_200_2011")
        seg_dir = next((d for d in (os.path.join(root, "segmentations"), os.path.join(base, "segmentations"))
                        if os.path.isdir(d)), None)
        if download and (not os.path.isdir(base) or seg_dir is None):
            for filename, url in CUB_URLS.items():
                download_and_extract_archive(url, root, filename=filename, remove_finished=True)
            seg_dir = os.path.join(root, "segmentations")
        if not os.path.isdir(base) or seg_dir is None:
            raise FileNotFoundError(f"CUB-200-2011 not found under {root} (expected CUB_200_2011/ and "
                                    f"segmentations/); pass --download")
        with open(os.path.join(base, "images.txt")) as f:
            paths = dict(line.split() for line in f)
        with open(os.path.join(base, "train_test_split.txt")) as f:
            is_train = dict(line.split() for line in f)
        want = "1" if split == "train" else "0"
        rel = [paths[i] for i in sorted(paths, key=int) if is_train[i] == want]
        self.images = [os.path.join(base, "images", p) for p in rel]
        self.masks = [os.path.join(seg_dir, p[:-4] + ".png") for p in rel]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        image = Image.open(self.images[i]).convert("RGB")
        mask = (np.asarray(Image.open(self.masks[i]).convert("L")) >= 128).astype(np.uint8)
        return image, mask


class PetsForeground(Dataset):
    """Raw Oxford-IIIT Pet samples: trimap (1 pet, 2 background, 3 border) -> 1 pet, 0 background, 255 border."""
    LUT = np.array([IGNORE_INDEX, 1, 0, IGNORE_INDEX] + [IGNORE_INDEX] * 252, dtype=np.uint8)

    def __init__(self, root, split="train", download=False):
        self.ds = torchvision.datasets.OxfordIIITPet(
            root, split="trainval" if split == "train" else "test", target_types="segmentation", download=download
        )

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        image, trimap = self.ds[i]
        return image.convert("RGB"), self.LUT[np.asarray(trimap)]


class VOC2012(Dataset):
    """Raw Pascal VOC 2012 samples: palette mask indices 0-20, 255 = object border (ignored)."""
    def __init__(self, root, split="train", download=False):
        self.ds = torchvision.datasets.VOCSegmentation(
            root, year="2012", image_set="train" if split == "train" else "val", download=download
        )

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        image, mask = self.ds[i]
        return image.convert("RGB"), np.asarray(mask, dtype=np.uint8)


DATASETS = {
    "cub": (CUBBirds, ("background", "bird")),
    "pets": (PetsForeground, ("background", "pet")),
    "voc": (VOC2012, ("background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
                      "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person", "pottedplant",
                      "sheep", "sofa", "train", "tvmonitor")),
}


class Transformed(Dataset):
    """Applies the training (joint image/mask) or evaluation (image only) transform to a raw dataset."""
    def __init__(self, raw, image_size, train):
        self.raw, self.train = raw, train
        normalize = [v2.ToDtype({tv_tensors.Image: torch.float32, "others": None}, scale=True), v2.Normalize(MEAN, STD)]
        if train:
            self.transform = v2.Compose([
                v2.RandomResizedCrop(image_size, scale=(0.25, 1.0), antialias=True),
                v2.RandomHorizontalFlip(),
                v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
                *normalize,
            ])
        else:
            self.transform = v2.Compose([v2.Resize((image_size, image_size), antialias=True), *normalize])

    def __len__(self):
        return len(self.raw)

    def __getitem__(self, i):
        image, mask = self.raw[i]
        image = tv_tensors.Image(v2.functional.pil_to_tensor(image))
        mask = tv_tensors.Mask(torch.from_numpy(np.array(mask, dtype=np.uint8)))  # copy: PIL arrays are read-only
        if self.train:
            image, mask = self.transform(image, mask)
        else:
            image = self.transform(image)
        return image.as_subclass(torch.Tensor), mask.as_subclass(torch.Tensor).long()


def num_classes(name):
    return len(DATASETS[name][1])


def class_names(name):
    return DATASETS[name][1]


def build_datasets(name, root, image_size, val_fraction=0.1, seed=0, download=False):
    """(train, val, test). val is a random val_fraction of the training split, with evaluation transforms;
    it picks the best checkpoint, so the test split is only used by evaluate.py."""
    cls, _ = DATASETS[name]
    train_raw = cls(root, "train", download=download)
    test = Transformed(cls(root, "test", download=download), image_size, train=False)
    perm = torch.randperm(len(train_raw), generator=torch.Generator().manual_seed(seed)).tolist()
    n_val = int(round(val_fraction * len(train_raw)))
    train = Subset(Transformed(train_raw, image_size, train=True), perm[n_val:])
    val = Subset(Transformed(train_raw, image_size, train=False), perm[:n_val])
    return train, val, test


def build_test_dataset(name, root, image_size, split="test", download=False):
    cls, _ = DATASETS[name]
    return Transformed(cls(root, split, download=download), image_size, train=False)
