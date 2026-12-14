
import sys
import os 
import urllib.request 
from PIL import Image
import shutil
import glob 
import tarfile
import numpy as np

from torch.utils.data import Dataset
import torch 

class CUB200(Dataset): 
    def __init__(self, data_dir="/home/exouser/Dataset/", transform=(None, None), train=True):
        self.image_transform = transform[0]
        self.segmentation_transform = transform[1]
        self.train = train

        # Data Directory Structure
        os.makedirs(data_dir, exist_ok=True)
        if not os.path.exists(os.path.join(data_dir, "CUB_200")):
            self.download_dataset(data_dir)
        self.data_dir = os.path.join(data_dir, "CUB_200")

        # Image and Segmentation Paths
        self.image_paths, self.segmentation_paths = self.fix_paths()

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = np.array(Image.open(self.image_paths[idx]).convert("RGB")) / 255
        seg = np.array(Image.open(self.segmentation_paths[idx]).convert("L")) / 255

        # Numpy -> Tensor
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float()  # Convert to (C, H, W)
        seg_tensor = torch.from_numpy(seg).unsqueeze(0).float()  # Convert
        
        if self.image_transform:
            img_tensor = self.image_transform(img_tensor)
        if self.segmentation_transform:
            seg_tensor = self.segmentation_transform(seg_tensor)
            
        return img_tensor, seg_tensor        

    def download_dataset(self, data_dir):
        # Original Images
        urllib.request.urlretrieve(
            "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1",
            f"{data_dir}/CUB_200_images.tgz"
        )

        # Segmentations
        urllib.request.urlretrieve(
            "https://data.caltech.edu/records/w9d68-gec53/files/segmentations.tgz?download=1",
            f"{data_dir}/CUB_200_segmentations.tgz"
        )

        # Extract the downloaded tar files
        with tarfile.open(f"{data_dir}/CUB_200_images.tgz", "r:gz") as tar:
            tar.extractall(data_dir)
        with tarfile.open(f"{data_dir}/CUB_200_segmentations.tgz", "r:gz") as tar:
            tar.extractall(data_dir)

        # Move the extracted directories to the desired structure
        shutil.move(os.path.join(data_dir, "CUB_200_2011"), os.path.join(data_dir, "CUB_200"))
        shutil.move(os.path.join(data_dir, "segmentations"), os.path.join(data_dir, "CUB_200/segmentations"))

    def fix_paths(self):
        # Gather Raw Paths
        cub_dir = self.data_dir
        image_dir = os.path.join(self.data_dir, "images")
        segmentation_dir = os.path.join(self.data_dir, "segmentations")

        # Images.txt contains the mapping of image IDs to their relative paths
        with open(os.path.join(cub_dir, "images.txt"), "r") as f:
            image_lines = [line.strip().split() for line in f.readlines()]


        # Read train/test split
        with open(os.path.join(cub_dir, "train_test_split.txt"), "r") as f:
            split_lines = [line.strip().split() for line in f.readlines()]
        split_map = {img_id: int(is_train) for img_id, is_train in split_lines}

        # Full paths for images and segmentations based on the split
        image_paths = [] 
        segmentation_paths = []
        for img_id, rel_path in image_lines:
        
            img_path = os.path.join(image_dir, rel_path)
            seg_path = os.path.join(segmentation_dir, rel_path.replace(".jpg", ".png"))

            if os.path.exists(img_path) and os.path.exists(seg_path):
                if self.train and split_map[img_id] == 1:
                    image_paths.append(img_path)
                    segmentation_paths.append(seg_path)
                elif not self.train and split_map[img_id] == 0:
                    image_paths.append(img_path)
                    segmentation_paths.append(seg_path)

        return image_paths, segmentation_paths


### Visualization Functions ### 
"""
[3, H, W] Tensors -> images[0].permute(1, 2, 0).numpy() for visualization
[1, H, W] Tensors -> images[0].squeeze(0).numpy() for visualization

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(images[0].permute(1, 2, 0).numpy())  # Convert from (C, H, W) to (H, W, C)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(segmentations[0].squeeze(0).numpy(), cmap="gray")
plt.title("Segmentation")
plt.axis("off")

plt.show()
"""

