import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset


class LUTSegFoldDataset(Dataset):
    def __init__(
        self,
        records,
        dataset_root="../data/LUTSeg",
        image_size=256,
        augment=False
    ):
        self.records = records
        self.dataset_root = Path(dataset_root)
        self.image_size = image_size
        self.augment = augment

        self.mean = torch.tensor(
            [0.485, 0.456, 0.406]
        ).view(3, 1, 1)

        self.std = torch.tensor(
            [0.229, 0.224, 0.225]
        ).view(3, 1, 1)

        if not self.records:
            raise ValueError("Dataset contains no records")

        for record in self.records:
            for key in ("image_file_name", "mask_file_name"):
                path = self.dataset_root / record[key]
                if not path.is_file():
                    raise FileNotFoundError(path)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        image_path = self.dataset_root / record["image_file_name"]
        mask_path = self.dataset_root / record["mask_file_name"]

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        size = (self.image_size, self.image_size)

        image = image.resize(
            size,
            Image.Resampling.BILINEAR
        )

        mask = mask.resize(
            size,
            Image.Resampling.NEAREST
        )

        if self.augment:
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

            if random.random() < 0.2:
                image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                mask = mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

            if random.random() < 0.5:
                angle = random.uniform(-15, 15)

                image = image.rotate(
                    angle,
                    resample=Image.Resampling.BILINEAR,
                    fillcolor=(0, 0, 0)
                )

                mask = mask.rotate(
                    angle,
                    resample=Image.Resampling.NEAREST,
                    fillcolor=255
                )

            if random.random() < 0.5:
                image = ImageEnhance.Brightness(image).enhance(
                    random.uniform(0.9, 1.1)
                )
                image = ImageEnhance.Contrast(image).enhance(
                    random.uniform(0.9, 1.1)
                )

        image_array = np.asarray(
            image,
            dtype=np.float32
        ).copy() / 255.0

        image_tensor = torch.from_numpy(
            image_array
        ).permute(2, 0, 1)

        image_tensor = (
            image_tensor - self.mean
        ) / self.std

        mask_array = np.asarray(
            mask,
            dtype=np.int64
        ).copy()

        mask_tensor = torch.from_numpy(mask_array)

        return image_tensor, mask_tensor
