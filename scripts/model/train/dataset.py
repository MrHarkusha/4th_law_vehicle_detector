import glob
import os
import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def _flip_horizontal(
    image: np.ndarray,
    boxes: list[list[float]],
) -> tuple[np.ndarray, list[list[float]]]:
    flipped_boxes = [[1.0 - box[0], box[1], box[2], box[3]] for box in boxes]
    return cv2.flip(image, 1), flipped_boxes


def _jitter_colors(image: np.ndarray) -> np.ndarray:
    alpha = random.uniform(0.85, 1.15)
    beta = random.uniform(-20.0, 20.0)
    adjusted = image.astype(np.float32) * alpha + beta
    return np.clip(adjusted, 0.0, 255.0).astype(np.uint8)


def _add_noise(image: np.ndarray) -> np.ndarray:
    sigma = random.uniform(2.0, 6.0)
    noise = np.random.normal(0.0, sigma, size=image.shape).astype(np.float32)
    return np.clip(image.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)


class VehicleFramesDataset(Dataset):
    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        image_width: int = 1920,
        image_height: int = 1080,
        augment: bool = True,
    ):
        self.image_paths = sorted(glob.glob(os.path.join(images_dir, "*.jpg")))
        if not self.image_paths:
            raise RuntimeError(f"No .jpg images found in: {images_dir}")

        self.labels_dir = labels_dir
        self.image_width = image_width
        self.image_height = image_height
        self.augment = augment
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.image_paths)

    def _load_boxes(self, file_stem: str) -> list[list[float]]:
        label_path = os.path.join(self.labels_dir, file_stem + ".txt")
        if not os.path.exists(label_path):
            return []

        boxes = []
        with open(label_path, "r", encoding="utf-8") as file:
            for line in file:
                parts = line.strip().split()
                if len(parts) >= 5:
                    _, cx, cy, w, h = map(float, parts[:5])
                    if w > 0.0 and h > 0.0:
                        boxes.append([cx, cy, w, h])
        return boxes

    def _apply_augmentations(
        self,
        rgb_image: np.ndarray,
        boxes: list[list[float]],
    ) -> tuple[np.ndarray, list[list[float]]]:
        if random.random() < 0.5:
            rgb_image, boxes = _flip_horizontal(rgb_image, boxes)
        if random.random() < 0.5:
            rgb_image = _jitter_colors(rgb_image)
        if random.random() < 0.3:
            rgb_image = _add_noise(rgb_image)
        return rgb_image, boxes

    def __getitem__(self, index: int):
        image_path = self.image_paths[index]
        bgr_image = cv2.imread(image_path)
        if bgr_image is None:
            raise FileNotFoundError(f"Failed to open frame: {image_path}")

        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        if (rgb_image.shape[1], rgb_image.shape[0]) != (self.image_width, self.image_height):
            rgb_image = cv2.resize(
                rgb_image,
                (self.image_width, self.image_height),
                interpolation=cv2.INTER_LINEAR,
            )

        file_stem = os.path.splitext(os.path.basename(image_path))[0]
        boxes = self._load_boxes(file_stem)
        if self.augment:
            rgb_image, boxes = self._apply_augmentations(rgb_image, boxes)

        image_tensor = torch.from_numpy(rgb_image).permute(2, 0, 1).float() / 255.0
        image_tensor = (image_tensor - self.mean) / self.std
        boxes_tensor = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        return image_tensor, boxes_tensor


def collate_samples(batch):
    images, boxes = zip(*batch)
    return torch.stack(images, dim=0), list(boxes)