import sys
from pathlib import Path
import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import PATCHCORE_HEIGHT, PATCHCORE_WIDTH

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def gray_world_balance(bgr):
    # normalize warm/cool lighting shifts across captures
    img = bgr.astype(np.float32)
    channel_means = img.mean(axis=(0, 1))
    img *= channel_means.mean() / (channel_means + 1e-6)
    return np.clip(img, 0, 255).astype(np.uint8)


def preprocess_bgr(bgr):
    balanced = gray_world_balance(bgr)
    resized = cv2.resize(balanced, (PATCHCORE_WIDTH, PATCHCORE_HEIGHT), interpolation=cv2.INTER_AREA)

    # convert to normalized tensor (1, 3, H, W)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0)
    return resized, tensor


def load_and_preprocess(img_path):
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise ValueError(f"Could not read image: {img_path}")
    return preprocess_bgr(bgr)