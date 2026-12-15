import argparse
import random
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DATA_DIR, PATCHCORE_HEIGHT, PATCHCORE_MODEL, PATCHCORE_WIDTH
from src.preprocess import load_and_preprocess


class PatchCoreExtractor(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device
        self.backbone = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.DEFAULT).to(device).eval()
        self.features = {}

        # hook intermediate layers for multi-scale patch features
        self.backbone.layer2.register_forward_hook(self._save_hook("layer2"))
        self.backbone.layer3.register_forward_hook(self._save_hook("layer3"))
        self.pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)

    def _save_hook(self, name):
        def hook(_, __, output):
            self.features[name] = output
        return hook

    @torch.no_grad()
    def forward(self, x):
        self.features.clear()
        self.backbone(x.to(self.device))

        f2 = self.pool(self.features["layer2"])
        f3 = self.pool(self.features["layer3"])
        f3_up = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)

        combined = torch.cat([f2, f3_up], dim=1)
        _, c, hf, wf = combined.shape
        patches = combined.permute(0, 2, 3, 1).reshape(-1, c)
        patches = F.normalize(patches, p=2, dim=1)
        return patches, (hf, wf)


def greedy_coreset(patches, ratio):
    total = patches.shape[0]
    target = max(1, int(total * ratio))
    if target >= total:
        return patches

    # project to 128D to speed up greedy k-center distance checks
    proj = torch.randn(patches.shape[1], 128, device=patches.device) / (128 ** 0.5)
    projected = patches @ proj

    chosen = [random.randint(0, total - 1)]
    min_dists = torch.cdist(projected, projected[chosen[0] : chosen[0] + 1]).squeeze(1)

    for _ in range(1, target):
        next_idx = int(torch.argmax(min_dists).item())
        chosen.append(next_idx)
        new_dists = torch.cdist(projected, projected[next_idx : next_idx + 1]).squeeze(1)
        min_dists = torch.minimum(min_dists, new_dists)

    return patches[chosen]


def compute_anomaly_map(extractor, memory_bank, tensor):
    patches, (hf, wf) = extractor(tensor)
    dists = torch.cdist(patches, memory_bank)
    min_dists, _ = torch.min(dists, dim=1)

    score_map = min_dists.view(1, 1, hf, wf)
    upsampled = F.interpolate(score_map, size=(PATCHCORE_HEIGHT, PATCHCORE_WIDTH), mode="bilinear", align_corners=False)
    upsampled = upsampled.squeeze().cpu()

    # average top 1% pixels for the overall image score
    top_k = max(1, int(upsampled.numel() * 0.01))
    image_score = float(torch.topk(upsampled.flatten(), top_k).values.mean().item())
    return image_score, upsampled


def main():
    parser = argparse.ArgumentParser(description="Build PatchCore memory bank from clean aligned images.")
    parser.add_argument("--data", type=Path, nargs="+", default=[DATA_DIR / "aligned_clean"], help="Clean image folder(s)")
    parser.add_argument("--out", type=Path, default=PATCHCORE_MODEL, help="Output .pt checkpoint")
    parser.add_argument("--max-per-cam", type=int, default=85, help="Max training images per folder")
    parser.add_argument("--coreset", type=float, default=0.10, help="Coreset ratio")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rng = random.Random(args.seed)
    train_paths = []
    val_paths = []
    exts = {".png", ".jpg", ".jpeg"}

    for folder in args.data:
        if not folder.exists():
            raise RuntimeError(f"Missing dataset folder: {folder}")

        clean_imgs = sorted(p for p in folder.iterdir() if p.suffix.lower() in exts and "defect" not in p.stem.lower())
        if len(clean_imgs) < 10:
            raise RuntimeError(f"Need at least 10 clean images in {folder}, found {len(clean_imgs)}")

        rng.shuffle(clean_imgs)
        train_paths.extend(clean_imgs[: args.max_per_cam])
        val_paths.extend(clean_imgs[args.max_per_cam :])

    # hold out 15% for threshold calibration if no extra validation images exist
    if not val_paths:
        split = max(1, int(len(train_paths) * 0.85))
        val_paths = train_paths[split:]
        train_paths = train_paths[:split]

    print(f"Device: {device} | Train: {len(train_paths)} | Val: {len(val_paths)}")
    extractor = PatchCoreExtractor(device)

    patch_list = []
    for path in train_paths:
        _, tensor = load_and_preprocess(path)
        patches, _ = extractor(tensor)
        patch_list.append(patches)

        # include 180-deg flip so symmetric lighting doesn't cause false alarms
        flipped = torch.rot90(tensor, k=2, dims=[-2, -1])
        patches_flip, _ = extractor(flipped)
        patch_list.append(patches_flip)

    all_patches = torch.cat(patch_list, dim=0)
    print(f"Extracted {all_patches.shape[0]} patches, running coreset...")
    memory_bank = greedy_coreset(all_patches, args.coreset).cpu()
    print(f"Memory bank size: {memory_bank.shape[0]}")

    # set threshold using clean validation scores (mean + 3 std)
    val_scores = []
    for path in val_paths:
        _, tensor = load_and_preprocess(path)
        score, _ = compute_anomaly_map(extractor, memory_bank.to(device), tensor)
        val_scores.append(score)

    mean_val = sum(val_scores) / len(val_scores)
    std_val = (sum((s - mean_val) ** 2 for s in val_scores) / len(val_scores)) ** 0.5
    threshold = mean_val + 3.0 * std_val

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "memory_bank": memory_bank,
            "threshold": threshold,
            "val_scores": val_scores,
            "val_files": [p.name for p in val_paths],
            "train_files": [p.name for p in train_paths],
        },
        args.out,
    )
    print(f"Saved {args.out}")
    print(f"Val mean: {mean_val:.4f} | Max: {max(val_scores):.4f} | Threshold: {threshold:.4f}")


if __name__ == "__main__":
    main()